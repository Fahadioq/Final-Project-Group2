"""Stream an OpenFake split through NVMe and keep 256x256 views of a stratified subset. Owner: Data.

    cd Code && python -m etl.stream --pass A                      # core/train: 150 shards
    cd Code && python -m etl.stream --pass B                      # core/train: the remaining 458
    cd Code && python -m etl.stream --pool core_validation        # an evaluation pool (configs/etl_eval.yaml)
    (use Code/scripts/run_etl.sh, which also sets HF_HOME, nice, and logging)

core/train uses adaptive per-bucket thresholds (etl.selection.Selector): its shards are i.i.d. samples.
Evaluation pools (core_validation, core_test, reddit_test, supplement_t2i, supplement_edit) are small and
some are grouped by generator, so they use a fixed plan, made once before anything is downloaded and saved
to manifests/<pool>_plan.json:
  1. prescan: read only the label and model columns of every file in the pool over HTTP (no image bytes)
  2. files: every file, or for pools grouped by generator (`files_per_model`), that many files per
     generator, spread evenly over its files
  3. thresholds: etl.selection.static_thresholds from the exact row counts of the chosen files
Re-running uses the saved plan, so the selection never changes between runs. Changing the pool's config
after its plan exists is an error; delete the plan to re-plan, and only before any of its shards ran.

Resumable: completed shards are recorded in manifests/<pool>.jsonl and skipped on restart, but only
if their outputs are actually on disk with the expected row counts. Entries whose index or view files
are missing or incomplete (e.g. after a partial copy to another machine) are dropped from the manifest,
which is backed up first, and those shards are reprocessed.
Graceful stop: `touch ~/of_data/manifests/STOP` (in-flight shards finish; nothing new starts).
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import csv
import fnmatch
import hashlib
import json
import logging
import multiprocessing as mp
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml

from common import paths, schemas
from etl.selection import Selector, Targets, bucket_of, load_taxonomy, static_thresholds
from etl.shard import process_shard

REPO_ID = "ComplexDataLab/OpenFake"
POOL = "core_train"                                   # the training pool; evaluation pools are in EVAL_CONFIG
TRAIN_CONFIG = paths.CONFIG_DIR / "etl_core_train.yaml"
EVAL_CONFIG = paths.CONFIG_DIR / "etl_eval.yaml"
SHARED_KEYS = ("views", "eligibility")                # identical for every pool: one recipe for every image
PLAN_KEYS = ("revision", "files", "files_per_model", "paired_source", "targets", "headroom")
log = logging.getLogger("etl.stream")


def _write_json_atomic(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def _append_jsonl(path: Path, obj) -> None:
    with open(path, "a") as fh:
        fh.write(json.dumps(obj) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _shard_key(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()


def load_passes(cfg: dict) -> dict:
    """Deterministic, persisted split of the 608 train shards into Pass A and Pass B."""
    p = paths.MANIFEST_DIR / f"{POOL}_passes.json"
    if p.exists():
        return json.loads(p.read_text())
    from huggingface_hub import HfApi
    files = HfApi().list_repo_files(REPO_ID, repo_type="dataset", revision=cfg["revision"])
    shards = sorted(f for f in files if f.startswith("core/train-") and f.endswith(".parquet"))
    order = sorted(shards, key=_shard_key)
    n = int(cfg["pass_a_shards"])
    passes = {"revision": cfg["revision"], "n_shards": len(shards), "A": sorted(order[:n]), "B": sorted(order[n:])}
    _write_json_atomic(p, passes)
    return passes


# ---- evaluation pools: config and plan ----------------------------------------------------------

def load_eval_config(pool: str, path: Path | str = EVAL_CONFIG) -> dict:
    """The pool's section of etl_eval.yaml merged over the shared settings.

    The view recipe and eligibility rule must equal core_train's, or the evaluation images would be
    preprocessed differently from the training images."""
    cfg = yaml.safe_load(open(path))
    pools = cfg.pop("pools")
    if pool not in pools:
        raise SystemExit(f"pool {pool!r} is not in {path}; known: {sorted(pools)}")
    train = yaml.safe_load(open(TRAIN_CONFIG))
    for k in SHARED_KEYS:
        if cfg[k] != train[k]:
            raise SystemExit(f"{path}: {k!r} differs from {TRAIN_CONFIG.name}; every pool must use the same recipe")
    return {**cfg, **pools[pool], "pool": pool}


def _plan_config(cfg: dict) -> dict:
    """The settings a plan depends on, normalized through JSON so a saved plan compares equal."""
    return json.loads(json.dumps({k: cfg.get(k) for k in PLAN_KEYS}))


def list_pool_files(revision: str, pattern: str) -> list[str]:
    from huggingface_hub import HfApi
    files = HfApi().list_repo_files(REPO_ID, repo_type="dataset", revision=revision)
    return sorted(f for f in files if fnmatch.fnmatch(f, pattern))


def prescan(files: list[str], revision: str, workers: int = 8) -> dict[str, dict[tuple[str, str], int]]:
    """(label, model) row counts per file, reading only those two columns over HTTP (no image bytes)."""
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()

    def one(f: str):
        with fs.open(f"datasets/{REPO_ID}@{revision}/{f}", "rb", block_size=1 << 20) as fh:
            t = pq.ParquetFile(fh).read(columns=["label", "model"])
        return f, collections.Counter(zip(t.column("label").to_pylist(), t.column("model").to_pylist()))

    with cf.ThreadPoolExecutor(workers) as ex:
        return dict(ex.map(one, files))


def census_eligibility(path: Path | str | None = None, min_rows: int = 100) -> dict[str, float]:
    """eligible / rows per bucket from the core/train census, for buckets with at least `min_rows` rows."""
    path = Path(path or paths.RESULTS_DIR / f"census_{POOL}.csv")
    if not path.exists():
        return {}
    rows, elig = collections.Counter(), collections.Counter()
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            b = f"{r['label']}:{r['model']}"
            rows[b] += int(r["rows"])
            elig[b] += int(r["eligible"])
    return {b: elig[b] / n for b, n in rows.items() if n >= min_rows}


def choose_files(counts: dict[str, dict[str, int]], files_per_model: int | None) -> list[str]:
    """Every file, or `files_per_model` files per generator (each file's majority bucket), evenly spread."""
    if not files_per_model:
        return sorted(counts)
    by_major: dict[str, list[str]] = collections.defaultdict(list)
    for f, c in counts.items():
        by_major[max(sorted(c), key=c.get)].append(f)
    chosen = []
    for fs in by_major.values():
        fs.sort()
        m = min(int(files_per_model), len(fs))
        chosen += [fs[int((j + 0.5) * len(fs) / m)] for j in range(m)]
    return sorted(chosen)


def plan_from_counts(cfg: dict, taxonomy: dict[str, str], raw: dict[str, dict[tuple[str, str], int]],
                     elig_rate: dict[str, float]) -> dict:
    """The fixed plan for an evaluation pool from its prescan: files to stream and per-bucket thresholds."""
    lineage: dict[str, str] = {}
    counts: dict[str, dict[str, int]] = {}
    for f, c in raw.items():
        fc: collections.Counter = collections.Counter()
        for (label, model), n in c.items():
            lin, b = bucket_of(label, model, taxonomy)
            lineage[b] = lin
            fc[b] += int(n)
        counts[f] = dict(fc)
    files = choose_files(counts, cfg.get("files_per_model"))
    rows: collections.Counter = collections.Counter()
    for f in files:
        rows.update(counts[f])
    th = static_thresholds(dict(rows), lineage, Targets.from_cfg(cfg["targets"]), elig_rate,
                           float(cfg.get("headroom", 1.0)))
    return dict(pool=cfg["pool"], config=_plan_config(cfg), created_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                files=files, rows=dict(sorted(rows.items())), lineage=dict(sorted(lineage.items())),
                elig_rate={b: round(elig_rate[b], 4) for b in sorted(rows) if b in elig_rate},
                thresholds={b: round(p, 6) for b, p in sorted(th.items())}, counts_by_file=counts)


def load_or_make_plan(cfg: dict, taxonomy: dict[str, str], write: bool = True) -> dict:
    p = paths.MANIFEST_DIR / f"{cfg['pool']}_plan.json"
    if p.exists():
        plan = json.loads(p.read_text())
        if plan["config"] != _plan_config(cfg):
            raise SystemExit(f"{p} was made with different settings than {EVAL_CONFIG.name} now has:\n"
                             f"  plan:   {plan['config']}\n  config: {_plan_config(cfg)}\n"
                             f"Delete the plan to re-plan, but only if none of {cfg['pool']}'s shards ran yet.")
        return plan
    files = list_pool_files(cfg["revision"], cfg["files"])
    if not files:
        raise SystemExit(f"no files match {cfg['files']!r} at revision {cfg['revision']}")
    log.info("prescanning %d files of %s (label and model columns only)", len(files), cfg["pool"])
    plan = plan_from_counts(cfg, taxonomy, prescan(files, cfg["revision"]), census_eligibility())
    if write:
        _write_json_atomic(p, plan)
        log.info("plan saved to %s", p)
    return plan


# ---- manifest -----------------------------------------------------------------------------------

def manifest_path(pool: str = POOL) -> Path:
    return paths.MANIFEST_DIR / f"{pool}.jsonl"


def read_manifest(pool: str = POOL) -> list[dict]:
    p = manifest_path(pool)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def outputs_ok(entry: dict, root: Path | str | None = None, pool: str | None = None) -> bool:
    """True if a manifest entry's index and view arrays exist with the row counts it recorded."""
    st = entry["stats"]
    chunk = st["chunk"]
    pool = pool or st.get("pool", POOL)     # entries written before stats carried the pool are core_train
    try:
        if pq.ParquetFile(paths.index_path(pool, chunk, root)).metadata.num_rows != st["n_rows"]:
            return False
        for view, n in (("C", st["n_kept"]), ("R", st["n_kept"]), ("N", st["n_native"])):
            if n and np.load(paths.view_path(view, pool, chunk, root), mmap_mode="r").shape[0] != n:
                return False
    except (OSError, ValueError):  # missing file, or truncated / unreadable array
        return False
    return True


def validated_manifest(rewrite: bool, pool: str = POOL) -> list[dict]:
    """Manifest entries whose outputs are complete; optionally rewrite the file without the others."""
    manifest = read_manifest(pool)
    valid = [m for m in manifest if outputs_ok(m, pool=pool)]
    if len(valid) != len(manifest):
        log.warning("%d of %d manifest entries have missing or incomplete outputs; those shards will be reprocessed",
                    len(manifest) - len(valid), len(manifest))
        if rewrite:
            p = manifest_path(pool)
            backup = p.with_name(f"{p.name}.bak-{time.strftime('%Y%m%dT%H%M%S')}")
            shutil.copy2(p, backup)
            tmp = p.with_name(p.name + ".tmp")
            tmp.write_text("".join(json.dumps(m) + "\n" for m in valid))
            os.replace(tmp, p)
            log.warning("manifest rewritten with %d entries; previous version saved as %s", len(valid), backup.name)
    return valid


def download(fname: str, revision: str, landing: Path) -> tuple[str, str, float]:
    from huggingface_hub import hf_hub_download
    last = None
    for attempt in range(4):
        try:
            t0 = time.time()
            local = hf_hub_download(REPO_ID, fname, repo_type="dataset", revision=revision, local_dir=str(landing))
            return fname, local, time.time() - t0
        except Exception as e:  # transient network / throttling
            last = e
            time.sleep(20 * (attempt + 1))
    raise RuntimeError(f"download failed for {fname}: {last!r}")


def cleanup_tmp(pool: str, root: Path | str | None = None) -> None:
    """Remove half-written outputs of this pool only (another pool's ETL may be running)."""
    base = Path(root or paths.OF_DATA)
    for d in [paths.index_dir(pool, base)] + [base / "views" / v / pool for v in schemas.VIEW_NAMES]:
        if d.is_dir():
            for p in d.glob("*.tmp*"):
                p.unlink(missing_ok=True)


def stop_reason(cfg: dict) -> str | None:
    if (paths.MANIFEST_DIR / "STOP").exists():
        return "STOP file present"
    free_gb = shutil.disk_usage(paths.OF_DATA).free / 1e9
    if free_gb < float(cfg["runtime"]["min_free_gb"]):
        return f"only {free_gb:.0f} GB free on {paths.OF_DATA}"
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", default=POOL, help=f"{POOL} (needs --pass) or an evaluation pool in {EVAL_CONFIG.name}")
    ap.add_argument("--pass", dest="pass_", choices=["A", "B"], help=f"{POOL} only")
    ap.add_argument("--config", help=f"default: {TRAIN_CONFIG.name} for {POOL}, {EVAL_CONFIG.name} otherwise")
    ap.add_argument("--workers", type=int, help="decode processes (default from config)")
    ap.add_argument("--downloads", type=int, help="concurrent shard downloads (default from config)")
    ap.add_argument("--limit", type=int, help="process at most N shards this run (smoke tests)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and current thresholds, then exit")
    args = ap.parse_args(argv)
    pool, is_train = args.pool, args.pool == POOL
    if is_train and not args.pass_:
        ap.error(f"{POOL} needs --pass A or --pass B")
    if not is_train and args.pass_:
        ap.error(f"--pass applies to {POOL} only")

    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(asctime)s %(levelname)s %(message)s")
    for noisy in ("httpx", "httpx2", "httpcore"):   # one INFO line per HTTP request otherwise (prescan: thousands);
                                                    # huggingface_hub 1.x uses the httpx2 fork
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if is_train:
        cfg = yaml.safe_load(open(args.config or TRAIN_CONFIG))
    else:
        cfg = load_eval_config(pool, args.config or EVAL_CONFIG)
    workers = args.workers or int(cfg["runtime"]["workers"])
    downloads = args.downloads or int(cfg["runtime"]["downloads"])
    for d in (paths.LANDING, paths.MANIFEST_DIR, paths.LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)

    taxonomy = load_taxonomy(paths.TAXONOMY_CSV)
    plan = None
    if is_train:
        passes = load_passes(cfg)
        if passes["revision"] != cfg["revision"]:
            raise SystemExit(f"pass file is for revision {passes['revision']}, config says {cfg['revision']}")
        pass_name, pass_shards = args.pass_, sorted(passes[args.pass_], key=_shard_key)
    else:
        plan = load_or_make_plan(cfg, taxonomy, write=not args.dry_run)
        pass_name, pass_shards = "eval", sorted(plan["files"], key=_shard_key)
    manifest = validated_manifest(rewrite=not args.dry_run, pool=pool)
    done = {m["shard"] for m in manifest}
    selector = Selector(Targets.from_cfg(cfg["targets"]))
    for m in manifest:
        selector.update(m["stats"])

    def thresholds(shards_remaining: int) -> dict[str, float]:
        return selector.thresholds(shards_remaining) if is_train else plan["thresholds"]

    remaining = [s for s in pass_shards if s not in done]
    todo = remaining[: args.limit] if args.limit else list(remaining)
    log.info("%s pass %s: %d shards, %d already done, %d to process now (workers=%d, downloads=%d, OF_DATA=%s)",
             pool, pass_name, len(pass_shards), len(pass_shards) - len(remaining), len(todo), workers, downloads,
             paths.OF_DATA)
    log.info("kept so far by lineage: %s", selector.kept_by_lineage())
    if args.dry_run:
        if is_train:
            th = thresholds(len(remaining))
            log.info("thresholds for next shard: %s", json.dumps({k: round(v, 3) for k, v in sorted(th.items())}))
        else:
            log.info("plan: %d files; per bucket: lineage, rows in those files, keep probability", len(plan["files"]))
            for b, n in plan["rows"].items():
                log.info("  %-58s %-12s %8d  p=%.4f", b, plan["lineage"].get(b, ""), n, plan["thresholds"][b])
        return 0
    if not todo:
        log.info("nothing to do")
        return 0

    cleanup_tmp(pool)
    failures = paths.MANIFEST_DIR / f"{pool}_failures.jsonl"
    mpath = manifest_path(pool)
    queue = collections.deque(todo)
    dl_futs: dict[cf.Future, str] = {}
    proc_futs: dict[cf.Future, tuple[str, str, dict]] = {}
    ready: collections.deque = collections.deque()
    slots = workers + downloads   # max shards on the landing disk at once
    completed = 0
    t_start = time.time()
    dl_bytes = 0
    dl_secs = 0.0

    with cf.ThreadPoolExecutor(downloads) as dpool, \
            cf.ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), max_tasks_per_child=25) as ppool:
        while queue or dl_futs or proc_futs or ready:
            reason = stop_reason(cfg)
            if reason and queue:
                log.warning("stopping early: %s (%d shards left unstarted)", reason, len(queue))
                queue.clear()
            while queue and len(dl_futs) < downloads and len(dl_futs) + len(ready) + len(proc_futs) < slots:
                s = queue.popleft()
                dl_futs[dpool.submit(download, s, cfg["revision"], paths.LANDING)] = s
            while ready and len(proc_futs) < workers:
                s, local = ready.popleft()
                th = thresholds(len(remaining) - completed)
                task = dict(path=local, shard=s, pool=pool, thresholds=th, taxonomy=taxonomy, cfg=cfg,
                            of_data=str(paths.OF_DATA), paired_source=bool(cfg.get("paired_source")))
                proc_futs[ppool.submit(process_shard, task)] = (s, local, th)
            if not dl_futs and not proc_futs:
                continue
            finished, _ = cf.wait(list(dl_futs) + list(proc_futs), timeout=120, return_when=cf.FIRST_COMPLETED)
            for f in finished:
                if f in dl_futs:
                    s = dl_futs.pop(f)
                    try:
                        _, local, secs = f.result()
                    except Exception as e:
                        log.error("download failed: %s: %r", s, e)
                        _append_jsonl(failures, dict(shard=s, stage="download", error=repr(e), at=time.time()))
                        continue
                    size = os.path.getsize(local)
                    dl_bytes += size
                    dl_secs += secs
                    log.info("downloaded %s (%.1f GB in %.0fs, %.0f MB/s)", Path(s).name, size / 1e9, secs,
                             size / 1e6 / max(secs, 1e-6))
                    ready.append((s, local))
                else:
                    s, local, th = proc_futs.pop(f)
                    try:
                        stats = f.result()
                        _append_jsonl(mpath, dict(shard=s, pass_=pass_name, finished_at=time.time(),
                                                  thresholds={k: round(v, 4) for k, v in th.items()},
                                                  stats=stats))
                        selector.update(stats)
                        completed += 1
                        elapsed = time.time() - t_start
                        eta = elapsed / completed * (len(todo) - completed)
                        log.info("[%s %d/%d] %s rows=%d kept=%d native=%d %.0fs (pass1 %.0fs) skips=%s | "
                                 "elapsed %.0f min, ETA %.0f min", pass_name, completed, len(todo), stats["chunk"],
                                 stats["n_rows"], stats["n_kept"], stats["n_native"], stats["secs"],
                                 stats["secs_pass1"], stats["skips"], elapsed / 60, eta / 60)
                        if completed % 10 == 0 or completed == len(todo):
                            log.info("kept by lineage: %s", selector.kept_by_lineage())
                    except Exception as e:
                        log.exception("processing failed: %s", s)
                        _append_jsonl(failures, dict(shard=s, stage="process", error=repr(e), at=time.time()))
                    finally:
                        Path(local).unlink(missing_ok=True)

    log.info("%s pass %s run finished: %d/%d shards in %.0f min; download avg %.0f MB/s per stream", pool,
             pass_name, completed, len(todo), (time.time() - t_start) / 60, dl_bytes / 1e6 / max(dl_secs, 1e-6))
    log.info("kept by lineage: %s", selector.kept_by_lineage())
    return 0 if completed == len(todo) else 1


if __name__ == "__main__":
    sys.exit(main())
