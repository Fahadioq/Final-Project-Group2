"""Find the finished runs under <OF_DATA>/runs and describe what each one is.

    cd Code && python -m analysis.run_catalog            # prints the inventory

A run is usable ("ready") only when all of these hold:
  - its last main event in logs/runs/queue.log is "done" (or "skip", which the queue writes for runs that already
    had test results); a run that is still training or evaluating has no test results yet
  - every run file exists (common.schemas.RUN_FILES) and metrics.json has test results ("eval")
  - it is not a smoke test (smoke_*) and not a mock or synthetic run (MOCK-*, "mock": true)
  - its robustness pass (evaluate.py --jpeg, which rewrites preds.parquet) is not running

allow_unlogged also accepts a run that has no line in queue.log at all when its artifacts are complete: runs
renamed after training only appear in the log once the queue reaches them and logs "skip". They are marked
"ready (not in queue.log)" so the inventory shows which ones were accepted this way.

What a run is comes from its own files, not from its name: config.yaml (split, backbone, seed, view,
jpeg_equalize, two_heads) and model_card.json. The name only has to agree with them
(<split>_<backbone>_s<seed>, plus _binary, _viewN or _viewR, as in scripts/run_experiments.sh).
Runs with the same `variant` differ only by seed; runs with different variants are never pooled.

Owner: Analysis & App.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import yaml

from common import paths, schemas

MOCK_PREFIX = "MOCK-"
SMOKE_PREFIX = "smoke_"
QUEUE_LINE = re.compile(r"^(?:\w{3} )?\d{1,2}:\d{2}\s+(start|done|FAILED|skip)\s+(\S+)(?:\s+(robustness))?")
EXPERIMENTS = ("baseline", "single_family", "leave_one_out")


def runs_dir(root: Path | str | None = None) -> Path:
    return Path(root or paths.OF_DATA) / "runs"


def queue_log(root: Path | str | None = None) -> Path:
    return Path(root or paths.OF_DATA) / "logs" / "runs" / "queue.log"


def parse_queue(path: Path | str) -> dict[str, dict]:
    """Last event per run id, for training/evaluation ("main") and for the robustness pass, from queue.log."""
    events: dict[str, dict] = {}
    for line in Path(path).read_text().splitlines():
        m = QUEUE_LINE.match(line.strip())
        if not m:
            continue
        verb, run_id, robust = m.groups()
        events.setdefault(run_id, {"main": None, "robustness": None})["robustness" if robust else "main"] = verb
    return events


def split_parts(split: str | None) -> tuple[str | None, str | None]:
    """'leave_one_out/without_flux2' -> ('leave_one_out', 'flux2'); 'single_family/sdxl' -> ('single_family', 'sdxl')."""
    if not split or "/" not in split:
        return None, None
    experiment, name = split.split("/", 1)
    if experiment == "leave_one_out" and name.startswith("without_"):
        name = name[len("without_"):]
    return experiment, name


def split_of(config: dict) -> str | None:
    """Split name from config.yaml's split path: .../splits/<experiment>/<name>.parquet -> '<experiment>/<name>'."""
    path = config.get("split")
    if not path:
        return None
    p = Path(path)
    return f"{p.parent.name}/{p.stem}"


def expected_name(split: str, backbone: str, seed: int) -> str:
    return f"{split.replace('/', '_')}_{backbone}_s{seed}"


def describe(run_dir: Path) -> dict:
    """What the run is, from config.yaml and model_card.json. Raises if they are missing or unreadable."""
    config = yaml.safe_load((run_dir / "config.yaml").read_text()) or {}
    card = json.loads((run_dir / "model_card.json").read_text())
    split = split_of(config)
    experiment, family = split_parts(split)
    backbone = config.get("backbone", card.get("backbone"))
    seed = config.get("seed")
    view = config.get("view", card.get("view"))
    jpeg_eq = bool(config.get("jpeg_equalize", True))
    two_heads = bool(config.get("two_heads", True))
    protocol = f"{view}+FE" if jpeg_eq else str(view)
    head = "two_heads" if two_heads else "binary"
    name_ok = bool(split and backbone and seed is not None
                   and run_dir.name.startswith(expected_name(split, backbone, int(seed))))
    return {
        "experiment": experiment, "family": family, "split": split, "backbone": backbone,
        "seed": None if seed is None else int(seed), "view": view, "jpeg_equalize": jpeg_eq, "two_heads": two_heads,
        "protocol": protocol, "head": head,
        # everything that defines the model except the seed: runs are pooled over seeds only within a variant
        "variant": f"{split}|{backbone}|{protocol}|{head}",
        "card_run_id": card.get("run_id"), "tau": card.get("tau"), "name_ok": name_ok,
        "mock": bool(card.get("mock")) or run_dir.name.startswith(MOCK_PREFIX),
    }


def artifacts_problem(run_dir: Path) -> str | None:
    """None when every run file exists and metrics.json has test results; otherwise what is wrong."""
    missing = [f for f in schemas.RUN_FILES if not (run_dir / f).exists()]
    if missing:
        return f"missing {missing}"
    try:
        if "eval" not in json.loads((run_dir / "metrics.json").read_text()):
            return "no test results in metrics.json"
    except ValueError as e:
        return f"unreadable metrics.json ({e})"
    return None


def eval_sets(run_dir: Path) -> list[str]:
    return sorted(set(pq.read_table(run_dir / "preds.parquet", columns=["set"]).column("set").to_pylist()))


def catalog(root: Path | str | None = None, queue: Path | str | None = None, use_queue: bool = True,
            allow_unlogged: bool = False) -> pd.DataFrame:
    """One row per run directory: what it is, and whether it is ready for analysis (with the reason if not).

    use_queue=False (only for stores without a queue, e.g. tests or mock runs) trusts the artifacts alone.
    """
    rdir = runs_dir(root)
    qpath = Path(queue) if queue else queue_log(root)
    if use_queue and not qpath.exists():
        raise FileNotFoundError(f"queue log not found: {qpath} (use_queue=False to rely on the artifacts only)")
    events = parse_queue(qpath) if use_queue else {}
    rows = []
    for run_dir in sorted(p for p in rdir.iterdir() if p.is_dir()) if rdir.is_dir() else []:
        row = {"run_id": run_dir.name, "path": str(run_dir)}
        ev = events.get(run_dir.name, {})
        row["queue"] = ev.get("main") if use_queue else "not used"
        row["robustness_queue"] = ev.get("robustness")
        try:
            row.update(describe(run_dir))
            problem = artifacts_problem(run_dir)
            row["sets"] = " ".join(eval_sets(run_dir)) if problem is None else ""
        except Exception as e:  # noqa: BLE001 -- a broken run is reported, never fatal
            row.update(mock=run_dir.name.startswith(MOCK_PREFIX), sets="")
            problem = f"malformed ({type(e).__name__}: {str(e).splitlines()[0][:100]})"

        if run_dir.name.startswith(SMOKE_PREFIX):
            status = "excluded: smoke test"
        elif row.get("mock"):
            status = "excluded: mock or synthetic run"
        elif use_queue and row["queue"] is None and not allow_unlogged:
            status = "excluded: not in queue.log"
        elif use_queue and row["queue"] == "start":
            status = "in progress"
        elif use_queue and row["queue"] == "FAILED":
            status = "failed (see logs/runs/<run-id>.log)"
        elif row["robustness_queue"] == "start":
            status = "in progress (robustness pass rewriting preds.parquet)"
        elif problem:
            status = f"incomplete: {problem}"
        elif row.get("experiment") not in EXPERIMENTS:
            status = f"unknown experiment: split {row.get('split')!r}"
        elif use_queue and row["queue"] is None:
            status = "ready (not in queue.log)"
        else:
            status = "ready"
        row["status"] = status
        row["ready"] = status.startswith("ready")
        rows.append(row)
    cols = ["run_id", "status", "ready", "experiment", "family", "backbone", "seed", "protocol", "head", "variant",
            "split", "view", "jpeg_equalize", "two_heads", "sets", "queue", "robustness_queue", "name_ok",
            "card_run_id", "tau", "mock", "path"]
    return pd.DataFrame(rows).reindex(columns=cols)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=None, help="root holding runs/ and logs/runs/queue.log (default OF_DATA)")
    ap.add_argument("--no-queue", action="store_true", help="trust the artifacts only (no queue.log)")
    ap.add_argument("--allow-unlogged", action="store_true", help="accept complete runs missing from queue.log")
    args = ap.parse_args(argv)
    cat = catalog(args.data_root, use_queue=not args.no_queue, allow_unlogged=args.allow_unlogged)
    with pd.option_context("display.width", 200, "display.max_rows", 500, "display.max_colwidth", 60):
        print(cat[["run_id", "status", "experiment", "family", "backbone", "seed", "protocol", "head"]].to_string())
    print(f"{int(cat['ready'].sum())} ready of {len(cat)} run directories")
    bad_names = cat[cat["ready"] & ~cat["name_ok"].fillna(False).astype(bool)]
    for rid in bad_names["run_id"]:
        print(f"warning: {rid} does not match <split>_<backbone>_s<seed> from its config.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
