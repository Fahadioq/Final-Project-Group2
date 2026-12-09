"""Build the split files from the index and the census-gate decisions. Owner: Data.

    cd Code && python -m etl.make_splits                         # every split, plus results/splits_summary.csv
    cd Code && python -m etl.make_splits --only single_family    # one experiment
    cd Code && python -m etl.make_splits --dry-run               # print what would be written, write nothing

Writes ~/of_data/splits/<experiment>/<variant>.parquet in common.schemas.SPLIT_SCHEMA:
    baseline/all_families              every training family (configs/splits.yaml train_lineages)
    single_family/<lineage>            one family (transfer matrix); single_family/sdxl_with_anime is the style
                                       ablation of single_family/sdxl (extra_runs)
    leave_one_out/without_<lineage>    every family but one
The shortcut audit (views N and R), the robustness tests (JPEG, downscaled views) and the binary-only ablation
reuse these files with other train.py / evaluate.py settings.

Rules (configs/splits.yaml; PLAN sections 6 and 7):
  fakes      per training family, the first `fakes_per_lineage` stored core_train fakes by hash rank, after
             removing test-only lineages and styles; the same rows in every run that trains on that family
  reals      as many as fakes, split evenly over `real_sources`, the first by hash rank: every run's reals
             are a nested subset of the all-families baseline's
  dev        rows whose prompt hash is below `dev_frac` (row_id when there is no prompt)
  classes    attr_class = canonical generator name (taxonomy) for known generators; "unknown-generator" for
             the held-back ones (outlier exposure: the run's own lineages only) and for generators with fewer
             than `min_class_images` train images; the source (laion, pexels) for reals
  aux reals  supplement_edit source photos from `aux_real_sources`, exposure half only: role train,
             attr_class "unknown-real", bce_mask False, the same rows in every run
  test       role "test:<pool>" per evaluation pool: stored rows trimmed to the caps in etl_eval.yaml by hash
             rank, without never-use lineages. supplement_edit keeps the test half: edits plus their source
             photos, each photo once. attr_class is what the run should predict: a known class, else
             "unknown-generator" (fakes) or "unknown-real" (reals). Rows whose image_sha256 is also in the
             run's training rows are dropped.

Read the index with etl.census.load_index: it takes `lineage` from the current taxonomy CSV, not the value
stored at ETL time (56 kling-video rows from Pass A are stored as 'unmapped').
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as pads
import pyarrow.parquet as pq
import yaml

from common import paths, schemas
from etl.census import load_index
from etl.selection import Targets, allocate
from etl.shard import SOURCE_SUFFIX, SOURCE_TYPE

UNKNOWN_GEN = "unknown-generator"      # class names used by models/runs.py
UNKNOWN_REAL = "unknown-real"
INDEX_COLUMNS = ["row_id", "pool", "label", "model", "lineage", "bucket", "type", "prompt_hash", "image_sha256",
                 "hash_u", "view_off"]
SPLITS_CFG = paths.CONFIG_DIR / "splits.yaml"
EVAL_CFG = paths.CONFIG_DIR / "etl_eval.yaml"
SUMMARY_CSV = paths.RESULTS_DIR / "splits_summary.csv"


def unit_hash(key: str, person: bytes) -> float:
    """Deterministic U[0,1) from a string, independent of etl.selection.row_hash (different personalization)."""
    d = hashlib.blake2b(key.encode("utf-8"), digest_size=8, person=person).digest()
    return int.from_bytes(d, "big") / 2.0**64


def read_taxonomy(path: Path | str = paths.TAXONOMY_CSV) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False, dtype=str).set_index("model")


def read_pool(pool: str, tax: pd.DataFrame, root: Path | str | None = None, stored_only: bool = True) -> pd.DataFrame:
    """Index rows of a pool with canonical name and style from the taxonomy; None if the pool has no index."""
    if not paths.index_dir(pool, root).is_dir():
        return None
    flt = (pads.field("view_off") >= 0) if stored_only else None
    df = load_index(pool, INDEX_COLUMNS, root=root, filter=flt)
    canonical = df["model"].map(tax["canonical"]).replace("", np.nan)
    df["canonical"] = canonical.fillna(df["model"]).astype(object)
    df["style"] = df["model"].map(tax["style"]).fillna("").astype(object)
    return df.sort_values(["hash_u", "row_id"], kind="stable").reset_index(drop=True)


def dev_roles(df: pd.DataFrame, dev_frac: float) -> np.ndarray:
    key = df["prompt_hash"].where(df["prompt_hash"].notna() & (df["prompt_hash"] != ""), df["row_id"])
    h = np.array([unit_hash(k, b"openfake-dev") for k in key])
    return np.where(h < dev_frac, "dev", "train")


def holdback(counts: pd.Series, frac: float) -> list[str]:
    """Generators held back as unknown-generator: the smallest ones (ascending count, then name) whose combined
    share is closest to `frac`. Never the largest; ties go to the smaller holdback."""
    if len(counts) < 2:
        return []
    order = sorted(counts.items(), key=lambda kv: (kv[1], kv[0]))
    total = float(counts.sum())
    best_k, best_err, cum = 0, frac, 0.0
    for k, (_, n) in enumerate(order[:-1], start=1):
        cum += n
        err = abs(cum / total - frac)
        if err < best_err:
            best_k, best_err = k, err
    return [g for g, _ in order[:best_k]]


def trim_eval(df: pd.DataFrame, targets: Targets) -> pd.DataFrame:
    """Keep the first target(bucket) rows of each bucket by hash rank (df is sorted by hash_u)."""
    counts = df.groupby("bucket").size()
    lineage = df.groupby("bucket")["lineage"].first()
    tgt = allocate(counts.astype(float).to_dict(), lineage.to_dict(), targets)
    rank = df.groupby("bucket").cumcount()
    return df[rank < df["bucket"].map(tgt)]


class SplitBuilder:
    def __init__(self, cfg: dict, eval_cfg: dict, root: Path | str | None = None, log=print):
        self.cfg, self.eval_cfg, self.root, self.log = cfg, eval_cfg, root, log
        self.tax = read_taxonomy()
        train = read_pool(cfg["pool"], self.tax, root)
        if train is None:
            raise SystemExit(f"no index for {cfg['pool']} under {paths.index_dir(cfg['pool'], root)}")
        train["role"] = dev_roles(train, float(cfg["dev_frac"]))
        self.train = train
        self.never = set(cfg["never_use_lineages"])
        self.test_only = set(cfg["test_only_lineages"])
        self.tests, self.aux = self._eval_sets()
        self._lineage_cache: dict = {}

    # ---- evaluation sets and auxiliary reals: the same for every run ----------------------------------------
    def _eval_sets(self) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
        cfg, tests = self.cfg, {}
        aux = self.train.iloc[0:0]
        for pool in cfg["eval_pools"]:
            pool_cfg = self.eval_cfg["pools"].get(pool)
            if pool_cfg is None:
                raise SystemExit(f"eval pool {pool!r} is not in {EVAL_CFG.name}")
            df = read_pool(pool, self.tax, self.root, stored_only=(pool != cfg["edit_pool"]))
            if df is None:
                self.log(f"warning: no index for {pool} yet, so no test:{pool} role "
                         f"(run `bash Code/scripts/run_etl.sh {pool}`, then make_splits again)")
                continue
            targets = Targets.from_cfg(pool_cfg["targets"])
            if pool == cfg["edit_pool"]:
                tests[pool], aux = self._edit_sets(df, targets)
            else:
                tests[pool] = trim_eval(df[~df["lineage"].isin(self.never)], targets)
        return tests, aux

    def _edit_sets(self, df: pd.DataFrame, targets: Targets) -> tuple[pd.DataFrame, pd.DataFrame]:
        """supplement_edit: test half (edits + their photos) and the exposure half's photos (aux reals)."""
        cfg = self.cfg
        src = df[df["type"] == SOURCE_TYPE].copy()
        src["edit_id"] = src["row_id"].str.removesuffix(SOURCE_SUFFIX)
        photo_key = src["image_sha256"].where(src["image_sha256"].notna(), src["row_id"])
        src["test_half"] = [unit_hash(k, b"openfake-edit") < float(cfg["edit_test_frac"]) for k in photo_key]
        half_of_edit = dict(zip(src["edit_id"], src["test_half"]))

        stored = df[df["view_off"] >= 0]
        edits = stored[(stored["type"] != SOURCE_TYPE) & ~stored["lineage"].isin(self.never)]
        edits = trim_eval(edits, targets)
        edits = edits[edits["row_id"].map(half_of_edit).eq(True)]
        photos = src[(src["view_off"] >= 0) & src["test_half"] & src["edit_id"].isin(set(edits["row_id"]))]
        photos = photos.drop_duplicates("image_sha256")
        test = pd.concat([edits, photos.drop(columns=["edit_id", "test_half"])]).sort_values(["hash_u", "row_id"])

        aux = src[(src["view_off"] >= 0) & ~src["test_half"] & src["model"].isin(cfg["aux_real_sources"])]
        aux = aux.drop_duplicates("image_sha256").head(int(cfg["aux_reals_max"]))
        return test, aux.drop(columns=["edit_id", "test_half"])

    # ---- one run ---------------------------------------------------------------------------------------------
    def lineage_fakes(self, lineage: str, excluded_styles: frozenset) -> pd.DataFrame:
        """The family's fakes for every run with these test-only styles, with held-back generators marked."""
        key = (lineage, excluded_styles)
        if key not in self._lineage_cache:
            t = self.train
            f = t[(t["label"] == "fake") & (t["lineage"] == lineage) & ~t["style"].isin(excluded_styles)]
            n = int(self.cfg["fakes_per_lineage"])
            if len(f) < n:
                self.log(f"warning: {lineage} has only {len(f):,} usable fakes (< {n:,})")
            f = f.head(n).copy()
            held = holdback(f.groupby("canonical").size(), float(self.cfg["holdback_frac"]))
            f["attr_class"] = np.where(f["canonical"].isin(held), UNKNOWN_GEN, f["canonical"])
            self._lineage_cache[key] = (f, held)
        return self._lineage_cache[key][0]

    def held_back(self, lineage: str, excluded_styles: frozenset) -> list[str]:
        self.lineage_fakes(lineage, excluded_styles)
        return self._lineage_cache[(lineage, excluded_styles)][1]

    def reals(self, n: int) -> pd.DataFrame:
        sources = self.cfg["real_sources"]
        t, parts = self.train, []
        for i, s in enumerate(sources):
            want = n // len(sources) + (i < n % len(sources))
            r = t[(t["label"] == "real") & (t["model"] == s)]
            if len(r) < want:
                self.log(f"warning: only {len(r):,} {s} reals for {want:,} wanted")
            parts.append(r.head(want))
        out = pd.concat(parts)
        return out.assign(attr_class=out["model"])

    def build(self, train_lineages: list[str], test_only_styles: list[str]) -> pd.DataFrame:
        bad = set(train_lineages) & (self.test_only | self.never)
        if bad:
            raise ValueError(f"lineages {sorted(bad)} are test-only or never used")
        styles = frozenset(test_only_styles)
        fakes = pd.concat([self.lineage_fakes(lin, styles) for lin in train_lineages])
        n_train = fakes[fakes["role"] == "train"].groupby("attr_class").size()
        small = [c for c, n in n_train.items() if c != UNKNOWN_GEN and n < int(self.cfg["min_class_images"])]
        fakes = fakes.assign(attr_class=fakes["attr_class"].where(~fakes["attr_class"].isin(small), UNKNOWN_GEN))
        fit = pd.concat([fakes, self.reals(len(fakes))]).assign(bce_mask=True)
        aux = self.aux.assign(role="train", attr_class=UNKNOWN_REAL, bce_mask=False)

        known = set(fit["attr_class"]) - {UNKNOWN_GEN}
        seen = set(fit["image_sha256"].dropna()) | set(aux["image_sha256"].dropna())
        parts = [fit, aux]
        for pool, t in self.tests.items():
            t = t[~t["image_sha256"].isin(seen)]
            fake = t["label"] == "fake"
            in_known = t["canonical"].isin(known)
            attr = np.where(in_known, t["canonical"], np.where(fake, UNKNOWN_GEN, UNKNOWN_REAL))
            parts.append(t.assign(role=f"test:{pool}", attr_class=attr, bce_mask=True))
        out = pd.concat(parts, ignore_index=True)
        dup = out.duplicated(["pool", "row_id"])
        if dup.any():
            raise AssertionError(f"{int(dup.sum())} duplicate (pool, row_id) rows, e.g. {out.loc[dup, 'row_id'].iloc[0]}")
        return out.sort_values(["role", "pool", "row_id"], kind="stable").reset_index(drop=True)


def check_pair(name: str, split: pd.DataFrame, other_name: str, other: pd.DataFrame) -> None:
    """An ablation run (extra_runs ... compare_with) must have its pair's fake count and exactly its reals."""
    def fit(s: pd.DataFrame, label: str) -> pd.DataFrame:
        return s[s["role"].isin(["train", "dev"]) & s["bce_mask"] & (s["label"] == label)]
    n, m = len(fit(split, "fake")), len(fit(other, "fake"))
    same_reals = set(fit(split, "real")["row_id"]) == set(fit(other, "real")["row_id"])
    if n != m or not same_reals:
        raise SystemExit(f"{name} must match {other_name}: {n:,} vs {m:,} fakes, reals identical: {same_reals}")


def runs(cfg: dict) -> list[tuple[str, str, list[str], list[str]]]:
    """(experiment, variant, train_lineages, test_only_styles) for every split file."""
    lin, styles = list(cfg["train_lineages"]), list(cfg["test_only_styles"])
    out = [("baseline", "all_families", lin, styles)]
    out += [("single_family", x, [x], styles) for x in lin]
    out += [("leave_one_out", f"without_{x}", [y for y in lin if y != x], styles) for x in lin]
    for name, r in (cfg.get("extra_runs") or {}).items():
        out.append((r["experiment"], name, list(r["train_lineages"]), list(r.get("test_only_styles", styles))))
    return out


def to_table(split: pd.DataFrame) -> pa.Table:
    table = pa.Table.from_pandas(split[schemas.SPLIT_SCHEMA.names], schema=schemas.SPLIT_SCHEMA, preserve_index=False)
    schemas.validate(table, schemas.SPLIT_SCHEMA)
    return table


def write_split(table: pa.Table, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, path)


def summarize(name: str, split: pd.DataFrame) -> pd.DataFrame:
    return (split.groupby(["role", "label", "lineage", "attr_class"], dropna=False).size().rename("rows")
            .reset_index().assign(split=name)[["split", "role", "label", "lineage", "attr_class", "rows"]])


def describe(name: str, split: pd.DataFrame) -> str:
    fit = split[split["role"].isin(["train", "dev"])]
    by = fit[fit["bce_mask"]].groupby(["role", "label"]).size().to_dict()
    aux = int((~fit["bce_mask"]).sum())
    n_classes = fit["attr_class"].nunique()          # the attribution head's size (models: class_list)
    tests = split[split["role"].str.startswith("test:")].groupby("role").size()
    test_txt = ", ".join(f"{r[5:]} {n:,}" for r, n in tests.items()) or "none"
    return (f"{name:<34} train {by.get(('train', 'fake'), 0):>6,} fake + {by.get(('train', 'real'), 0):>6,} real"
            f" + {aux:,} aux | dev {by.get(('dev', 'fake'), 0):,} + {by.get(('dev', 'real'), 0):,}"
            f" | {n_classes} classes | test: {test_txt}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", metavar="EXP", help="experiments to build: baseline, single_family, leave_one_out (default: all)")
    ap.add_argument("--root", help="data root holding index/ (default OF_DATA)")
    ap.add_argument("--out", help="split directory (default <root>/splits, or OF_DATA/splits)")
    ap.add_argument("--summary", default=str(SUMMARY_CSV), help="summary CSV (written only when building all)")
    ap.add_argument("--dry-run", action="store_true", help="build and print, write nothing")
    ap.add_argument("--config", default=str(SPLITS_CFG), help="split rules (default configs/splits.yaml)")
    ap.add_argument("--eval-config", default=str(EVAL_CFG), help="evaluation caps (default configs/etl_eval.yaml)")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(open(args.config))
    eval_cfg = yaml.safe_load(open(args.eval_config))
    out_dir = Path(args.out) if args.out else (Path(args.root) / "splits" if args.root else paths.SPLITS_DIR)
    b = SplitBuilder(cfg, eval_cfg, args.root)
    excluded = frozenset(cfg["test_only_styles"])
    for lin in cfg["train_lineages"]:
        n = b.lineage_fakes(lin, excluded)["canonical"].nunique()
        print(f"{lin:<12} {n:>2} generators; held back as unknown-generator: {b.held_back(lin, excluded) or '-'}")
    print(f"aux reals (unknown-real): {len(b.aux):,}; test sets: " +
          ", ".join(f"{p} {len(t):,}" for p, t in b.tests.items()))

    summaries, built = [], {}
    extra = cfg.get("extra_runs") or {}
    for exp, variant, lineages, styles in runs(cfg):
        if args.only and exp not in args.only:
            continue
        name = f"{exp}/{variant}"
        split = built[name] = b.build(lineages, styles)
        pair = extra.get(variant, {}).get("compare_with")
        if pair:
            other = built.get(f"{exp}/{pair}")
            if other is None:
                other = built[f"{exp}/{pair}"] = b.build(*next((r[2], r[3]) for r in runs(cfg)
                                                              if r[:2] == (exp, pair)))
            check_pair(name, split, f"{exp}/{pair}", other)
        table = to_table(split)
        print(describe(name, split))
        summaries.append(summarize(name, split))
        if not args.dry_run:
            write_split(table, out_dir / exp / f"{variant}.parquet")
    if not args.dry_run:
        print(f"wrote {len(summaries)} split files under {out_dir}")
        if not args.only:
            Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
            pd.concat(summaries).to_csv(args.summary, index=False)
            print(f"wrote {args.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
