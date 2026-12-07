"""Report metrics for run directories: balanced per-generator sets, F1 at the run's fixed tau, AUROC,
TPR at 5% FPR, balanced accuracy, oracle-tau F1, bootstrap CIs, generalization gaps, mean/sd over seeds.

    cd Code && python -m analysis.metrics --all                     # every finished run (analysis.run_catalog)
    cd Code && python -m analysis.metrics --run ~/of_data/mock/runs/MOCK-e0-all-s0 --index-root ~/of_data/mock

Output: <data root>/analysis/<run_id>/per_generator.csv and per_lineage.csv, next to (not inside) the run
directories, so run files are never touched and mock runs (~/of_data/mock/runs) stay under ~/of_data/mock.

With --all, a run is recomputed only when its inputs changed: source.json next to the CSVs records SHA-256 hashes
of preds.parquet and the taxonomy CSV (lineages and generator names come from it) and the bootstrap settings.
--force recomputes everything. So the command can be repeated as new runs finish. A set without reals (supplement_t2i) gets no binary metrics, only the
detection rate at tau (tpr_at_tau): the share of its fakes with p_fake >= tau.

Predictions are joined to the index on row_id to get each image's generator and lineage. tau comes from
model_card.json; an image is predicted fake when p_fake >= tau (same rule as models/runs.py).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import yaml
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_recall_curve, roc_auc_score, roc_curve

from common import paths, schemas
from etl.census import load_index

METRICS = ("f1", "auroc", "tpr_at_5fpr", "balanced_acc", "oracle_f1")
FPR_TARGET = 0.05
N_BOOT = 1000
MIN_PER_CLASS = 30  # groups below this are flagged "small", not dropped


# ---- checks -----------------------------------------------------------------------------------------------

def check_tau(tau) -> float:
    """tau must be a finite number in [0, 1]."""
    tau = float(tau)
    if not (np.isfinite(tau) and 0.0 <= tau <= 1.0):
        raise ValueError(f"tau must be a finite number in [0, 1], got {tau}")
    return tau


def check_scores(y, p) -> tuple[np.ndarray, np.ndarray]:
    """Labels must be 0/1 and scores finite probabilities in [0, 1]."""
    y, p = np.asarray(y), np.asarray(p, dtype=np.float64)
    if y.shape != p.shape:
        raise ValueError(f"labels and scores differ in shape: {y.shape} vs {p.shape}")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("labels must be 0 (real) or 1 (fake)")
    if not np.isfinite(p).all():
        raise ValueError("p_fake contains NaN or infinite values")
    if ((p < 0) | (p > 1)).any():
        raise ValueError("p_fake must be in [0, 1]")
    return y.astype(int), p


def has_both_classes(y) -> bool:
    """True when y holds at least one fake (1) and one real (0)."""
    y = np.asarray(y)
    return bool((y == 1).any() and (y == 0).any())


# ---- loading ----------------------------------------------------------------------------------------------

def read_run(run_dir: Path | str) -> dict:
    """Read a run directory. model.pt is optional (mock runs have none); every other run file is required."""
    run_dir = Path(run_dir)
    missing = [f for f in schemas.RUN_FILES if f != "model.pt" and not (run_dir / f).exists()]
    if missing:
        raise FileNotFoundError(f"{run_dir}: missing {missing}")
    table = pq.read_table(run_dir / "preds.parquet")
    schemas.validate(table, schemas.PREDS_SCHEMA)
    card = json.loads((run_dir / "model_card.json").read_text())
    absent = [k for k in schemas.MODEL_CARD_KEYS if k not in card]
    if absent:
        raise ValueError(f"{run_dir}: model_card.json missing {absent}")
    card["tau"] = check_tau(card["tau"])
    preds = table.to_pandas()
    check_scores(preds["label"], preds["p_fake"])
    return {
        "run_id": run_dir.name,          # the directory name: runs renamed after training keep their old card id
        "card_run_id": card["run_id"],
        "preds": preds,
        "card": card,
        "metrics": json.loads((run_dir / "metrics.json").read_text()),
        "config": yaml.safe_load((run_dir / "config.yaml").read_text()),
        "has_checkpoint": (run_dir / "model.pt").exists(),
        "mock": bool(card.get("mock", False)),
    }


def read_index(root: Path | str | None = None, pools=None,
               columns=("row_id", "pool", "label", "model", "lineage"), row_ids=None) -> pd.DataFrame:
    """Read index files under <root>/index/ (all pools, or the given ones). row_id must be unique.

    row_ids: read only these rows (filtered while reading), so the 2.3M-row core_train pool is not loaded whole.
    """
    where = ds.field("row_id").isin(sorted(set(row_ids))) if row_ids is not None else None
    base = Path(root or paths.OF_DATA) / "index"
    pools = pools or sorted(p.name for p in base.iterdir() if p.is_dir())
    files = [f for pool in pools for f in sorted(paths.index_dir(pool, root).glob("*.parquet"))]
    if not files:
        raise FileNotFoundError(f"no index files under {base} for pools {pools}")
    index = pd.concat([load_index(pool, list(columns), root=root, filter=where)
                       for pool in sorted({f.parent.name for f in files})], ignore_index=True)
    dup = index["row_id"].duplicated()
    if dup.any():
        raise ValueError(f"index has {int(dup.sum())} duplicate row_ids, e.g. {index.loc[dup, 'row_id'].iloc[0]}")
    return index


def canonical_names(path: Path | str = paths.TAXONOMY_CSV) -> dict[str, str]:
    """Raw model string -> canonical name from the taxonomy, e.g. stable-diffusion-v1-5 -> sd-1.5."""
    tax = pd.read_csv(path, usecols=["model", "canonical"]).dropna()
    return dict(zip(tax["model"].str.strip(), tax["canonical"].str.strip()))


def attach_index(preds: pd.DataFrame, index: pd.DataFrame, group_map: dict | None = None) -> pd.DataFrame:
    """Join predictions to the index on row_id and add a `generator` column.

    Raises on duplicate (set, row_id) predictions, row_ids missing from the index, or mismatched labels.
    group_map (raw model string -> canonical name) merges duplicate names; unmapped strings stay as they are.
    """
    dup = preds.duplicated(["set", "row_id"])
    if dup.any():
        raise ValueError(f"{int(dup.sum())} duplicate predictions (same set and row_id)")
    missing = ~preds["row_id"].isin(index["row_id"])
    if missing.any():
        raise ValueError(f"{int(missing.sum())} predicted row_ids not in the index, e.g. "
                         f"{preds.loc[missing, 'row_id'].iloc[0]}")
    df = preds.merge(index.rename(columns={"label": "index_label"}), on="row_id", how="left",
                     validate="many_to_one")
    bad = df["label"].astype(int) != (df["index_label"] == "fake").astype(int)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} rows where the predicted label disagrees with the index label")
    model = df["model"]
    df["generator"] = model.map(group_map).fillna(model) if group_map else model
    return df.drop(columns="index_label")


# ---- metrics on one set (labels: 1 = fake) ----------------------------------------------------------------

def tpr_at_fpr(y, p, fpr_target: float = FPR_TARGET) -> float:
    """Highest TPR among thresholds with FPR <= fpr_target."""
    fpr, tpr, _ = roc_curve(y, p, drop_intermediate=False)
    return float(tpr[fpr <= fpr_target].max())


def oracle_f1(y, p) -> float:
    """Best F1 over all thresholds on this set."""
    precision, recall, _ = precision_recall_curve(y, p)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(precision), where=(precision + recall) > 0)
    return float(f1.max())


def score(y, p, tau: float) -> dict:
    """All point metrics; NaN when a class is missing."""
    y, p = check_scores(y, p)
    tau = check_tau(tau)
    if not has_both_classes(y):
        return {m: float("nan") for m in METRICS}
    pred = (p >= tau).astype(int)
    return {
        "f1": float(f1_score(y, pred, zero_division=0.0)),
        "auroc": float(roc_auc_score(y, p)),
        "tpr_at_5fpr": tpr_at_fpr(y, p),
        "balanced_acc": float(balanced_accuracy_score(y, pred)),
        "oracle_f1": oracle_f1(y, p),
    }


def score_resamples(y: np.ndarray, p: np.ndarray, tau: float, idx: np.ndarray) -> dict[str, np.ndarray]:
    """score() for many resamples at once: idx [B, n] -> {metric: [B]}.

    One sort per resample instead of five sklearn calls. Equal to score() to float precision, ties included
    (tied scores form one ROC point, as in sklearn). Inputs are already checked; both classes are present.
    """
    Y, S = y[idx].astype(bool), p[idx]
    n_res, n = Y.shape
    pos = Y.sum(1).astype(float)
    neg = n - pos
    pred = S >= tau
    tp = (pred & Y).sum(1)
    fp = (pred & ~Y).sum(1)
    den = tp + fp + pos                                         # 2TP + FP + FN
    f1 = np.divide(2 * tp, den, out=np.zeros(n_res), where=den > 0)
    bal = (tp / pos + (neg - fp) / neg) / 2

    order = np.argsort(-S, axis=1, kind="stable")
    s, ys = np.take_along_axis(S, order, 1), np.take_along_axis(Y, order, 1)
    last = np.ones_like(ys)
    last[:, :-1] = s[:, 1:] != s[:, :-1]                        # last row of each run of tied scores
    end = np.where(last, np.arange(n), n)
    end = np.minimum.accumulate(end[:, ::-1], axis=1)[:, ::-1]  # every row -> the end of its tie run
    tps = np.take_along_axis(np.cumsum(ys, 1), end, 1)
    fps = np.take_along_axis(np.cumsum(~ys, 1), end, 1)
    tpr, fpr = tps / pos[:, None], fps / neg[:, None]
    zero = np.zeros((n_res, 1))
    tx, fx = np.hstack([zero, tpr]), np.hstack([zero, fpr])
    return {
        "f1": f1,
        "auroc": (np.diff(fx, axis=1) * (tx[:, 1:] + tx[:, :-1]) / 2).sum(1),
        "tpr_at_5fpr": np.where(fpr <= FPR_TARGET, tpr, 0.0).max(1),
        "balanced_acc": bal,
        "oracle_f1": np.maximum((2 * tps / (tps + fps + pos[:, None])).max(1), 0.0),
    }


def stratified_resample(y, rng) -> np.ndarray:
    """Bootstrap indices drawn with replacement within each class (class counts unchanged)."""
    y = np.asarray(y)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    return np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])


def bootstrap_ci(y, p, tau: float, n_boot: int = N_BOOT, seed: int = 0, level: float = 0.95) -> dict:
    """Percentile CI for every metric from stratified resamples; deterministic for a given seed."""
    if int(n_boot) != n_boot or n_boot < 1:
        raise ValueError(f"n_boot must be a positive integer, got {n_boot}")
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be between 0 and 1, got {level}")
    y, p = check_scores(y, p)
    tau = check_tau(tau)
    if not has_both_classes(y):
        return {m: (float("nan"), float("nan")) for m in METRICS}
    rng = np.random.default_rng(seed)
    idx = np.stack([stratified_resample(y, rng) for _ in range(int(n_boot))])
    parts = [score_resamples(y, p, tau, idx[i:i + 100]) for i in range(0, len(idx), 100)]  # bounds memory
    draws = {m: np.concatenate([d[m] for d in parts]) for m in METRICS}
    lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    return {m: (float(np.nanpercentile(draws[m], lo)), float(np.nanpercentile(draws[m], hi))) for m in METRICS}


# ---- balanced per-group evaluation ------------------------------------------------------------------------

def balanced_set(df: pd.DataFrame, group: str, by: str = "generator", seed: int = 0) -> tuple[pd.DataFrame, int]:
    """One group's fakes plus an equal number of reals from the same rows.

    Fakes are subsampled when reals are fewer. Rows are sorted by row_id first, so the sample depends only on
    the seed, the group name and the row ids, not on input order. Returns (rows, fakes_dropped).
    """
    if "row_id" in df:
        df = df.sort_values("row_id", kind="stable")
    rng = np.random.default_rng([seed, zlib.crc32(str(group).encode())])
    fakes = df[(df["label"] == 1) & (df[by] == group)]
    reals = df[df["label"] == 0]
    n = min(len(fakes), len(reals))
    take_f = fakes.iloc[np.sort(rng.choice(len(fakes), n, replace=False))] if n < len(fakes) else fakes
    take_r = reals.iloc[np.sort(rng.choice(len(reals), n, replace=False))]
    return pd.concat([take_f, take_r]), len(fakes) - n


def detection_rate(p_fakes, tau: float, n_boot: int = N_BOOT, seed: int = 0,
                   level: float = 0.95) -> tuple[float, float, float]:
    """Share of fakes with p_fake >= tau (TPR at tau), with a bootstrap CI. Needs no reals."""
    p = np.asarray(p_fakes, dtype=np.float64)
    if len(p) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = (p[rng.integers(0, len(p), (int(n_boot), len(p)))] >= tau).mean(1)
    lo, hi = np.percentile(draws, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float((p >= tau).mean()), float(lo), float(hi)


def evaluate_groups(df: pd.DataFrame, tau: float, by: str = "generator", sets=None,
                    n_boot: int = N_BOOT, seed: int = 0) -> pd.DataFrame:
    """One row per (set, fake group): counts, point metrics and bootstrap CIs on a balanced set.

    In a set without reals the group's fakes are kept as they are: the binary metrics stay NaN and only
    tpr_at_tau is reported (status "fake-only").
    """
    tau = check_tau(tau)
    rows = []
    for set_name in sets or sorted(df["set"].unique()):
        part = df[df["set"] == set_name]
        fake_only = not (part["label"] == 0).any()
        for group in sorted(part.loc[part["label"] == 1, by].unique()):
            if fake_only:
                bal, dropped = part[(part["label"] == 1) & (part[by] == group)], 0
            else:
                bal, dropped = balanced_set(part, group, by=by, seed=seed)
            y, p = bal["label"].to_numpy(), bal["p_fake"].to_numpy()
            n_fake, n_real = int(y.sum()), int(len(y) - y.sum())
            row = {"set": set_name, "group_by": by, "group": group, "n_fake": n_fake, "n_real": n_real,
                   "fakes_dropped": dropped, "small": min(n_fake, n_real) < MIN_PER_CLASS,
                   "status": "fake-only: detection rate at tau only" if fake_only else "ok"}
            row.update(score(y, p, tau))
            for m, (lo, hi) in bootstrap_ci(y, p, tau, n_boot=n_boot, seed=seed).items():
                row[f"{m}_lo"], row[f"{m}_hi"] = lo, hi
            row["tpr_at_tau"], row["tpr_at_tau_lo"], row["tpr_at_tau_hi"] = detection_rate(p[y == 1], tau, n_boot, seed)
            rows.append(row)
    return pd.DataFrame(rows)


def pooled_reference(df: pd.DataFrame, tau: float, set_name: str, groups=None, by: str = "lineage",
                     seed: int = 0) -> dict:
    """Point metrics on one set, pooling the fakes of `groups` (default all) against an equal number of reals."""
    part = df[df["set"] == set_name]
    if groups is not None:
        part = part[(part["label"] == 0) | part[by].isin(groups)]
    part = part.assign(_all=np.where(part["label"] == 1, "fakes", "reals"))
    bal, _ = balanced_set(part, "fakes", by="_all", seed=seed)
    return score(bal["label"], bal["p_fake"], tau)


def generalization_gap(table: pd.DataFrame, reference, metrics=("f1", "auroc"), on: str = "group") -> pd.DataFrame:
    """Add gap_<metric> = reference - value (positive = worse than the reference).

    reference: a dict of scalars (e.g. from pooled_reference) or an evaluate_groups table matched on `on`.
    """
    out = table.copy()
    if isinstance(reference, pd.DataFrame):
        ref = reference.set_index(on)
        if ref.index.duplicated().any():
            raise ValueError("reference table has repeated groups; filter it to one set first")
        for m in metrics:
            out[f"gap_{m}"] = out[on].map(ref[m]) - out[m]
    else:
        for m in metrics:
            out[f"gap_{m}"] = reference[m] - out[m]
    return out


def mean_sd(tables: list[pd.DataFrame], seeds: list[int], keys=("set", "group_by", "group"),
            metrics=METRICS) -> pd.DataFrame:
    """Mean and sample sd of each metric across seeds; one evaluate_groups table per seed."""
    if len(tables) != len(seeds):
        raise ValueError(f"{len(tables)} tables but {len(seeds)} seeds")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"duplicate seeds: {seeds}")
    allt = pd.concat([t.assign(seed=s) for t, s in zip(tables, seeds)], ignore_index=True)
    if allt.duplicated([*keys, "seed"]).any():
        raise ValueError("a table has repeated rows for the same keys")
    g = allt.groupby(list(keys))[list(metrics)]
    out = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_sd"))
    out["n_seeds"] = g.size()
    return out.reset_index()


# ---- command line -----------------------------------------------------------------------------------------

def analysis_dir(run_dir: Path | str) -> Path:
    """<data root>/analysis/<run_id> for a run in <data root>/runs/<run_id>."""
    run_dir = Path(run_dir)
    return run_dir.parent.parent / "analysis" / run_dir.name


def sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inputs_of(run_dir: Path) -> dict:
    """What a run's analysis CSVs depend on (contents, not file times: SFTP uploads change the times)."""
    return {"preds_sha256": sha256(Path(run_dir) / "preds.parquet"), "taxonomy_sha256": sha256(paths.TAXONOMY_CSV)}


def read_source(run_dir: Path) -> dict | None:
    path = analysis_dir(run_dir) / "source.json"
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def analysis_current(run_dir: Path) -> bool:
    """True when both CSVs exist and were computed from the current predictions and taxonomy."""
    out = analysis_dir(run_dir)
    src = read_source(run_dir)
    if src is None or not all((out / f"per_{by}.csv").exists() for by in ("generator", "lineage")):
        return False
    return all(src.get(k) == v for k, v in inputs_of(run_dir).items())


def up_to_date(run_dir: Path, n_boot: int = N_BOOT, seed: int = 0) -> bool:
    """analysis_current, and computed with the same bootstrap settings."""
    src = read_source(run_dir) or {}
    return analysis_current(run_dir) and src.get("n_boot") == n_boot and src.get("seed") == seed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pick = ap.add_mutually_exclusive_group(required=True)
    pick.add_argument("--run", nargs="+", help="run directories")
    pick.add_argument("--all", action="store_true", help="every ready run from analysis.run_catalog")
    ap.add_argument("--data-root", default=None, help="root holding runs/ and logs/ for --all (default ~/of_data)")
    ap.add_argument("--no-queue", action="store_true", help="with --all: trust the artifacts, not queue.log")
    ap.add_argument("--allow-unlogged", action="store_true", help="with --all: accept complete runs missing from "
                    "queue.log (renamed runs the queue has not reached yet)")
    ap.add_argument("--force", action="store_true", help="with --all: recompute runs that are up to date")
    ap.add_argument("--index-root", default=None, help="root holding index/<pool>/ (default: --data-root)")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    if args.all:
        from analysis.run_catalog import catalog
        cat = catalog(args.data_root, use_queue=not args.no_queue, allow_unlogged=args.allow_unlogged)
        for _, r in cat[~cat["ready"]].iterrows():
            print(f"skip {r['run_id']}: {r['status']}")
        if args.allow_unlogged:
            print("WARNING: --allow-unlogged accepts runs that queue.log does not confirm")
        run_dirs = [Path(p) for p in cat.loc[cat["ready"], "path"]]
        todo = [d for d in run_dirs if args.force or not up_to_date(d, args.n_boot, args.seed)]
        print(f"{len(run_dirs)} ready runs, {len(run_dirs) - len(todo)} already up to date, {len(todo)} to compute")
        if not todo:
            return 0
    else:
        todo = [Path(p) for p in args.run]

    needed = set().union(*(pq.read_table(d / "preds.parquet", columns=["row_id"]).column("row_id").to_pylist()
                           for d in todo))
    index = read_index(args.index_root or args.data_root, row_ids=needed)
    group_map = canonical_names()
    for run_dir in todo:
        run = read_run(run_dir)
        df = attach_index(run["preds"], index, group_map=group_map)
        out = analysis_dir(run_dir)
        out.mkdir(parents=True, exist_ok=True)
        for by in ("generator", "lineage"):
            table = evaluate_groups(df, run["card"]["tau"], by=by, n_boot=args.n_boot, seed=args.seed)
            table.insert(0, "run_id", run["run_id"])
            table.insert(1, "mock", run["mock"])
            table.to_csv(out / f"per_{by}.csv", index=False)
        (out / "source.json").write_text(json.dumps(
            {**inputs_of(run_dir), "run_id": run["run_id"], "n_boot": args.n_boot, "seed": args.seed}, indent=2))
        tag = "MOCK run (synthetic numbers)" if run["mock"] else "run"
        ckpt = "" if run["has_checkpoint"] else ", no checkpoint"
        print(f"{tag} {run['run_id']}{ckpt} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
