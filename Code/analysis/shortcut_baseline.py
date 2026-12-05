"""E3.1 metadata-only shortcut baseline (PLAN section 7): can file headers alone, without pixels, tell real
from fake? A high score means the dataset carries metadata shortcuts; it does not show that the CNN uses them
(the flip tests, E3.3, address that).

    cd Code && ~/dl-venv/bin/python -m analysis.shortcut_baseline              # on the AWS remote, CPU only

Requires a scikit-learn whose HistGradientBoostingClassifier.fit accepts X_val/y_val (dev-set early
stopping); the remote's 1.9.0 does, 1.6.1 does not.

Required by PLAN.md:
  - HistGradientBoostingClassifier on the 12 header features of section 7 E3.1; no pixels are decoded.
  - Trained on the full core_train header table; 5% dev split grouped by prompt; early stopping and the
    threshold use dev only (section 6).
  - F1 and AUROC on validation, core/test, Reddit and the supplements, on class-balanced sets with 95%
    bootstrap CIs (sections 6, 9); permutation importance; the best single-feature rule.
  - The fitted classifier is saved for the app's Shortcut lens (section 13).

Implementation decisions (for review):
  - Rows: every core_train row with a readable header, minus configs/splits.yaml never_use_lineages
    (exclude = tiny-random-sana noise, unmapped). The CNN-only test-only lineages/styles are not removed.
  - Dev: row_hash(prompt_hash) < 0.05, or row_hash(row_id) for rows without a prompt (the reals).
  - Classifier: sklearn defaults (learning_rate 0.1, 31 leaves) with max_iter 300, early stopping on dev
    (10 rounds, log loss), class_weight="balanced", random_state=seed. No hyperparameter search.
  - tau: Youden's J on dev, the rule of models.runs.youden_threshold.
  - Evaluation: each set is class-balanced with analysis.metrics.balanced_set; a pool that is missing or has
    no reals is reported as incomplete (no reals are borrowed from elsewhere).
  - Permutation importance: ROC-AUC drop on a class-balanced dev sample of at most 100k rows, 5 repeats.
    Correlated size features share importance.
  - Single-feature rules: one rule per feature, fit on train by balanced accuracy (numeric: best of 256
    quantile thresholds and both directions, missing values as their own branch; categorical: the categories
    whose share of fakes exceeds their share of reals). The best rule is chosen by dev balanced accuracy.

Outputs: results/metadata_metrics.csv, results/metadata_importance.csv, results/metadata_single_feature.csv
(real runs only) and <OF_DATA>/shortcut/metadata_hgb/{model.joblib, meta.json} (outside git).

Owner: Analysis & App.
"""
from __future__ import annotations

import argparse
import inspect
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, roc_curve

from analysis import metrics as M
from common import paths
from etl.census import load_index
from etl.header_feats import header_features
from etl.selection import row_hash

FEATURES = ["fmt", "width", "height", "megapixels", "aspect", "w_mod64", "h_mod64", "bytes_per_pixel",
            "jpeg_quality", "jpeg_subsampling", "has_exif", "has_icc"]
CATEGORIES = {"fmt": ["JPEG", "PNG", "WEBP", "other"], "jpeg_subsampling": ["444", "422", "420", "none"]}
CATEGORICAL = [f in CATEGORIES for f in FEATURES]
RULE_CATEGORICAL = {"fmt", "jpeg_subsampling", "has_exif", "has_icc"}  # treated as categories in the rules

INDEX_COLUMNS = ["row_id", "label", "model", "lineage", "prompt_hash", "header_ok", "fmt", "width", "height",
                 "file_bytes", "jpeg_quality", "jpeg_subsampling", "has_exif", "has_icc"]
TRAIN_POOL = "core_train"
EVAL_POOLS = ["core_validation", "core_test", "reddit_test", "supplement_t2i", "supplement_edit"]
DEV_FRAC = 0.05
MAX_ITER = 300
IMPORTANCE_ROWS = 100_000
IMPORTANCE_REPEATS = 5
RULE_CUTS = 256
MODEL_DIR = paths.OF_DATA / "shortcut" / "metadata_hgb"


# Features (shared by training, evaluation and the app)

def _codes(values: pd.Series, name: str) -> np.ndarray:
    """Fixed category codes; unknown values map to the last category (other / none)."""
    cats = CATEGORIES[name]
    lut = {c: i for i, c in enumerate(cats)}
    return values.map(lambda v: lut.get(v, len(cats) - 1)).to_numpy(np.float32)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Header columns (index or header_features names) -> the 12 features, float32, fixed order."""
    w = df["width"].to_numpy(np.float64)
    h = df["height"].to_numpy(np.float64)
    pixels = np.where((w > 0) & (h > 0), w * h, np.nan)
    out = pd.DataFrame({
        "fmt": _codes(df["fmt"], "fmt"),
        "width": w,
        "height": h,
        "megapixels": pixels / 1e6,
        "aspect": w / np.where(h > 0, h, np.nan),
        "w_mod64": w % 64,
        "h_mod64": h % 64,
        "bytes_per_pixel": df["file_bytes"].to_numpy(np.float64) / pixels,
        "jpeg_quality": pd.to_numeric(df["jpeg_quality"], errors="coerce").to_numpy(np.float64),  # NaN if not JPEG
        "jpeg_subsampling": _codes(df["jpeg_subsampling"], "jpeg_subsampling"),
        "has_exif": df["has_exif"].astype("boolean").fillna(False).to_numpy(bool),
        "has_icc": df["has_icc"].astype("boolean").fillna(False).to_numpy(bool),
    }, index=df.index)
    return out[FEATURES].astype(np.float32)


def features_from_bytes(data: bytes) -> pd.DataFrame:
    """One image file -> one feature row, with the same code path as the index (for the Shortcut lens)."""
    hf = header_features(data)
    if not hf["header_ok"]:
        raise ValueError("unreadable image header")
    return build_features(pd.DataFrame([hf]))


# Data

def never_use_lineages() -> list[str]:
    return yaml.safe_load((paths.CONFIG_DIR / "splits.yaml").read_text())["never_use_lineages"]


def load_pool(pool: str, root: Path | str | None = None) -> tuple[pd.DataFrame | None, dict]:
    """Read one pool's header rows. Returns (rows, counts), or (None, counts) if the pool is missing."""
    if not paths.index_dir(pool, root).is_dir():
        return None, {"pool": pool, "status": "incomplete: pool not found"}
    df = load_index(pool, INDEX_COLUMNS, root=root)
    ok = df["header_ok"].fillna(False).astype(bool)
    never = df["lineage"].isin(never_use_lineages())
    counts = {"pool": pool, "rows": len(df), "unreadable": int((~ok).sum()), "never_use": int((ok & never).sum())}
    df = df[ok & ~never].reset_index(drop=True)
    df["y"] = (df["label"] == "fake").astype(np.int8)
    counts.update(used=len(df), fake=int(df["y"].sum()), real=int(len(df) - df["y"].sum()), status="ok")
    return df, counts


def dev_mask(df: pd.DataFrame, frac: float = DEV_FRAC) -> np.ndarray:
    """PLAN section 6 dev split: grouped by prompt_hash; rows without a prompt (reals) use their row_id."""
    key = df["prompt_hash"].where(df["prompt_hash"].notna() & (df["prompt_hash"] != ""), df["row_id"])
    uniq = pd.unique(key)
    h = dict(zip(uniq, (row_hash(str(k)) for k in uniq)))
    return (key.map(h) < frac).to_numpy()


# Classifier

def supports_dev_early_stopping() -> bool:
    return "X_val" in inspect.signature(HistGradientBoostingClassifier.fit).parameters


def require_dev_early_stopping() -> None:
    """Refuse older scikit-learn instead of silently changing the early-stopping method."""
    if not supports_dev_early_stopping():
        raise RuntimeError(f"scikit-learn {sklearn.__version__} cannot early-stop on a given dev set (fit has no "
                           "X_val); E3.1 requires it (PLAN section 6). Run on the AWS remote (scikit-learn 1.9.0).")


def fit_model(X_train, y_train, X_dev, y_dev, seed: int = 0) -> HistGradientBoostingClassifier:
    """Fit with early stopping on the dev set only."""
    require_dev_early_stopping()
    model = HistGradientBoostingClassifier(
        learning_rate=0.1, max_iter=MAX_ITER, max_leaf_nodes=31, categorical_features=CATEGORICAL,
        early_stopping=True, n_iter_no_change=10, scoring="loss", class_weight="balanced", random_state=seed)
    return model.fit(X_train, y_train, X_val=X_dev, y_val=y_dev)


def youden_tau(y, p) -> float:
    """Threshold maximizing TPR - FPR; predict fake when p >= tau (same rule as models.runs)."""
    fpr, tpr, thr = roc_curve(y, p)
    return float(np.clip(thr[1:][np.argmax((tpr - fpr)[1:])], 0.0, 1.0))


def p_fake(model, X) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def save_model(model, meta: dict, model_dir: Path | str = MODEL_DIR) -> Path:
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_dir / "model.joblib")
    (model_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return model_dir


def load_model(model_dir: Path | str = MODEL_DIR):
    """(model, meta). The feature list must match this module, so the app encodes exactly like training."""
    model_dir = Path(model_dir)
    meta = json.loads((model_dir / "meta.json").read_text())
    if meta["features"] != FEATURES or meta["categories"] != CATEGORIES:
        raise ValueError("saved model was trained with a different feature definition")
    return joblib.load(model_dir / "model.joblib"), meta


# Evaluation

def balanced_rows(y: np.ndarray, row_id, seed: int = 0) -> np.ndarray:
    """Positions of a class-balanced sample (analysis.metrics.balanced_set), deterministic by row_id."""
    df = pd.DataFrame({"row_id": np.asarray(row_id), "label": y, "_all": np.where(y == 1, "fakes", "reals"),
                       "pos": np.arange(len(y))})
    bal, _ = M.balanced_set(df, "fakes", by="_all", seed=seed)
    return bal["pos"].to_numpy()


def evaluate_set(name: str, y, p, tau: float, n_boot: int = M.N_BOOT, seed: int = 0) -> dict:
    """One results row: counts, analysis.metrics.score and bootstrap CIs. Incomplete if a class is missing."""
    y, p = np.asarray(y), np.asarray(p)
    row = {"set": name, "group_by": "set", "group": "all", "n_fake": int(y.sum()), "n_real": int(len(y) - y.sum())}
    if not M.has_both_classes(y):
        missing = "reals" if row["n_real"] == 0 else "fakes"
        row.update(small=True, status=f"incomplete: no {missing}", **{m: np.nan for m in M.METRICS})
        return row
    row.update(M.score(y, p, tau))
    for m, (lo, hi) in M.bootstrap_ci(y, p, tau, n_boot=n_boot, seed=seed).items():
        row[f"{m}_lo"], row[f"{m}_hi"] = lo, hi
    row["small"] = min(row["n_fake"], row["n_real"]) < M.MIN_PER_CLASS
    row["status"] = "ok"
    return row


def incomplete_row(name: str, status: str) -> dict:
    return {"set": name, "group_by": "set", "group": "all", "n_fake": 0, "n_real": 0, "small": True,
            "status": status, **{m: np.nan for m in M.METRICS}}


def evaluate_pool(pool: str, root, model, tau: float, n_boot: int = M.N_BOOT, seed: int = 0):
    """Load, balance and score one evaluation pool. Returns (results row, (X, y) for the rules or None).

    A pool that is missing, or has no rows left after filtering, is reported as incomplete without scoring.
    """
    edf, counts = load_pool(pool, root)
    if edf is None:
        return incomplete_row(pool, counts["status"]), None
    if edf.empty:
        return incomplete_row(pool, "incomplete: no usable rows after filtering"), None
    X, y = build_features(edf).to_numpy(), edf["y"].to_numpy()
    rule_set = None
    if M.has_both_classes(y):
        pos = balanced_rows(y, edf["row_id"].to_numpy(), seed)
        X, y = X[pos], y[pos]
        rule_set = (X, y)
    return evaluate_set(pool, y, p_fake(model, X), tau, n_boot, seed), rule_set


def permutation_table(model, X_dev, y_dev, row_id, seed: int = 0) -> pd.DataFrame:
    """Permutation importance (ROC-AUC drop) on a class-balanced dev sample of at most IMPORTANCE_ROWS."""
    pos = balanced_rows(y_dev, row_id, seed)
    if len(pos) > IMPORTANCE_ROWS:
        rng = np.random.default_rng(seed)
        fakes, reals = pos[y_dev[pos] == 1], pos[y_dev[pos] == 0]
        k = IMPORTANCE_ROWS // 2
        pos = np.sort(np.r_[rng.choice(fakes, k, replace=False), rng.choice(reals, k, replace=False)])
    r = permutation_importance(model, X_dev[pos], y_dev[pos], scoring="roc_auc",
                               n_repeats=IMPORTANCE_REPEATS, random_state=seed)
    return (pd.DataFrame({"feature": FEATURES, "importance_mean": r.importances_mean,
                          "importance_std": r.importances_std, "n_rows": len(pos),
                          "n_repeats": IMPORTANCE_REPEATS, "scoring": "roc_auc_drop"})
            .sort_values("importance_mean", ascending=False, ignore_index=True))


# Single-feature rules (objective: balanced accuracy everywhere)

def fit_rule(x: np.ndarray, y: np.ndarray, feature: str) -> dict:
    """Best one-feature rule on training data by balanced accuracy."""
    n_fake, n_real = int(y.sum()), int(len(y) - y.sum())
    if feature in RULE_CATEGORICAL:
        cats = np.unique(x[~np.isnan(x)])
        fake_cats = [float(c) for c in cats
                     if (y[x == c].sum() / n_fake) > (((x == c) & (y == 0)).sum() / n_real)]
        return {"feature": feature, "kind": "categorical", "fake_values": fake_cats}

    nan = np.isnan(x)
    f_nan, r_nan = int(y[nan].sum()), int((nan & (y == 0)).sum())
    nan_label = 1 if f_nan / n_fake >= r_nan / n_real else 0
    nan_gain = f_nan / n_fake if nan_label == 1 else r_nan / n_real
    xf, xr = np.sort(x[~nan & (y == 1)]), np.sort(x[~nan & (y == 0)])
    cuts = np.unique(np.quantile(x[~nan], np.linspace(0, 1, RULE_CUTS))) if (~nan).any() else np.array([0.0])
    f_above = len(xf) - np.searchsorted(xf, cuts, side="right")
    r_above = len(xr) - np.searchsorted(xr, cuts, side="right")
    above = (f_above / n_fake + (len(xr) - r_above) / n_real + nan_gain) / 2  # fake if x > cut
    below = ((len(xf) - f_above) / n_fake + r_above / n_real + nan_gain) / 2  # fake if x <= cut
    i, j = int(np.argmax(above)), int(np.argmax(below))
    direction, cut = (">", cuts[i]) if above[i] >= below[j] else ("<=", cuts[j])
    return {"feature": feature, "kind": "threshold", "direction": direction, "threshold": float(cut),
            "nan_label": nan_label}


def apply_rule(rule: dict, X: np.ndarray) -> np.ndarray:
    x = X[:, FEATURES.index(rule["feature"])]
    if rule["kind"] == "categorical":
        return np.isin(x, rule["fake_values"]).astype(np.int8)
    pred = x > rule["threshold"] if rule["direction"] == ">" else x <= rule["threshold"]
    return np.where(np.isnan(x), rule["nan_label"], pred).astype(np.int8)


def balanced_accuracy(y, pred) -> float:
    y, pred = np.asarray(y), np.asarray(pred)
    return float(((pred[y == 1] == 1).mean() + (pred[y == 0] == 0).mean()) / 2)


def rule_text(rule: dict) -> str:
    f = rule["feature"]
    if rule["kind"] == "categorical":
        names = [CATEGORIES[f][int(v)] if f in CATEGORIES else str(int(v)) for v in rule["fake_values"]]
        return f"fake if {f} in {names}, else real" if names else "always real"
    missing = "fake" if rule["nan_label"] == 1 else "real"
    return f"fake if {f} {rule['direction']} {rule['threshold']:.4g}, else real (missing: {missing})"


def single_feature_table(X_tr, y_tr, X_dev, y_dev, eval_sets: dict) -> pd.DataFrame:
    """One rule per feature (fit on train), dev balanced accuracy, and the best rule's score on each set.

    eval_sets: name -> (X, y), already class-balanced. Only dev is used to choose the best rule.
    """
    rows = []
    for f in FEATURES:
        rule = fit_rule(X_tr[:, FEATURES.index(f)], y_tr, f)
        rows.append({"feature": f, "rule": rule_text(rule),
                     "train_balanced_acc": balanced_accuracy(y_tr, apply_rule(rule, X_tr)),
                     "dev_balanced_acc": balanced_accuracy(y_dev, apply_rule(rule, X_dev)),
                     "_rule": rule})
    table = pd.DataFrame(rows)
    best = int(table["dev_balanced_acc"].idxmax())
    table["best"] = table.index == best
    for name, (X, y) in eval_sets.items():
        pred = apply_rule(table.loc[best, "_rule"], X)
        table.loc[best, f"{name}_balanced_acc"] = balanced_accuracy(y, pred)
        table.loc[best, f"{name}_f1"] = float(f1_score(y, pred, zero_division=0.0))
    return table.drop(columns="_rule").sort_values("dev_balanced_acc", ascending=False, ignore_index=True)


# Command line

def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=paths.CODE_DIR, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=None, help="root holding index/<pool>/ (default OF_DATA)")
    ap.add_argument("--train-pool", default=TRAIN_POOL)
    ap.add_argument("--eval-pools", nargs="*", default=EVAL_POOLS)
    ap.add_argument("--results-dir", default=str(paths.RESULTS_DIR))
    ap.add_argument("--model-dir", default=str(MODEL_DIR))
    ap.add_argument("--n-boot", type=int, default=M.N_BOOT)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    require_dev_early_stopping()  # fail before loading 2.3M rows

    df, counts = load_pool(args.train_pool, args.data_root)
    if df is None:
        raise FileNotFoundError(f"training pool {args.train_pool!r} not found under {args.data_root or paths.OF_DATA}")
    print(f"{args.train_pool}: {counts}")
    X = build_features(df).to_numpy()
    y = df["y"].to_numpy()
    row_id = df["row_id"].to_numpy()
    dev = dev_mask(df)
    del df
    X_tr, y_tr, X_dev, y_dev, id_dev = X[~dev], y[~dev], X[dev], y[dev], row_id[dev]
    del X, row_id
    print(f"train {len(y_tr):,} rows ({int(y_tr.sum()):,} fake), dev {len(y_dev):,} rows ({int(y_dev.sum()):,} fake)")

    model = fit_model(X_tr, y_tr, X_dev, y_dev, seed=args.seed)
    p_dev = p_fake(model, X_dev)
    tau = youden_tau(y_dev, p_dev)
    print(f"fitted {model.n_iter_} iterations (early stopping on dev); tau {tau:.4f}")

    rows, rule_sets = [], {}
    pos = balanced_rows(y_dev, id_dev, args.seed)
    rows.append(evaluate_set("dev", y_dev[pos], p_dev[pos], tau, args.n_boot, args.seed))
    rule_sets["dev"] = (X_dev[pos], y_dev[pos])
    for pool in args.eval_pools:
        row, rule_set = evaluate_pool(pool, args.data_root, model, tau, args.n_boot, args.seed)
        if rule_set is not None:
            rule_sets[pool] = rule_set
        print(f"{pool}: {row['status']} (fake {row['n_fake']:,}, real {row['n_real']:,}) "
              f"F1 {row['f1']:.4f} AUROC {row['auroc']:.4f}")
        rows.append(row)

    metrics_table = pd.DataFrame(rows)
    importance = permutation_table(model, X_dev, y_dev, id_dev, args.seed)
    rules = single_feature_table(X_tr, y_tr, X_dev, y_dev, rule_sets)

    results = Path(args.results_dir)
    results.mkdir(parents=True, exist_ok=True)
    metrics_table.to_csv(results / "metadata_metrics.csv", index=False)
    importance.to_csv(results / "metadata_importance.csv", index=False)
    rules.to_csv(results / "metadata_single_feature.csv", index=False)

    meta = {"features": FEATURES, "categories": CATEGORIES, "tau": tau, "seed": args.seed,
            "train_pool": args.train_pool, "n_train": int(len(y_tr)), "n_dev": int(len(y_dev)),
            "n_iter": int(model.n_iter_), "dev_rule": f"row_hash(prompt_hash or row_id) < {DEV_FRAC}",
            "excluded_lineages": never_use_lineages(), "pool_counts": counts,
            "sklearn": sklearn.__version__, "git_commit": git_commit(),
            "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    model_dir = save_model(model, meta, args.model_dir)
    best = rules.loc[rules["best"]].iloc[0]
    print(f"best single-feature rule: {best['rule']} (dev balanced accuracy {best['dev_balanced_acc']:.4f})")
    print(f"wrote {results}/metadata_*.csv and {model_dir}")
    incomplete = metrics_table.loc[metrics_table["status"] != "ok", "set"].tolist()
    if incomplete:
        print(f"INCOMPLETE evaluation sets: {incomplete}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
