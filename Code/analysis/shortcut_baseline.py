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

Evaluation only (--evaluate-only): no training. The saved classifier and its tau are loaded (the exact scikit-learn
version it was saved with is required) and scored on the test rows of a split file, by default
<OF_DATA>/splits/baseline/all_families.parquet: the same images the CNN baseline was scored on. Per-lineage and
per-generator tables use analysis.metrics.evaluate_groups, whose balanced samples depend only on row ids, group and
seed, so they pair the same images as the CNN's analysis tables. Permutation importance and the single-feature
rules are recomputed with the same code on the rebuilt train/dev split (deterministic), without refitting the
classifier. The model folder is only read; its file hashes are checked before and after.

    cd Code && nice -n 10 ~/dl-venv/bin/python -m analysis.shortcut_baseline --evaluate-only
    # -> <OF_DATA>/analysis/metadata/: metadata_metrics.csv, metadata_per_lineage.csv, metadata_per_generator.csv,
    #    metadata_importance.csv, metadata_single_feature.csv, metadata_eval_source.json, and metadata_preds.parquet
    #    (every scored row: row_id, set, label, p_fake, model, lineage, generator; analysis.figures checks these
    #    row ids against the CNN baseline's preds.parquet before comparing the two). metadata_eval_source.json is
    #    removed when an evaluation starts and written last, with the SHA-256 of every output it wrote; outputs
    #    of an earlier evaluation that this one did not produce (nothing scored) are removed.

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
import pyarrow.dataset as ds
import pyarrow.parquet as pq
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
DEFAULT_SPLIT = "baseline/all_families"      # the CNN baseline's split: E3.1 is scored on its test rows
TEST_PREFIX = "test:"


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


# Evaluation only: the saved classifier on the CNN baseline's test rows

def load_model_checked(model_dir: Path | str = MODEL_DIR):
    """load_model, refusing any scikit-learn version other than the one the classifier was saved with."""
    model_dir = Path(model_dir)
    for f in ("meta.json", "model.joblib"):
        if not (model_dir / f).is_file():
            raise FileNotFoundError(f"{model_dir / f} not found; train the classifier first (without --evaluate-only)")
    saved = json.loads((model_dir / "meta.json").read_text()).get("sklearn")
    if saved != sklearn.__version__:
        raise RuntimeError(f"the classifier was saved with scikit-learn {saved}; this environment has "
                           f"{sklearn.__version__}. Run where they match (the AWS remote).")
    model, meta = load_model(model_dir)
    meta["tau"] = M.check_tau(meta["tau"])
    return model, meta


def split_test_rows(split_path: Path | str) -> pd.DataFrame:
    """row_id, pool and set name of every test row in a split file (role "test:<set>")."""
    sp = pq.read_table(split_path, columns=["row_id", "pool", "role"]).to_pandas()
    test = sp[sp["role"].str.startswith(TEST_PREFIX)].copy()
    test["set"] = test["role"].str[len(TEST_PREFIX):]
    return test[["row_id", "pool", "set"]]


def load_test_rows(test: pd.DataFrame, root) -> pd.DataFrame:
    """Header rows for the given test rows, read from each pool's index (only those row ids)."""
    parts = []
    for pool, g in test.groupby("pool"):
        if not paths.index_dir(pool, root).is_dir():
            continue
        parts.append(load_index(pool, INDEX_COLUMNS, root=root, filter=ds.field("row_id").isin(g["row_id"].tolist())))
    if not parts:
        return pd.DataFrame(columns=INDEX_COLUMNS)
    return pd.concat(parts, ignore_index=True).drop_duplicates("row_id")


def score_test_set(name: str, df: pd.DataFrame, model, tau: float, n_boot: int, seed: int):
    """Set-level row (class-balanced like training mode) and the scored rows; adds the detection rate at tau."""
    X, y = build_features(df).to_numpy(), (df["label"] == "fake").astype(np.int8).to_numpy()
    p = p_fake(model, X)
    rule_set = None
    if M.has_both_classes(y):
        pos = balanced_rows(y, df["row_id"].to_numpy(), seed)
        row = evaluate_set(name, y[pos], p[pos], tau, n_boot, seed)
        rule_set = (X[pos], y[pos])
        fakes = p[pos][y[pos] == 1]
    else:
        row = evaluate_set(name, y, p, tau, n_boot, seed)
        fakes = p[y == 1]
        if len(fakes):
            row["status"] = "fake-only: detection rate at tau only"
    row["tpr_at_tau"], row["tpr_at_tau_lo"], row["tpr_at_tau_hi"] = M.detection_rate(fakes, tau, n_boot, seed)
    scored = pd.DataFrame({"row_id": df["row_id"].to_numpy(), "set": name, "label": y, "p_fake": p,
                           "model": df["model"].to_numpy(), "lineage": df["lineage"].to_numpy()})
    return row, scored, rule_set


def evaluate_only(args) -> int:
    model_dir = Path(args.model_dir)
    model, meta = load_model_checked(model_dir)
    before = {f: M.sha256(model_dir / f) for f in ("model.joblib", "meta.json")}
    tau = meta["tau"]
    root = Path(args.data_root or paths.OF_DATA)
    split = Path(args.split) if args.split else root / "splits" / f"{DEFAULT_SPLIT}.parquet"
    test = split_test_rows(split)
    print(f"classifier {model_dir} (scikit-learn {meta['sklearn']}, tau {tau:.4f}); test rows from {split}")
    out = Path(args.results_dir) if args.results_dir else root / "analysis" / "metadata"
    if out.resolve() == model_dir.resolve():
        raise ValueError("--results-dir must not be the model folder")
    out.mkdir(parents=True, exist_ok=True)
    # the source file marks a finished evaluation: remove the old one first, so an evaluation that fails part-way
    # never leaves earlier outputs looking current (it is written last, with the hash of every output)
    (out / "metadata_eval_source.json").unlink(missing_ok=True)

    rows, scored, rule_sets, coverage = [], [], {}, []
    found = load_test_rows(test, args.data_root)
    for name in args.eval_pools:
        want = test[test["set"] == name]
        if want.empty:
            rows.append(incomplete_row(name, "incomplete: set not in the split"))
            coverage.append({"set": name, "split_rows": 0, "found": 0, "unreadable": 0})
            continue
        df = found[found["row_id"].isin(want["row_id"])]
        ok = df["header_ok"].fillna(False).astype(bool)
        coverage.append({"set": name, "split_rows": len(want), "found": len(df), "unreadable": int((~ok).sum())})
        df = df[ok]
        if df.empty:
            rows.append(incomplete_row(name, "incomplete: no readable test rows in the index"))
            continue
        row, part, rule_set = score_test_set(name, df, model, tau, args.n_boot, args.seed)
        if len(df) < len(want):
            row["status"] += f" ({len(want) - len(df)} split rows missing or unreadable)"
        rows.append(row)
        scored.append(part)
        if rule_set is not None:
            rule_sets[name] = rule_set
        print(f"{name}: {row['status']} (fake {row['n_fake']:,}, real {row['n_real']:,}) F1 {row['f1']:.4f} "
              f"AUROC {row['auroc']:.4f} detection rate {row['tpr_at_tau']:.4f}")

    per, preds = {}, None
    if scored:
        preds = pd.concat(scored, ignore_index=True)
        names = M.canonical_names()
        preds["generator"] = preds["model"].map(names).fillna(preds["model"])
        per = {by: M.evaluate_groups(preds, tau, by=by, n_boot=args.n_boot, seed=args.seed)
               for by in ("lineage", "generator")}

    # importance and rules: same code as training, on the rebuilt train/dev split; the classifier is not refit
    df, counts = load_pool(args.train_pool, args.data_root)
    if df is None:
        raise FileNotFoundError(f"training pool {args.train_pool!r} not found under {root}")
    X, y, row_id, dev = build_features(df).to_numpy(), df["y"].to_numpy(), df["row_id"].to_numpy(), dev_mask(df)
    del df
    X_tr, y_tr, X_dev, y_dev, id_dev = X[~dev], y[~dev], X[dev], y[dev], row_id[dev]
    del X, row_id
    rebuilt = {"n_train": int(len(y_tr)), "n_dev": int(len(y_dev))}
    differs = {k: (meta.get(k), v) for k, v in rebuilt.items() if meta.get(k) != v}
    if differs:
        print(f"WARNING: rebuilt train/dev sizes differ from training (saved, now): {differs}")
    p_dev = p_fake(model, X_dev)
    pos = balanced_rows(y_dev, id_dev, args.seed)
    dev_row = evaluate_set("dev", y_dev[pos], p_dev[pos], tau, args.n_boot, args.seed)
    dev_row["tpr_at_tau"], dev_row["tpr_at_tau_lo"], dev_row["tpr_at_tau_hi"] = \
        M.detection_rate(p_dev[pos][y_dev[pos] == 1], tau, args.n_boot, args.seed)
    importance = permutation_table(model, X_dev, y_dev, id_dev, args.seed)
    rules = single_feature_table(X_tr, y_tr, X_dev, y_dev, {"dev": (X_dev[pos], y_dev[pos]), **rule_sets})

    pd.DataFrame([dev_row, *rows]).to_csv(out / "metadata_metrics.csv", index=False)
    for by in ("lineage", "generator"):
        if by in per:
            per[by].to_csv(out / f"metadata_per_{by}.csv", index=False)
        else:                                       # nothing scored: never leave an earlier evaluation's table
            (out / f"metadata_per_{by}.csv").unlink(missing_ok=True)
    if preds is not None:  # the scored rows, so the row ids can be checked against a CNN run's preds.parquet
        preds.to_parquet(out / "metadata_preds.parquet", index=False)
    else:
        (out / "metadata_preds.parquet").unlink(missing_ok=True)
    importance.to_csv(out / "metadata_importance.csv", index=False)
    rules.to_csv(out / "metadata_single_feature.csv", index=False)
    after = {f: M.sha256(model_dir / f) for f in ("model.joblib", "meta.json")}
    if after != before:
        raise RuntimeError("the classifier files changed during evaluation")
    written = ["metadata_metrics.csv", *[f"metadata_per_{by}.csv" for by in per], "metadata_importance.csv",
               "metadata_single_feature.csv"] + (["metadata_preds.parquet"] if preds is not None else [])
    source = {"mode": "evaluate-only", "model_dir": str(model_dir), "model_files_sha256": before,
              "trained_with": {k: meta.get(k) for k in ("sklearn", "n_train", "n_dev", "n_iter", "git_commit",
                                                       "finished_utc")},
              "tau": tau, "split": str(split), "split_sha256": M.sha256(split), "taxonomy_sha256": M.sha256(paths.TAXONOMY_CSV),
              "test_rows": coverage, "rebuilt_train_dev": rebuilt, "rebuilt_differs": bool(differs),
              "n_boot": args.n_boot, "seed": args.seed, "sklearn": sklearn.__version__, "git_commit": git_commit(),
              "n_scored_rows": 0 if preds is None else int(len(preds)),
              "outputs_sha256": {f: M.sha256(out / f) for f in written},
              "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (out / "metadata_eval_source.json").write_text(json.dumps(source, indent=2, default=str))
    best = rules.loc[rules["best"]].iloc[0]
    print(f"best single-feature rule: {best['rule']} (dev balanced accuracy {best['dev_balanced_acc']:.4f})")
    print(f"wrote {out}/metadata_*.csv; classifier unchanged")
    return 0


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
    ap.add_argument("--results-dir", default=None,
                    help="default: results/ when training, <OF_DATA>/analysis/metadata with --evaluate-only")
    ap.add_argument("--model-dir", default=str(MODEL_DIR))
    ap.add_argument("--n-boot", type=int, default=M.N_BOOT)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--evaluate-only", action="store_true",
                    help="score the saved classifier on the test rows of --split; never trains or saves a model")
    ap.add_argument("--split", default=None, help=f"with --evaluate-only (default <OF_DATA>/splits/{DEFAULT_SPLIT}.parquet)")
    args = ap.parse_args(argv)
    if args.evaluate_only:
        return evaluate_only(args)
    if args.results_dir is None:
        args.results_dir = str(paths.RESULTS_DIR)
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
