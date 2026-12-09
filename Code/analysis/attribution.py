"""E5 attribution and open-set metrics from saved predictions: no GPU, no checkpoints, no retraining.

    cd Code && python -m analysis.attribution                # every queue-confirmed run (analysis.run_catalog)
    cd Code && python -m analysis.attribution --keep-going   # report failed checks and leave those (run, set) out

Reads, never writes: <data root>/runs/<run>/{preds.parquet, model_card.json, config.yaml, metrics.json}, the split
file named in each run's config.yaml, the index (lineages from the current taxonomy, via etl.census.load_index),
taxonomy/generator_taxonomy.csv and configs/splits.yaml. Writes only <data root>/analysis/attribution/ (or --out):
the tables in OUTPUTS, then attribution_source.json. Definitions and outputs: Code/VALIDATION.md §4a.

Checks first (attribution_checks.csv, one row per run and evaluation set; "failed" rows are left out of every other
table, and without --keep-going nothing else is written):
  coverage   the run's predictions for a set hold exactly the split's test:<set> rows (none missing, extra, duplicated)
  labels     the predicted label equals the index label of every row
  classes    model_card.json "classes" equals the split's class list (training roles' attr_class, sorted: the rule
             of data.memmap_dataset.class_list); every attr_probs vector has that length and sums to 1;
             p_unknown_gen / p_unknown_real equal their attr_probs columns; binary runs have no classes
  taxonomy   every class and test generator maps to one taxonomy lineage; the split's attr_class agrees with the
             groups below (known class = its canonical name, otherwise unknown-generator / unknown-real)
  quick check  the pooled AUROC recomputed from preds.parquet equals evaluate.py's metrics.json "eval" value
             (a mismatch is a warning, not a failure)

Fake groups (from each run's own split file; etl.make_splits rules, reconstructed and checked):
  known_generator                 a known attribution class of the run
  outlier_exposure                held back as unknown-generator during training (etl.make_splits.holdback)
  small_class                     trained as unknown-generator because it had < min_class_images train images
  held_out_family                 a training family this run did not train on (the left-out family in E2)
  excluded_style                  a test-only style (SDXL anime / illustration) of a family the run trained on
  unseen_generator_trained_family a generator of a trained family that is not in the run's training rows
  test_only_lineage               other_dit, unknown_arch: never used in training or exposure
  wild                            Reddit fakes, generator unknown
The last five are "genuinely unseen"; outlier_exposure and small_class were trained with the unknown-generator
target. Real groups: known_real_source (a real class), real_source_exposed_as_unknown_real (the aux exposure
sources), unseen_real_source.

AUROC kinds, never mixed: "pooled" = every row of a set, unbalanced (the quick-check definition); these are not the
balanced per-lineage metrics of analysis.metrics / analysis.transfer_matrix. Open-set AUROCs are "within_set"
(positives and negatives from one evaluation set) or "cross_set" (pooled over core_validation + core_test, the
definition of the E5 quick-check script). An undefined metric is NaN with a status saying why.

Not computable from saved predictions: the energy-score baseline (needs logits; only softmax probabilities were saved).

Owner: Analysis & App.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as pads
import pyarrow.parquet as pq
import yaml
from sklearn.metrics import f1_score, roc_auc_score

from analysis import metrics as M
from analysis import run_catalog as RC
from common import paths, schemas
from etl.census import load_index
from etl.make_splits import SPLITS_CFG, UNKNOWN_GEN, UNKNOWN_REAL, holdback, read_taxonomy

CROSS_SETS = ("core_validation", "core_test")    # the quick-check script's pooled open-set population
LOO_SET = "core_validation"                       # set of the quick-check script's E2 table and the e5_open_set figure
INDEX_COLUMNS = ["row_id", "pool", "label", "model", "lineage"]
PROB_TOL = 1e-3
QUICK_TOL = 1e-6
NO_UNKNOWN_GEN = "run has no unknown-generator class"
NO_UNKNOWN_REAL = "run has no unknown-real class"

KNOWN = "known_generator"
OE, SMALL = "outlier_exposure", "small_class"
UNSEEN_GROUPS = ("held_out_family", "excluded_style", "unseen_generator_trained_family", "test_only_lineage", "wild")
FAKE_GROUPS = (KNOWN, OE, SMALL) + UNSEEN_GROUPS
REAL_GROUPS = ("known_real_source", "real_source_exposed_as_unknown_real", "unseen_real_source")
UNIONS = {  # positive populations made of several groups
    "genuinely_unseen": UNSEEN_GROUPS,
    "trained_as_unknown": (OE, SMALL),
    "all_unknown_generator_class": (OE, SMALL) + UNSEEN_GROUPS,   # the quick-check script's "unseen"
}
RUN_KEYS = ["run_id", "variant", "experiment", "family", "backbone", "protocol", "head", "seed"]
VARIANT_KEYS = ["variant", "experiment", "family", "backbone", "protocol", "head"]

OUTPUTS = ("attribution_checks.csv", "split_generator_groups.csv", "pooled_auroc.csv", "head_ablation_pooled.csv",
           "attribution_closed_set.csv", "attribution_groups.csv", "open_set_auroc.csv", "head_consistency.csv",
           "open_set_loo.csv", "attribution_summary.csv", "e5_check_reconciliation.csv")
SOURCE = "attribution_source.json"


# ---- small helpers ---------------------------------------------------------------------------------------------

def sha256(path: Path | str) -> str:
    return M.sha256(path)


def auroc(pos, score) -> tuple[float, str]:
    """AUROC (ties as half) with the reason when it is undefined."""
    pos = np.asarray(pos, dtype=bool)
    score = np.asarray(score, dtype=np.float64)
    if pos.size == 0:
        return np.nan, "unavailable: no rows"
    if not pos.any():
        return np.nan, "unavailable: no positives"
    if pos.all():
        return np.nan, "unavailable: no negatives"
    if not np.isfinite(score).all():
        return np.nan, "unavailable: missing scores"
    return float(roc_auc_score(pos, score)), "ok"


def share(mask) -> float:
    mask = np.asarray(mask, dtype=bool)
    return float(mask.mean()) if mask.size else np.nan


def finite_mean(values) -> float:
    """Mean of the finite values; NaN, without a warning, when there are none."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    return float(v.mean()) if v.size else np.nan


def population_hash(row_ids, labels) -> str:
    h = hashlib.sha256()
    for r, y in sorted(zip(map(str, row_ids), map(int, labels))):
        h.update(f"{r}\t{y}\n".encode())
    return h.hexdigest()


def seed_note(seeds: list[int]) -> str:
    if not seeds:
        return "no seeds"
    if len(seeds) == 1:
        return f"seed {seeds[0]} only, sd unavailable"
    return f"mean and sd over seeds {' '.join(map(str, seeds))}"


def class_list(split: pd.DataFrame) -> list[str]:
    """data.memmap_dataset.class_list (not imported: that module needs torch)."""
    fit = split[split["role"].isin(["train", "dev"])]
    return sorted(fit["attr_class"].dropna().unique().tolist())


# ---- taxonomy, splits and index ----------------------------------------------------------------------------------

@dataclass
class Taxonomy:
    canonical: dict      # raw model string -> canonical name ("" in the CSV -> the raw string)
    style: dict
    lineage_of_class: dict  # canonical name -> lineage
    problems: list = field(default_factory=list)

    @classmethod
    def read(cls, path: Path | str = paths.TAXONOMY_CSV) -> "Taxonomy":
        tax = read_taxonomy(path)
        canonical = {m: (c or m) for m, c in tax["canonical"].items()}
        style = dict(tax["style"].items())
        named = tax[tax["canonical"] != ""]
        n_lin = named.groupby("canonical")["lineage"].nunique()
        problems = [f"canonical name {c!r} maps to {n} lineages" for c, n in n_lin.items() if n > 1]
        lineage = dict(zip(named["canonical"], named["lineage"]))
        bare = tax[tax["canonical"] == ""]["lineage"]          # strings without a canonical name are their own class
        lineage.update({m: lin for m, lin in bare.items() if m not in lineage})
        return cls(canonical, style, lineage, problems)


def split_file(run: pd.Series, root: Path) -> Path:
    """The split file named in config.yaml; if that path is gone, <root>/splits/<split>.parquet."""
    config = yaml.safe_load((Path(run["path"]) / "config.yaml").read_text()) or {}
    p = Path(str(config.get("split", ""))).expanduser()
    return p if p.is_file() else root / "splits" / f"{run['split']}.parquet"


def read_index_rows(root: Path, wanted: pd.DataFrame) -> pd.DataFrame:
    """Index rows for these (pool, row_id) pairs, one pool at a time (lineage from the current taxonomy)."""
    parts = []
    for pool, ids in wanted.groupby("pool")["row_id"]:
        if not paths.index_dir(pool, root).is_dir():
            continue
        flt = pads.field("row_id").isin(sorted(set(ids)))
        parts.append(load_index(pool, INDEX_COLUMNS, root=root, filter=flt))
    if not parts:
        return pd.DataFrame(columns=INDEX_COLUMNS)
    idx = pd.concat(parts, ignore_index=True)
    dup = idx.duplicated(["pool", "row_id"])
    if dup.any():
        raise ValueError(f"index has {int(dup.sum())} duplicate (pool, row_id) rows")
    return idx


@dataclass
class SplitInfo:
    """One split file joined to the index, with each test row's group and the facts the groups come from."""
    name: str
    path: Path
    rows: pd.DataFrame
    classes: list
    known_gen: set
    known_real: set
    oe: set
    small: set
    trained_lineages: set
    aux_sources: set
    problems: list
    generators: pd.DataFrame     # split_generator_groups.csv rows


def build_split_info(name: str, path: Path, split: pd.DataFrame, index: pd.DataFrame, tax: Taxonomy,
                     cfg: dict) -> SplitInfo:
    rows = split.merge(index, on=["pool", "row_id"], how="left", validate="one_to_one")
    rows["canonical"] = rows["model"].map(lambda m: tax.canonical.get(m, m) if isinstance(m, str) else np.nan)
    rows["style"] = rows["model"].map(lambda m: tax.style.get(m, "") if isinstance(m, str) else "")
    problems = list(tax.problems)
    no_index = int(rows["model"].isna().sum())
    if no_index:
        problems.append(f"{no_index} split rows not found in the index")

    fit = rows[rows["role"].isin(["train", "dev"])]
    bce = fit[fit["bce_mask"]]
    fit_fakes = bce[bce["label"] == "fake"]
    fit_reals = bce[bce["label"] == "real"]
    aux = fit[~fit["bce_mask"]]
    known_gen = set(fit_fakes["attr_class"]) - {UNKNOWN_GEN}
    known_real = set(fit_reals["attr_class"])
    trained_as_unknown = set(fit_fakes.loc[fit_fakes["attr_class"] == UNKNOWN_GEN, "canonical"])
    trained_lineages = set(fit_fakes["lineage"].dropna())
    aux_sources = set(aux["model"].dropna())

    bad = fit_fakes[~fit_fakes["attr_class"].isin([UNKNOWN_GEN]) & (fit_fakes["attr_class"] != fit_fakes["canonical"])]
    if len(bad):
        problems.append(f"{len(bad)} training fakes whose attr_class is neither their canonical name nor "
                        "unknown-generator")
    if (fit_reals["attr_class"] != fit_reals["model"]).any():
        problems.append("training reals whose attr_class is not their source")
    if len(aux) and (aux["attr_class"] != UNKNOWN_REAL).any():
        problems.append("exposure reals (bce_mask False) whose attr_class is not unknown-real")
    both = known_gen & trained_as_unknown
    if both:
        problems.append(f"generators both known and unknown-generator in training: {sorted(both)[:5]}")

    # outlier exposure: etl.make_splits.holdback on each family's training fakes (train + dev, before small classes)
    oe: set = set()
    for lin, f in fit_fakes.groupby("lineage"):
        oe |= set(holdback(f.groupby("canonical").size(), float(cfg["holdback_frac"])))
    if not oe <= trained_as_unknown:
        problems.append(f"holdback reconstruction disagrees with the split: {sorted(oe - trained_as_unknown)[:5]}")
    small = trained_as_unknown - oe
    n_train = fit_fakes[fit_fakes["role"] == "train"].groupby("canonical").size()
    too_big = [g for g in small if n_train.get(g, 0) >= int(cfg["min_class_images"])]
    if too_big:
        problems.append(f"unknown-generator classes not explained by holdback or min_class_images: {too_big[:5]}")

    test = rows["role"].str.startswith("test:")
    t = rows[test]
    fake = t["label"] == "fake"
    lin, canon = t["lineage"], t["canonical"]
    experiment_families = set(cfg["train_lineages"])
    variant = name.split("/", 1)[-1]
    extra = (cfg.get("extra_runs") or {}).get(variant)
    excluded_styles = set(extra.get("test_only_styles", cfg["test_only_styles"]) if extra else cfg["test_only_styles"])
    fake_group = np.select(
        [canon.isin(known_gen), canon.isin(oe), canon.isin(small), lin.eq("wild"),
         lin.isin(set(cfg["test_only_lineages"])),
         lin.isin(experiment_families - trained_lineages), t["style"].isin(excluded_styles),
         lin.isin(trained_lineages)],
        [KNOWN, OE, SMALL, "wild", "test_only_lineage", "held_out_family", "excluded_style",
         "unseen_generator_trained_family"], default="other")
    real_group = np.select([canon.isin(known_real), t["model"].isin(aux_sources)],
                           ["known_real_source", "real_source_exposed_as_unknown_real"], default="unseen_real_source")
    rows["group"] = None
    rows.loc[test, "group"] = np.where(fake, fake_group, real_group)
    rows["set"] = rows["role"].str.removeprefix("test:").where(test)

    t = rows[test]
    expect = np.where(t["group"].isin([KNOWN, "known_real_source"]), t["canonical"],
                      np.where(t["label"] == "fake", UNKNOWN_GEN, UNKNOWN_REAL))
    n_attr = int((t["attr_class"].to_numpy() != expect).sum())
    if n_attr:
        problems.append(f"{n_attr} test rows whose attr_class disagrees with their group")
    n_other = int((t["group"] == "other").sum())
    if n_other:
        problems.append(f"{n_other} test fakes in no group (lineage not in configs/splits.yaml)")
    classes = class_list(split)
    for c in classes:
        if c not in (UNKNOWN_GEN, UNKNOWN_REAL) and c not in tax.lineage_of_class:
            problems.append(f"class {c!r} is not in the taxonomy")

    gen = (t.groupby(["set", "label", "lineage", "canonical", "group"], dropna=False).size().rename("n_test")
           .reset_index())
    n_fit = fit_fakes.groupby("canonical").size()
    gen["n_train_dev_fakes"] = gen["canonical"].map(n_fit).fillna(0).astype(int)
    gen["genuinely_unseen"] = gen["group"].isin(UNSEEN_GROUPS)
    gen.insert(0, "split", name)
    return SplitInfo(name, path, rows, classes, known_gen, known_real, oe, small, trained_lineages, aux_sources,
                     problems, gen.rename(columns={"canonical": "generator"}))


# ---- one run ---------------------------------------------------------------------------------------------------

def read_preds(run_dir: Path) -> tuple[pd.DataFrame, np.ndarray | None, np.ndarray]:
    """Clean evaluation sets only (no dev, no @jpeg / @fake* sets). Returns the rows, the attr_probs matrix (None
    when no row has one, or when lengths differ) and each row's attr_probs length."""
    t = pq.read_table(run_dir / "preds.parquet")
    schemas.validate(t, schemas.PREDS_SCHEMA)
    s = t.column("set")
    keep = pc.and_(pc.invert(pc.match_substring(s, "@")), pc.not_equal(s, "dev"))
    t = t.filter(keep)
    lens = pc.list_value_length(t.column("attr_probs")).to_numpy(zero_copy_only=False).astype(int)
    df = t.drop_columns(["attr_probs"]).to_pandas()
    df["_pi"] = np.arange(len(df))
    probs = None
    if len(lens) and lens.max() > 0 and (lens == lens[0]).all():
        flat = t.column("attr_probs").combine_chunks().flatten().to_numpy(zero_copy_only=False)
        probs = flat.astype(np.float64).reshape(len(df), lens[0])
    return df, probs, lens


@dataclass
class RunResult:
    checks: list = field(default_factory=list)
    pooled: list = field(default_factory=list)
    closed: list = field(default_factory=list)
    groups: list = field(default_factory=list)
    open_set: list = field(default_factory=list)
    consistency: list = field(default_factory=list)
    cross: list = field(default_factory=list)


def check_set(run: pd.Series, info: SplitInfo, preds: pd.DataFrame, probs, lens, card: dict, metrics: dict,
              set_name: str) -> tuple[dict, pd.DataFrame]:
    sp = info.rows[info.rows["role"] == f"test:{set_name}"]
    pr = preds[preds["set"] == set_name]
    sp_ids, pr_ids = set(sp["row_id"]), set(pr["row_id"])
    m = sp.merge(pr.drop(columns="set").drop_duplicates("row_id").rename(columns={"label": "y"}), on="row_id",
                 how="inner")
    two = run["head"] == "two_heads"
    classes = list(card.get("classes") or [])
    c = {"set": set_name, "n_split_rows": len(sp), "n_pred_rows": len(pr),
         "n_missing": len(sp_ids - pr_ids), "n_extra": len(pr_ids - sp_ids),
         "n_duplicate": int(pr["row_id"].duplicated().sum()),
         "n_label_mismatch": int((m["y"].astype(int) != (m["label"] == "fake").astype(int)).sum()),
         "n_not_in_index": int(m["model"].isna().sum()),
         "pool_matches_set": bool((sp["pool"] == set_name).all()),
         "n_classes": len(classes), "class_order_ok": None, "probs_ok": None, "unknown_columns_ok": None,
         "taxonomy_ok": not info.problems, "split_problems": " | ".join(info.problems),
         "quickcheck_auroc": np.nan, "recomputed_pooled_auroc": np.nan, "quickcheck_matches": None}
    li = lens[pr["_pi"].to_numpy()] if len(pr) else np.zeros(0, int)
    if two:
        c["class_order_ok"] = classes == info.classes
        if probs is None or not len(pr) or (li != len(classes)).any():
            c["probs_ok"] = False
        else:
            P = probs[pr["_pi"].to_numpy()]
            c["probs_ok"] = bool(np.isfinite(P).all() and (np.abs(P.sum(1) - 1) <= PROB_TOL).all())
            ok = True
            for name, col in ((UNKNOWN_GEN, "p_unknown_gen"), (UNKNOWN_REAL, "p_unknown_real")):
                if name in classes:
                    ok &= bool(np.allclose(pr[col].to_numpy(np.float64), P[:, classes.index(name)], atol=1e-6))
            c["unknown_columns_ok"] = ok
    else:
        c["class_order_ok"] = classes == []
        c["probs_ok"] = bool((li == 0).all())
    q = (metrics.get("eval") or {}).get(set_name)
    if len(m) and m["y"].nunique() == 2:
        c["recomputed_pooled_auroc"] = auroc(m["y"] == 1, m["p_fake"])[0]
    if isinstance(q, dict) and "auroc" in q:
        qa = q.get("auroc")
        c["quickcheck_auroc"] = np.nan if qa is None else float(qa)
        same_n = int(q.get("n", -1)) == len(pr) and int(q.get("n_fake", -1)) == int((pr["label"] == 1).sum())
        both_nan = np.isnan(c["quickcheck_auroc"]) and np.isnan(c["recomputed_pooled_auroc"])
        c["quickcheck_matches"] = bool(same_n and (both_nan or abs(c["quickcheck_auroc"] - c["recomputed_pooled_auroc"])
                                                   <= QUICK_TOL))
    failed = []
    for k in ("n_missing", "n_extra", "n_duplicate", "n_label_mismatch", "n_not_in_index"):
        if c[k]:
            failed.append(f"{k}={c[k]}")
    for k in ("pool_matches_set", "class_order_ok", "probs_ok", "taxonomy_ok"):
        if c[k] is False:
            failed.append(k.replace("_ok", "") + " check failed")
    if c["unknown_columns_ok"] is False:
        failed.append("p_unknown columns differ from attr_probs")
    if failed:
        c["status"], c["detail"] = "failed", "; ".join(failed)
    elif c["quickcheck_matches"] is False:
        c["status"], c["detail"] = "warning", "metrics.json quick-check AUROC or counts differ from preds.parquet"
    elif c["quickcheck_matches"] is None:
        c["status"], c["detail"] = "warning", "no metrics.json quick-check entry for this set"
    else:
        c["status"], c["detail"] = "ok", ""
    c["population_sha256"] = population_hash(m["row_id"], m["y"])
    return c, m


class Heads:
    """Derived predictions of the attribution head for the rows of one set."""

    def __init__(self, P: np.ndarray, classes: list[str], info: SplitInfo, tax: Taxonomy):
        cls = np.array(classes, dtype=object)
        self.gen_idx = [i for i, c in enumerate(classes) if c in info.known_gen]
        real_idx = [i for i, c in enumerate(classes) if c in info.known_real]
        known_idx = self.gen_idx + real_idx
        self.pred = cls[P.argmax(1)]
        self.pred_gen = cls[self.gen_idx][P[:, self.gen_idx].argmax(1)] if self.gen_idx else np.full(len(P), None)
        self.msp_score = 1.0 - P[:, known_idx].max(1) if known_idx else np.full(len(P), np.nan)
        ug = P[:, classes.index(UNKNOWN_GEN)] if UNKNOWN_GEN in classes else np.zeros(len(P))
        self.fake_mass = P[:, self.gen_idx].sum(1) + ug
        lin = tax.lineage_of_class
        self.pred_lineage = np.array([lin.get(c) for c in self.pred], dtype=object)
        self.pred_gen_lineage = np.array([lin.get(c) for c in self.pred_gen], dtype=object)
        self.known_gen, self.known_real = info.known_gen, info.known_real
        # A run without these classes cannot route anything to them: their routing is undefined, not zero.
        self.has_unknown_gen, self.has_unknown_real = UNKNOWN_GEN in classes, UNKNOWN_REAL in classes


def same(a, b) -> np.ndarray:
    """Element-wise equality where a missing value never matches."""
    a, b = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
    return np.array([x is not None and y is not None and x == x and y == y and x == y for x, y in zip(a, b)], bool)


def closed_set_row(m: pd.DataFrame, h: Heads, tax: Taxonomy) -> dict:
    known = (m["y"] == 1).to_numpy() & (m["group"] == KNOWN).to_numpy()
    attr = m["attr_class"].to_numpy(object)
    true_lin = np.array([tax.lineage_of_class.get(a) for a in attr], dtype=object)
    r = {"n_known_generator_fakes": int(known.sum())}
    if not known.any():
        return r | {"status": "unavailable: no known-generator fakes in this set"}
    labels = sorted(set(attr[known]))
    r |= {"exact_acc_all_classes": share(h.pred[known] == attr[known]),
          "exact_acc_known_generators_only": share(h.pred_gen[known] == attr[known]),
          "family_acc_all_classes": share(same(h.pred_lineage[known], true_lin[known])),
          "family_acc_known_generators_only": share(same(h.pred_gen_lineage[known], true_lin[known])),
          "macro_f1_known_generators": float(f1_score(attr[known], h.pred[known], labels=labels, average="macro",
                                                      zero_division=0)),
          "n_generator_classes_present": len(labels)}
    kc = np.isin(attr, list(h.known_gen | h.known_real))
    labels_all = sorted(set(attr[kc]))
    r["macro_f1_known_classes"] = float(f1_score(attr[kc], h.pred[kc], labels=labels_all, average="macro",
                                                 zero_division=0))
    r["n_known_classes_present"] = len(labels_all)
    return r | {"status": "ok"}


def group_rows(m: pd.DataFrame, h: Heads, info: SplitInfo) -> list[dict]:
    out = []
    groups = m["group"].to_numpy(object)
    pops = [(g, groups == g) for g in FAKE_GROUPS + REAL_GROUPS if (groups == g).any()]
    pops += [(u, np.isin(groups, gs)) for u, gs in UNIONS.items() if np.isin(groups, gs).any()]
    attr = m["attr_class"].to_numpy(object)
    lin = m["lineage"].to_numpy(object)
    ug, ur = h.has_unknown_gen, h.has_unknown_real
    missing = [msg for msg, present in ((NO_UNKNOWN_GEN, ug), (NO_UNKNOWN_REAL, ur)) if not present]
    for name, mask in pops:
        is_real = name in REAL_GROUPS
        r = {"group": name, "label": "real" if is_real else "fake", "genuinely_unseen": name in UNSEEN_GROUPS
             or name == "genuinely_unseen", "n": int(mask.sum()),
             "share_pred_correct_class": np.nan,
             "share_pred_unknown_generator": share(h.pred[mask] == UNKNOWN_GEN) if ug else np.nan,
             "share_pred_unknown_real": share(h.pred[mask] == UNKNOWN_REAL) if ur else np.nan,
             "share_pred_known_generator": share(np.isin(h.pred[mask], list(h.known_gen))),
             "share_pred_known_real_source": share(np.isin(h.pred[mask], list(h.known_real))),
             "share_family_of_best_known_generator": np.nan,
             "mean_p_unknown_gen": finite_mean(m["p_unknown_gen"].to_numpy(np.float64)[mask]) if ug else np.nan,
             "mean_p_unknown_real": finite_mean(m["p_unknown_real"].to_numpy(np.float64)[mask]) if ur else np.nan}
        if name in (KNOWN, "known_real_source"):
            r["share_pred_correct_class"] = share(h.pred[mask] == attr[mask])
        trained = mask & np.isin(lin, list(info.trained_lineages))
        if not is_real and trained.any():
            r["share_family_of_best_known_generator"] = share(same(h.pred_gen_lineage[trained], lin[trained]))
            r["n_in_trained_families"] = int(trained.sum())
        r["status"] = "partly unavailable: " + "; ".join(missing) if missing else "ok"
        out.append(r)
    return out


def open_set_rows(m: pd.DataFrame, h: Heads, scope: str) -> list[dict]:
    """AUROC of p_unknown_gen and of 1 - max known-class probability: each unknown-generator population against the
    known-generator fakes of the same rows."""
    fake = (m["y"] == 1).to_numpy()
    groups = m["group"].to_numpy(object)
    neg = fake & (groups == KNOWN)
    out = []
    pops = [(g, (groups == g) & fake) for g in FAKE_GROUPS[1:]] + [(u, np.isin(groups, gs) & fake)
                                                                   for u, gs in UNIONS.items()]
    for name, pos in pops:
        if not pos.any():
            continue
        r = {"scope": scope, "positives": name, "negatives": KNOWN, "n_pos": int(pos.sum()), "n_neg": int(neg.sum())}
        both = pos | neg
        for score, values in (("p_unknown_gen", m["p_unknown_gen"].to_numpy(np.float64)), ("msp", h.msp_score)):
            if score == "p_unknown_gen" and not h.has_unknown_gen:
                r[f"auroc_{score}"], r[f"status_{score}"] = np.nan, f"unavailable: {NO_UNKNOWN_GEN}"
                continue
            a, st = auroc(pos[both], values[both])
            if not neg.any():
                where = "this set" if scope == "within_set" else "these sets"
                st = f"unavailable: no known-generator fakes in {where}"
            r[f"auroc_{score}"], r[f"status_{score}"] = a, st
        out.append(r)
    return out


def consistency_row(m: pd.DataFrame, h: Heads, tau: float) -> dict:
    y = (m["y"] == 1).to_numpy()
    p = m["p_fake"].to_numpy(np.float64)
    b, a = p >= tau, h.fake_mass >= 0.5
    rp, rm = pd.Series(p).rank().to_numpy(), pd.Series(h.fake_mass).rank().to_numpy()
    rho = float(np.corrcoef(rp, rm)[0, 1]) if len(p) > 1 and rp.std() > 0 and rm.std() > 0 else np.nan
    return {"n": len(m), "tau": tau, "agreement": share(b == a), "agreement_fakes": share((b == a)[y]),
            "agreement_reals": share((b == a)[~y]), "binary_fake_head_real": share(b & ~a),
            "binary_real_head_fake": share(~b & a), "spearman_p_fake_vs_head_fake_mass": float(rho),
            "status": "ok"}


def e5_check_cross(frames: dict, heads: dict, set_ok: dict, tax: Taxonomy) -> dict:
    """The quick-check script's table 3 definitions on core_validation + core_test fakes, plus the decomposition."""
    r = {"sets": "+".join(CROSS_SETS)}
    if not all(set_ok.get(s) for s in CROSS_SETS):
        missing = ", ".join(s for s in CROSS_SETS if not set_ok.get(s))
        return r | {"status": f"unavailable: {missing} not available"}
    m = pd.concat([frames[s] for s in CROSS_SETS], ignore_index=True)
    cat = lambda f: np.concatenate([getattr(heads[s], f) for s in CROSS_SETS])  # noqa: E731
    pred, pred_lineage = cat("pred"), cat("pred_lineage")
    fake = (m["y"] == 1).to_numpy()
    attr = m["attr_class"].to_numpy(object)[fake]
    groups = m["group"].to_numpy(object)[fake]
    pred, pred_lineage = pred[fake], pred_lineage[fake]
    p_unk = m["p_unknown_gen"].to_numpy(np.float64)[fake]
    known = attr != UNKNOWN_GEN
    true_lin = np.array([tax.lineage_of_class.get(a) for a in attr], dtype=object)
    unseen = np.isin(groups, UNIONS["genuinely_unseen"])
    trained_unk = np.isin(groups, UNIONS["trained_as_unknown"])
    ids = m["row_id"].to_numpy(object)[fake]
    r |= {"fake_population_sha256": population_hash([f"{a}|{i}" for a, i in zip(attr, ids)], np.ones(len(ids))),
          "n_known": int(known.sum()), "n_unknown_class": int((~known).sum()),
          "n_genuinely_unseen": int(unseen.sum()), "n_trained_as_unknown": int(trained_unk.sum()),
          "exact_acc": share(pred[known] == attr[known]),
          "family_acc": share(same(pred_lineage[known], true_lin[known]))}
    if not all(heads[s].has_unknown_gen for s in CROSS_SETS):
        return r | {k: np.nan for k in ("routing_all_unknown_class", "routing_genuinely_unseen",
                                        "routing_trained_as_unknown", "auroc_all_unknown_class_cross_set",
                                        "auroc_genuinely_unseen_cross_set")} | {
            "status": f"partly unavailable: {NO_UNKNOWN_GEN}"}
    r |= {"routing_all_unknown_class": share(pred[~known] == UNKNOWN_GEN),
          "routing_genuinely_unseen": share(pred[unseen] == UNKNOWN_GEN),
          "routing_trained_as_unknown": share(pred[trained_unk] == UNKNOWN_GEN)}
    r["auroc_all_unknown_class_cross_set"], st1 = auroc(~known, p_unk)
    keep = known | unseen
    r["auroc_genuinely_unseen_cross_set"], st2 = auroc(unseen[keep], p_unk[keep])
    r["status"] = "ok" if st1 == st2 == "ok" else f"partly unavailable ({st1}; {st2})"
    return r


def analyse_run(run: pd.Series, info: SplitInfo, tax: Taxonomy) -> RunResult:
    run_dir = Path(run["path"])
    preds, probs, lens = read_preds(run_dir)
    card = json.loads((run_dir / "model_card.json").read_text())
    metrics = json.loads((run_dir / "metrics.json").read_text())
    key = {k: run[k] for k in RUN_KEYS}
    res = RunResult()
    split_sets = sorted(info.rows["set"].dropna().unique())
    extra_sets = sorted(set(preds["set"]) - set(split_sets))
    frames, heads, set_ok = {}, {}, {}
    two = run["head"] == "two_heads"
    tau = M.check_tau(card["tau"])
    for s in split_sets:
        c, m = check_set(run, info, preds, probs, lens, card, metrics, s)
        if extra_sets:
            c["detail"] = (c["detail"] + "; " if c["detail"] else "") + f"sets not in the split: {extra_sets}"
            c["status"] = "failed"
        res.checks.append(key | c)
        ok = c["status"] != "failed"
        set_ok[s] = ok
        y = (m["y"] == 1).to_numpy()
        pr = {"set": s, "n": len(m), "n_fake": int(y.sum()), "n_real": int((~y).sum()),
              "population_sha256": c["population_sha256"], "check_status": c["status"],
              "metric_scope": "pooled: every row of the set, unbalanced",
              "quickcheck_auroc": c["quickcheck_auroc"]}
        if ok:
            pr["pooled_auroc"], pr["status"] = auroc(y, m["p_fake"])
            if pr["status"] == "unavailable: no negatives":
                pr["status"] = "unavailable: no reals in this set"
            if run["experiment"] == "leave_one_out":
                held = (m["lineage"] == run["family"]).to_numpy() & y
                sub = held | ~y
                pr["held_out_family_vs_all_reals_auroc"], pr["held_out_family_status"] = auroc(
                    y[sub], m["p_fake"].to_numpy()[sub])
                pr["n_held_out_family_fakes"] = int(held.sum())
                pr["held_out_population_sha256"] = population_hash(m["row_id"][sub], m["y"][sub])
        else:
            pr["pooled_auroc"], pr["status"] = np.nan, "unavailable: checks failed"
        res.pooled.append(key | pr)
        if not (ok and two):
            continue
        h = Heads(probs[m["_pi"].to_numpy()], card["classes"], info, tax)
        frames[s], heads[s] = m, h
        res.closed.append(key | {"set": s} | closed_set_row(m, h, tax))
        res.groups += [key | {"set": s} | g for g in group_rows(m, h, info)]
        res.open_set += [key | {"set": s} | o for o in open_set_rows(m, h, "within_set")]
        res.consistency.append(key | {"set": s} | consistency_row(m, h, tau))
    if two:
        if all(set_ok.get(s) for s in CROSS_SETS):
            m = pd.concat([frames[s] for s in CROSS_SETS], ignore_index=True)
            h = SimpleNamespace(msp_score=np.concatenate([heads[s].msp_score for s in CROSS_SETS]),
                                has_unknown_gen=all(heads[s].has_unknown_gen for s in CROSS_SETS))
            res.open_set += [key | {"set": "+".join(CROSS_SETS)} | o for o in open_set_rows(m, h, "cross_set")]
        res.cross.append(key | e5_check_cross(frames, heads, set_ok, tax))
    return res


# ---- across runs ----------------------------------------------------------------------------------------------

def head_ablation(pooled: pd.DataFrame) -> pd.DataFrame:
    """Two heads vs binary-only on identical rows, at the seeds both heads have."""
    rows = []
    if pooled.empty:
        return pd.DataFrame(rows)
    comps = [("whole_set", "pooled_auroc", "status", "population_sha256")]
    if "held_out_family_vs_all_reals_auroc" in pooled:
        comps.append(("held_out_family_vs_all_reals", "held_out_family_vs_all_reals_auroc", "held_out_family_status",
                      "held_out_population_sha256"))
    for (experiment, family, backbone, protocol, s), g in pooled.groupby(
            ["experiment", "family", "backbone", "protocol", "set"]):
        if not {"two_heads", "binary"} <= set(g["head"]):
            continue
        for comp, col, st, pop in comps:
            if comp != "whole_set" and experiment != "leave_one_out":
                continue
            ok = g[(g[st] == "ok") & g[col].notna()]
            two, binary = (ok[ok["head"] == h].set_index("seed") for h in ("two_heads", "binary"))
            seeds = sorted(set(two.index) & set(binary.index))
            r = {"experiment": experiment, "family": family, "backbone": backbone,
                 "protocol": protocol, "set": s, "comparison": comp,
                 "metric_scope": "pooled AUROC (unbalanced); not the balanced per-lineage metric",
                 "seeds": " ".join(map(str, seeds)), "n_seeds": len(seeds), "seed_note": seed_note(seeds),
                 "two_heads_seeds_available": " ".join(map(str, sorted(two.index))),
                 "binary_seeds_available": " ".join(map(str, sorted(binary.index)))}
            if not seeds:
                rows.append(r | {"status": "unavailable: no seed with both heads"})
                continue
            identical = all(two.loc[x, pop] == binary.loc[x, pop] for x in seeds)
            same_rows_across_seeds = two.loc[seeds, pop].nunique() == 1 and binary.loc[seeds, pop].nunique() == 1
            r |= {"rows_identical_between_heads": identical, "rows_identical_across_seeds": same_rows_across_seeds,
                  "n_fake": int(two.loc[seeds[0], "n_fake"]), "n_real": int(two.loc[seeds[0], "n_real"])}
            if comp != "whole_set":
                r["n_fake"] = int(two.loc[seeds[0], "n_held_out_family_fakes"])
            if not identical:
                rows.append(r | {"status": "unavailable: the two heads were scored on different rows"})
                continue
            a, b = two.loc[seeds, col].to_numpy(float), binary.loc[seeds, col].to_numpy(float)
            sd = (lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else np.nan)  # noqa: E731
            r |= {"two_heads_mean": float(a.mean()), "two_heads_sd": sd(a), "binary_mean": float(b.mean()),
                  "binary_sd": sd(b), "diff_two_minus_binary_mean": float((a - b).mean()),
                  "diff_two_minus_binary_sd": sd(a - b), "status": "ok"}
            rows.append(r)
    return pd.DataFrame(rows)


def summarize(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Mean and sd over seeds of every numeric metric, per variant, set and population."""
    out = []
    skip = {"seed", "n", "n_fake", "n_real", "tau", "n_classes", "n_pos", "n_neg"}
    for name, t in tables.items():
        if t.empty:
            continue
        keys = [k for k in VARIANT_KEYS + ["set", "group", "label", "scope", "positives", "sets"] if k in t]
        metrics = [c for c in t.columns if c not in keys + RUN_KEYS and c not in skip
                   and pd.api.types.is_numeric_dtype(t[c]) and not pd.api.types.is_bool_dtype(t[c])]
        long = t.melt(id_vars=keys + ["seed"], value_vars=metrics, var_name="metric", value_name="value")
        for k, g in long.groupby(keys + ["metric"], dropna=False):
            v = g.dropna(subset=["value"])
            seeds = sorted(int(x) for x in v["seed"])
            row = dict(zip(keys + ["metric"], k)) | {"table": name, "n_seeds": len(seeds),
                                                     "seeds": " ".join(map(str, seeds)), "seed_note": seed_note(seeds)}
            row["mean"] = float(v["value"].mean()) if len(v) else np.nan
            row["sd"] = float(v["value"].std(ddof=1)) if len(v) > 1 else np.nan
            row["status"] = "ok" if len(v) else "unavailable for every seed"
            out.append(row)
    cols = ["table", *VARIANT_KEYS, "set", "group", "label", "scope", "positives", "sets", "metric", "mean", "sd",
            "n_seeds", "seeds", "seed_note", "status"]
    return pd.DataFrame(out).reindex(columns=cols)


def reconciliation(pooled: pd.DataFrame, ablation: pd.DataFrame, cross: pd.DataFrame,
                   closed: pd.DataFrame, open_set: pd.DataFrame) -> pd.DataFrame:
    """The E5 quick-check script's three tables recomputed here (its definitions), next to the independent
    definitions of this module. Values are computed, never typed in."""
    rows = []
    sd = lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else np.nan  # noqa: E731
    # table 1: E0 pooled AUROC, metrics.json quick check (the script's source) vs recomputed from preds.parquet
    if not pooled.empty:
        base = pooled[(pooled["experiment"] == "baseline") & (pooled["status"] == "ok")]
        for (backbone, protocol, head, s), g in base.groupby(["backbone", "protocol", "head", "set"]):
            seeds = sorted(int(x) for x in g["seed"])
            rows.append({"table": "1 E5 on E0", "backbone": backbone, "protocol": protocol, "head": head, "set": s,
                         "seeds": " ".join(map(str, seeds)), "seed_note": seed_note(seeds),
                         "quantity": "AUROC, pooled (all rows, unbalanced)",
                         "e5_check_definition": float(g["quickcheck_auroc"].mean()),
                         "e5_check_definition_sd": sd(g["quickcheck_auroc"].to_numpy(float)),
                         "e5_check_source": "metrics.json eval (evaluate.py quick check)",
                         "independent": float(g["pooled_auroc"].mean()),
                         "independent_sd": sd(g["pooled_auroc"].to_numpy(float)),
                         "independent_definition": "recomputed from preds.parquet after the row checks",
                         "n_fake": int(g["n_fake"].iloc[0]), "n_real": int(g["n_real"].iloc[0])})
    # table 2: E2 held-out family vs all reals, LOO_SET, seed 0
    if not ablation.empty:
        e2 = ablation[(ablation["comparison"] == "held_out_family_vs_all_reals") & (ablation["set"] == LOO_SET)]
        for _, r in e2.iterrows():
            for head in ("two_heads", "binary"):
                rows.append({"table": "2 E5 on E2", "backbone": r["backbone"], "protocol": r["protocol"],
                             "head": head, "set": LOO_SET, "held_out_family": r["family"], "seeds": r["seeds"],
                             "seed_note": r["seed_note"],
                             "quantity": "AUROC, held-out family fakes vs all reals, pooled",
                             "e5_check_definition": r.get(f"{head}_mean", np.nan),
                             "e5_check_definition_sd": r.get(f"{head}_sd", np.nan),
                             "e5_check_source": "preds.parquet joined to the split and the index",
                             "independent": np.nan,
                             "independent_definition": "balanced per-lineage held-out AUROC: summary/loo_held_out.csv",
                             "n_fake": r.get("n_fake"), "n_real": r.get("n_real"), "status": r["status"]})
    # table 3: open-set attribution on the baselines
    if not cross.empty:
        base = cross[cross["experiment"] == "baseline"]
        within_c = (closed[(closed["experiment"] == "baseline") & (closed["set"] == LOO_SET)]
                    if not closed.empty else closed)
        within_o = (open_set[(open_set["experiment"] == "baseline") & (open_set["set"] == LOO_SET)
                             & (open_set["positives"] == "genuinely_unseen")] if not open_set.empty else open_set)
        specs = [("exact generator accuracy, known-generator fakes", "exact_acc", "n_known",
                  "exact_acc_all_classes", "within core_validation (core_test has no known-generator fakes)", "c"),
                 ("family accuracy, known-generator fakes", "family_acc", "n_known",
                  "family_acc_all_classes", "within core_validation", "c"),
                 ("share routed to unknown-generator", "routing_all_unknown_class", "n_unknown_class",
                  "routing_genuinely_unseen", "genuinely unseen generators only (cross-set)", "x"),
                 ("share routed to unknown-generator", "routing_all_unknown_class", "n_unknown_class",
                  "routing_trained_as_unknown", "outlier-exposure + small-class generators only (cross-set)", "x"),
                 ("AUROC of p_unknown_gen vs known-generator fakes", "auroc_all_unknown_class_cross_set",
                  "n_unknown_class", "auroc_p_unknown_gen", "within core_validation, genuinely unseen only", "o"),
                 ("AUROC of p_unknown_gen vs known-generator fakes", "auroc_all_unknown_class_cross_set",
                  "n_unknown_class", "auroc_genuinely_unseen_cross_set", "cross-set, genuinely unseen only", "x")]
        for (backbone, protocol), g in base.groupby(["backbone", "protocol"]):
            g = g[g["head"] == "two_heads"]
            all_seeds = tuple(sorted(int(x) for x in g["seed"]))
            for seeds in [(x,) for x in all_seeds] + ([all_seeds] if len(all_seeds) > 1 else []):
                gs = g[g["seed"].isin(seeds) & ~g["status"].str.startswith("unavailable")]
                for quantity, mine, n_col, ind, ind_def, src in specs:
                    other = {"c": within_c, "x": gs, "o": within_o}[src]
                    other = other[(other["backbone"] == backbone) & (other["protocol"] == protocol)
                                  & other["seed"].isin(seeds)] if len(other) else other
                    vals = gs[mine].to_numpy(float) if mine in gs else np.array([])
                    ivals = other[ind].to_numpy(float) if len(other) and ind in other else np.array([])
                    rows.append({"table": "3 open-set attribution", "backbone": backbone, "protocol": protocol,
                                 "head": "two_heads", "set": "+".join(CROSS_SETS),
                                 "seeds": " ".join(map(str, seeds)), "seed_note": seed_note(list(seeds)),
                                 "quantity": quantity,
                                 "e5_check_definition": finite_mean(vals),
                                 "e5_check_definition_sd": sd(vals),
                                 "e5_check_source": "core_validation + core_test fakes pooled; 'unseen' = every "
                                                    "unknown-generator fake (outlier exposure and small classes "
                                                    "included)",
                                 "independent": finite_mean(ivals),
                                 "independent_sd": sd(ivals), "independent_definition": ind_def,
                                 "n_known": int(gs["n_known"].iloc[0]) if "n_known" in gs and len(gs) else np.nan,
                                 "n_unknown_class": int(gs["n_unknown_class"].iloc[0]) if "n_unknown_class" in gs
                                 and len(gs) else np.nan,
                                 "n_genuinely_unseen": int(gs["n_genuinely_unseen"].iloc[0])
                                 if "n_genuinely_unseen" in gs and len(gs) else np.nan,
                                 "same_fake_population_across_runs": bool(gs["fake_population_sha256"].nunique() == 1)
                                 if "fake_population_sha256" in gs and len(gs) else np.nan,
                                 "fake_population_sha256": gs["fake_population_sha256"].iloc[0]
                                 if "fake_population_sha256" in gs and len(gs) else ""})
    return pd.DataFrame(rows)


def loo_open_set(root: Path, ready: pd.DataFrame, open_set: pd.DataFrame) -> pd.DataFrame:
    """The e5_open_set figure's numbers (analysis.figures.open_set_table, unchanged) next to the same held-out
    family scored against known-generator fakes only (outlier-exposure and other unknown classes left out)."""
    from analysis import figures as F
    fig = F.open_set_table(SimpleNamespace(root=root, set_name=LOO_SET, ready=lambda: ready))
    if fig.empty:
        return fig
    fig = fig.rename(columns={"auroc_unknown": "auroc_figure_protocol", "n_seen": "n_seen_family_fakes",
                              "n_held_out": "n_held_out_family_fakes"})
    fig["figure_protocol"] = ("e5_open_set: held-out-family fakes vs every seen-family fake (outlier-exposure, "
                              "small-class and excluded-style fakes included)")
    if open_set.empty:
        return fig
    mine = open_set[(open_set["set"] == LOO_SET) & (open_set["scope"] == "within_set")
                    & (open_set["positives"] == "held_out_family")]
    mine = mine[["run_id", "auroc_p_unknown_gen", "status_p_unknown_gen", "n_neg"]].rename(columns={
        "auroc_p_unknown_gen": "auroc_vs_known_generators_only", "status_p_unknown_gen": "status_vs_known_only",
        "n_neg": "n_known_generator_fakes"})
    return fig.merge(mine, on="run_id", how="left")


# ---- main ---------------------------------------------------------------------------------------------------------

def output_paths(out: Path) -> list[Path]:
    return [out / f for f in OUTPUTS] + [out / SOURCE]


def run(root: Path, out: Path, keep_going: bool = False, use_queue: bool = True, allow_unlogged: bool = False,
        cfg_path: Path = SPLITS_CFG, log=print) -> int:
    out.mkdir(parents=True, exist_ok=True)
    for p in output_paths(out):            # never leave outputs of an earlier run that this run does not replace
        p.unlink(missing_ok=True)
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    tax = Taxonomy.read()
    cat = RC.catalog(root, use_queue=use_queue, allow_unlogged=allow_unlogged)
    ready = cat[cat["ready"] & cat["experiment"].isin(RC.EXPERIMENTS)].copy()
    if ready.empty:
        log("no ready runs; nothing written")
        return 1
    ready["split_path"] = [str(split_file(r, root)) for _, r in ready.iterrows()]

    splits = {}
    for (name, p), _ in ready.groupby(["split", "split_path"]):
        splits[(name, p)] = pq.read_table(p, columns=schemas.SPLIT_SCHEMA.names).to_pandas()
    wanted = pd.concat([s[["pool", "row_id"]] for s in splits.values()]).drop_duplicates()
    index = read_index_rows(root, wanted)
    infos = {k: build_split_info(k[0], Path(k[1]), s, index, tax, cfg) for k, s in splits.items()}
    log(f"{len(ready)} ready runs, {len(infos)} split files, {len(index):,} index rows")

    results = []
    for _, r in ready.iterrows():
        results.append(analyse_run(r, infos[(r["split"], r["split_path"])], tax))
        log(f"  {r['run_id']}: {', '.join(c['set'] + ' ' + c['status'] for c in results[-1].checks)}")
    frame = lambda attr: pd.DataFrame([x for res in results for x in getattr(res, attr)])  # noqa: E731
    checks = frame("checks")
    generators = pd.concat([i.generators for i in infos.values()], ignore_index=True)
    checks.to_csv(out / "attribution_checks.csv", index=False)
    generators.to_csv(out / "split_generator_groups.csv", index=False)
    n_failed = int((checks["status"] == "failed").sum())
    if n_failed and not keep_going:
        log(f"{n_failed} (run, set) checks failed; see attribution_checks.csv. Nothing else written "
            "(--keep-going leaves them out and continues)")
        return 1

    pooled, closed, groups = frame("pooled"), frame("closed"), frame("groups")
    open_set, consistency, cross = frame("open_set"), frame("consistency"), frame("cross")
    ablation = head_ablation(pooled)
    tables = {"pooled_auroc.csv": pooled, "head_ablation_pooled.csv": ablation,
              "attribution_closed_set.csv": closed, "attribution_groups.csv": groups, "open_set_auroc.csv": open_set,
              "head_consistency.csv": consistency,
              "open_set_loo.csv": loo_open_set(root, ready, open_set),
              "attribution_summary.csv": summarize({"pooled_auroc": pooled, "closed_set": closed, "groups": groups,
                                                    "open_set": open_set, "head_consistency": consistency,
                                                    "e5_check_cross": cross}),
              "e5_check_reconciliation.csv": reconciliation(pooled, ablation, cross, closed, open_set)}
    for name, t in tables.items():
        t.to_csv(out / name, index=False)

    source = {
        "mode": "attribution", "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "queue_confirmed": bool(use_queue and not allow_unlogged), "keep_going": keep_going,
        "n_runs": len(ready), "n_failed_checks": n_failed,
        "n_warning_checks": int((checks["status"] == "warning").sum()),
        "code_sha256": sha256(Path(__file__)), "taxonomy_sha256": sha256(paths.TAXONOMY_CSV),
        "splits_config_sha256": sha256(cfg_path),
        "splits": {f"{k[0]} ({k[1]})": sha256(k[1]) for k in infos},
        "runs": {r["run_id"]: {f: sha256(Path(r["path"]) / f) for f in
                               ("preds.parquet", "model_card.json", "config.yaml", "metrics.json")}
                 for _, r in ready.iterrows()},
        "outputs_sha256": {f: sha256(out / f) for f in OUTPUTS},
    }
    (out / SOURCE).write_text(json.dumps(source, indent=2))     # last: its presence marks a complete set of outputs
    log(f"wrote {len(OUTPUTS)} tables and {SOURCE} to {out}"
        + (f"; {n_failed} failed (run, set) checks left out" if n_failed else ""))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=None, help="root holding runs/, splits/, index/ and logs/ (default OF_DATA)")
    ap.add_argument("--out", default=None, help="output folder (default <data root>/analysis/attribution)")
    ap.add_argument("--keep-going", action="store_true", help="leave failed (run, set) checks out and continue")
    ap.add_argument("--no-queue", action="store_true",
                    help="trust the artifacts, not queue.log (recorded in attribution_source.json)")
    ap.add_argument("--allow-unlogged", action="store_true", help="accept complete runs missing from queue.log")
    args = ap.parse_args(argv)
    root = Path(args.data_root).expanduser() if args.data_root else paths.OF_DATA
    out = Path(args.out).expanduser() if args.out else root / "analysis" / "attribution"
    if args.no_queue or args.allow_unlogged:
        print("WARNING: runs not confirmed by queue.log may be included; attribution_source.json records this")
    return run(root, out, keep_going=args.keep_going, use_queue=not args.no_queue, allow_unlogged=args.allow_unlogged)


if __name__ == "__main__":
    raise SystemExit(main())
