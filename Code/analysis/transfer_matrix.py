"""E1 transfer matrix, E2 leave-one-out generalization gaps, and the SDXL style ablation (PLAN section 7).

    cd Code && python -m analysis.metrics --all             # per-run CSVs first (incremental)
    cd Code && python -m analysis.transfer_matrix           # then the cross-run tables

Reads every ready run (analysis.run_catalog: done in queue.log, all run files present, not smoke or mock) and its
per-lineage / per-generator CSVs from analysis.metrics. Runs are pooled over seeds only within one variant (same
split, backbone, protocol and head); different variants are never mixed. Every table reports n_seeds and the seeds.

Tables written to --out (default <data root>/analysis/summary, outside git; copy reviewed tables to results/):
  run_inventory.csv      every run directory with its status (ready, in progress, failed, excluded, ...)
  coverage.csv           per variant: seeds found and evaluation sets present
  transfer_matrix.csv    E1: train family x test lineage, every evaluation set, every metric (mean, sd over seeds)
  transfer_<metric>_<variant>.csv   the same on core_validation as a matrix (rows: training family)
  loo_gaps.csv           E2: leave-one-out run vs the matching baseline, per lineage and set; gap = baseline - run
  loo_held_out.csv       the held-out lineage only, sorted by AUROC gap (the E2 headline)
  style_ablation.csv     single_family/sdxl_with_anime vs single_family/sdxl, per lineage and per SDXL generator

Gaps compare a leave-one-out run only with the baseline run of the same variant and the same seed. A leave-one-out
seed without that baseline run gets no gap: it is listed in pending_seeds, and a comparison with no matching seed at
all is marked "pending". Per-run CSVs computed from older predictions or an older taxonomy (analysis.metrics
source.json) are left out and listed, never mixed in. Sets without reals
(supplement_t2i) only have tpr_at_tau (detection rate at the fixed threshold); their binary metrics stay NaN.

Owner: Analysis & App.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import metrics as M
from analysis.run_catalog import catalog
from common import paths

PRIMARY_SET = "core_validation"   # holds every training family; core_test only some (PLAN section 6)
METRICS = [*M.METRICS, "tpr_at_tau"]
GAP_METRICS = ["auroc", "f1", "oracle_f1", "tpr_at_tau"]
VARIANT_KEYS = ["backbone", "protocol", "head"]
def seed_list(seeds) -> str:
    """'s0 s1 s2': read back as text, never as a number."""
    return " ".join(f"s{int(x)}" for x in sorted(set(seeds)))


RUN_COLS = ["run_id", "experiment", "family", "backbone", "seed", "protocol", "head", "variant"]


def summary_dir(root: Path | str | None = None) -> Path:
    return Path(root or paths.OF_DATA) / "analysis" / "summary"


def load_tables(cat: pd.DataFrame, by: str) -> tuple[pd.DataFrame, list[str]]:
    """per_<by>.csv of every ready run, test sets only (no dev, no @jpeg/@fakejpeg), with the run's description.

    dev is left out: it holds only the run's own training families and was used to fix tau.

    Returns (table, run ids that are ready but whose metrics are missing or out of date).
    """
    parts, missing = [], []
    for _, run in cat[cat["ready"]].iterrows():
        path = M.analysis_dir(run["path"]) / f"per_{by}.csv"
        if not M.analysis_current(Path(run["path"])):
            missing.append(run["run_id"])
            continue
        t = pd.read_csv(path)
        if t.empty:
            continue
        sets = t["set"].astype(str)
        t = t[~sets.str.contains("@") & (sets != "dev")].drop(columns=["run_id", "mock"], errors="ignore")
        for c in RUN_COLS:
            t[c] = run[c]
        parts.append(t)
    if not parts:
        return pd.DataFrame(columns=RUN_COLS), missing
    out = pd.concat(parts, ignore_index=True)
    out["seed"] = out["seed"].astype(int)
    if "tpr_at_tau" not in out:  # CSVs written before tpr_at_tau existed
        out["tpr_at_tau"] = np.nan
    return out, missing


def seed_summary(per: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Mean and sample sd over seeds within each variant (analysis.metrics.mean_sd), plus counts and seeds."""
    rows = []
    for key, g in per.groupby(keys, dropna=False):
        dup = g.groupby("seed")["run_id"].nunique()
        if (dup > 1).any():  # two runs claim the same variant and seed: never count them as independent
            runs = sorted(g.loc[g["seed"].isin(dup[dup > 1].index), "run_id"].unique())
            print(f"warning: skipped {key}: several runs with the same variant and seed {runs}")
            continue
        seeds = sorted(g["seed"].unique())
        tables = [g[g["seed"] == s] for s in seeds]
        agg = M.mean_sd(tables, seeds, keys=["set", "group"], metrics=METRICS)
        first = tables[0].set_index(["set", "group"])
        for c in ["n_fake", "n_real", "small", "status"]:
            if c in first:
                agg[c] = [first[c].get((s, grp)) for s, grp in zip(agg["set"], agg["group"])]
        if len(seeds) == 1:  # one seed: keep its bootstrap CIs
            for m in METRICS:
                for e in ("lo", "hi"):
                    if f"{m}_{e}" in first:
                        agg[f"{m}_{e}"] = [first[f"{m}_{e}"].get((s, grp)) for s, grp in zip(agg["set"], agg["group"])]
        agg["seeds"] = seed_list(seeds)
        for k, v in zip(keys, g[keys].iloc[0]):
            agg[k] = v
        rows.append(agg)
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    return out[[*keys, *[c for c in out.columns if c not in keys]]]


def coverage(cat: pd.DataFrame) -> pd.DataFrame:
    ready = cat[cat["ready"]]
    if ready.empty:
        return pd.DataFrame(columns=["variant", "n_seeds", "seeds", "sets"])
    return (ready.groupby(["experiment", "family", *VARIANT_KEYS, "variant"])
            .agg(n_seeds=("seed", "nunique"), seeds=("seed", seed_list),
                 sets=("sets", "first"))
            .reset_index().sort_values(["experiment", "family", *VARIANT_KEYS]))


def transfer_matrix(lineage: pd.DataFrame) -> pd.DataFrame:
    """E1: single-family runs (and the all-families baseline as a reference row) x test lineage."""
    keep = lineage[(lineage["experiment"].isin(["single_family", "baseline"]))
                   & (lineage["family"] != "sdxl_with_anime")]
    if keep.empty:
        return pd.DataFrame()
    out = seed_summary(keep, ["experiment", "family", *VARIANT_KEYS])
    return (out.rename(columns={"family": "train_family", "group": "test_lineage"})
            .sort_values([*VARIANT_KEYS, "set", "experiment", "train_family", "test_lineage"], ignore_index=True))


def matrix_view(tm: pd.DataFrame, metric: str, set_name: str = PRIMARY_SET) -> dict[str, pd.DataFrame]:
    """One wide matrix per variant: rows = training family, columns = test lineage, values = seed mean."""
    views = {}
    part = tm[tm["set"] == set_name]
    for key, g in part.groupby(VARIANT_KEYS):
        views["_".join(key)] = g.pivot_table(index="train_family", columns="test_lineage",
                                             values=f"{metric}_mean", aggfunc="first")
    return views


def loo_gaps(lineage: pd.DataFrame) -> pd.DataFrame:
    """E2: each leave-one-out run vs the baseline run of the same variant and the same seed.

    Only matching seeds are compared. Seeds without a baseline run are listed in pending_seeds; a row with no
    matching seed at all has NaN gaps and comparison "pending".
    """
    loo = lineage[lineage["experiment"] == "leave_one_out"]
    base = lineage[lineage["experiment"] == "baseline"]
    if loo.empty:
        return pd.DataFrame()
    on = [*VARIANT_KEYS, "set", "group"]
    b = base[[*on, "seed", *GAP_METRICS]].rename(columns={m: f"base_{m}" for m in GAP_METRICS})
    df = loo.merge(b, on=[*on, "seed"], how="left")
    has_base = base[[*VARIANT_KEYS, "seed"]].drop_duplicates().assign(_base=True)
    df = df.merge(has_base, on=[*VARIANT_KEYS, "seed"], how="left")
    df["paired"] = df["_base"].notna()  # _base is True where a baseline run with this seed exists, else NaN
    for m in GAP_METRICS:
        df[f"gap_{m}"] = (df[f"base_{m}"] - df[m]).where(df["paired"])
    keys = [*VARIANT_KEYS, "family", "set", "group"]
    paired = df[df["paired"]]
    g = paired.groupby(keys, dropna=False)
    cols = GAP_METRICS + [f"base_{m}" for m in GAP_METRICS] + [f"gap_{m}" for m in GAP_METRICS]
    out = g[cols].mean().join(g[[f"gap_{m}" for m in GAP_METRICS]].std(ddof=1).add_suffix("_sd"))
    out["n_seeds"] = g["seed"].nunique()
    out["seeds"] = g["seed"].agg(seed_list)
    for c in ["n_fake", "n_real", "small", "status"]:
        if c in df:
            out[c] = g[c].first()
    pend = df[~df["paired"]].groupby(keys, dropna=False)
    pending = pend["seed"].agg(seed_list).rename("pending_seeds").to_frame()
    if len(pending):  # comparisons with no matching seed at all still appear, without numbers
        alone = pending.index.difference(out.index)
        if len(alone):
            first = pend[[c for c in ["n_fake", "n_real", "small", "status"] if c in df]].first().loc[alone]
            out = pd.concat([out, first.assign(n_seeds=0, seeds="")])
    out = out.join(pending, how="left")
    out["pending_seeds"] = out["pending_seeds"].fillna("")
    out["comparison"] = np.where(out["n_seeds"] > 0, "paired seeds", "pending: no baseline run with a matching seed")
    out = out.reset_index().rename(columns={"family": "held_out", "group": "test_lineage"})
    out["is_held_out"] = out["held_out"] == out["test_lineage"]
    return out.sort_values([*VARIANT_KEYS, "set", "held_out", "test_lineage"], ignore_index=True)


def held_out_rows(gaps: pd.DataFrame) -> pd.DataFrame:
    if gaps.empty:
        return gaps
    h = gaps[gaps["is_held_out"]].copy()
    return h.sort_values([*VARIANT_KEYS, "set", "gap_auroc"], ascending=[True] * 4 + [False],
                         na_position="last", ignore_index=True)


def taxonomy_info() -> pd.DataFrame:
    tax = pd.read_csv(paths.TAXONOMY_CSV, usecols=["canonical", "lineage", "style"]).dropna(subset=["canonical"])
    return tax.drop_duplicates("canonical").set_index("canonical")


def style_ablation(lineage: pd.DataFrame, generator: pd.DataFrame) -> pd.DataFrame:
    """single_family/sdxl_with_anime minus single_family/sdxl, same variant and seed: per lineage and per SDXL
    generator (the taxonomy style shows which generators are anime/illustration)."""
    parts = []
    tax = taxonomy_info()
    for level, per in (("lineage", lineage), ("generator", generator)):
        sf = per[per["experiment"] == "single_family"]
        a, b = sf[sf["family"] == "sdxl"], sf[sf["family"] == "sdxl_with_anime"]
        if a.empty or b.empty:
            continue
        on = [*VARIANT_KEYS, "seed", "set", "group"]
        m = a[[*on, "n_fake", "auroc", "f1", "tpr_at_tau"]].merge(
            b[[*on, "auroc", "f1", "tpr_at_tau"]], on=on, suffixes=("_sdxl", "_with_anime"))
        for x in ("auroc", "f1", "tpr_at_tau"):
            m[f"diff_{x}"] = m[f"{x}_with_anime"] - m[f"{x}_sdxl"]
        if level == "generator":
            m["lineage"] = m["group"].map(tax["lineage"])
            m["style"] = m["group"].map(tax["style"])
            m = m[m["lineage"] == "sdxl"]
        m.insert(0, "level", level)
        parts.append(m)
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    g = out.groupby(["level", *VARIANT_KEYS, "set", "group"], dropna=False)
    num = [c for c in out.columns if c.startswith(("auroc", "f1", "tpr", "diff", "n_fake"))]
    res = g[num].mean()
    res["n_seeds"] = g["seed"].nunique()
    for c in ("lineage", "style"):
        if c in out:
            res[c] = g[c].first()
    return res.reset_index()


def report_held_out(held: pd.DataFrame, family: str = "flux2") -> list[str]:
    """Plain-text check of one family's leave-one-out result on each set, with its rank among families."""
    lines = []
    for (bb, pr, hd, s), g in held.groupby([*VARIANT_KEYS, "set"]):
        g = g.dropna(subset=["gap_auroc"]).sort_values("gap_auroc", ascending=False).reset_index(drop=True)
        hit = g.index[g["held_out"] == family]
        if len(hit) == 0:
            continue
        r = g.loc[hit[0]]
        lines.append(f"{bb}/{pr}/{hd} {s}: {family} AUROC {r['base_auroc']:.3f} with it in training -> "
                     f"{r['auroc']:.3f} left out (gap {r['gap_auroc']:+.3f}, rank {hit[0] + 1} of {len(g)} families, "
                     f"{int(r['n_seeds'])} matching seed(s): {r['seeds']})")
    return lines


def write(df: pd.DataFrame, path: Path) -> None:
    if not df.empty:
        df.to_csv(path, index=False)
        print(f"wrote {path} ({len(df)} rows)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=None, help="root holding runs/, logs/ and analysis/ (default OF_DATA)")
    ap.add_argument("--out", default=None, help="output folder (default <data root>/analysis/summary)")
    ap.add_argument("--no-queue", action="store_true", help="trust the artifacts, not queue.log")
    ap.add_argument("--allow-unlogged", action="store_true", help="accept complete runs missing from queue.log")
    args = ap.parse_args(argv)

    cat = catalog(args.data_root, use_queue=not args.no_queue, allow_unlogged=args.allow_unlogged)
    if args.allow_unlogged:
        print("WARNING: --allow-unlogged accepts runs that queue.log does not confirm; do not report these tables "
              "without the team's confirmation (see the 'ready (not in queue.log)' rows of run_inventory.csv)")
    out = Path(args.out) if args.out else summary_dir(args.data_root)
    out.mkdir(parents=True, exist_ok=True)
    write(cat.drop(columns=["path"]), out / "run_inventory.csv")
    write(coverage(cat), out / "coverage.csv")
    print(f"{int(cat['ready'].sum())} ready runs of {len(cat)}; not ready: "
          f"{cat.loc[~cat['ready'], 'status'].value_counts().to_dict()}")

    lineage, missing = load_tables(cat, "lineage")
    generator, _ = load_tables(cat, "generator")
    if missing:
        print(f"metrics missing or out of date for {len(missing)} ready run(s), left out; run "
              f"`python -m analysis.metrics --all`: {missing}")
    if lineage.empty:
        print("nothing to summarize")
        return 0

    tm = transfer_matrix(lineage)
    write(tm, out / "transfer_matrix.csv")
    if not tm.empty:
        for metric in ("auroc", "f1"):
            for name, view in matrix_view(tm, metric).items():
                view.to_csv(out / f"transfer_{metric}_{name}.csv")
                print(f"wrote {out / f'transfer_{metric}_{name}.csv'} ({PRIMARY_SET})")
    gaps = loo_gaps(lineage)
    held = held_out_rows(gaps)
    write(gaps, out / "loo_gaps.csv")
    write(held, out / "loo_held_out.csv")
    write(style_ablation(lineage, generator), out / "style_ablation.csv")
    for line in report_held_out(held):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
