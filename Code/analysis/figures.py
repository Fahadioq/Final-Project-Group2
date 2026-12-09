"""Report figures (PLAN section 7): E0-E5 plus the E3.1 metadata baseline, from queue-confirmed runs only.

    cd Code && nice -n 10 ~/dl-venv/bin/python -m analysis.metrics --all    # per-run CSVs first (incremental)
    cd Code && nice -n 10 ~/dl-venv/bin/python -m analysis.figures          # then every figure that has its runs

Runs are found by analysis.run_catalog (done in logs/runs/queue.log, all run files present, not smoke or mock),
their per-lineage / per-generator CSVs come from analysis.metrics, and the cross-run tables from
analysis.transfer_matrix, so a figure always shows the same numbers as the tables. Variants (backbone, protocol,
head) are never pooled. Nothing here is drawn from mock or synthetic runs: those never reach the catalog's ready list.

Written to --out (default <data root>/analysis/figures, outside git; copy reviewed figures to the report):
  <name>.png (and .pdf with --pdf)   one file per figure that has data
  figures_status.csv                 every figure: drawn / partial / pending / not comparable, why, and its runs
  missing_runs.csv                   every run planned in scripts/run_experiments.sh and its current status

Figures (primary variant: resnet50, protocol C+FE, two heads; primary set core_validation, see --set):
  e0_baseline_per_lineage   E0 per-lineage AUROC (detection rate at tau on fake-only sets), ResNet-50 vs ConvNeXt-T
  e1_transfer_auroc         E1 train family x test lineage AUROC (single-family runs, baseline row for reference)
  e1_style_ablation         SDXL with vs without anime/illustration training data, per SDXL generator
  e2_loo_held_out           E2 held-out family AUROC: baseline vs left out (matching seeds; pending ones marked)
  e2_loo_gap_heatmap        E2 AUROC gap for every held-out family x test lineage
  e2_flux2                  FLUX.2 left in vs left out, on every evaluation set
  e3_flip_tests             E3 flip tests on fakes only: format flip (@fakejpeg75); the size flip stays pending
                            until its set name is confirmed (SIZE_FLIP_PREFIX); other @fake* sets are listed, not drawn
  e3_protocols              E3 pixel protocols C+FE / N / R (baseline per lineage, held-out family per run)
  e3_metadata_vs_cnn        E3.1 metadata-only classifier vs the CNN baseline on identical rows (row ids checked)
  e3_metadata_importance    E3.1 permutation importance (and the best single-feature rule)
  e4_jpeg_robustness        E4 AUROC vs JPEG quality per lineage: trained on it (baseline) vs held out (LOO)
  e5_binary_vs_two_head     E5 binary-only head vs two heads (same comparison as e3_protocols)
  e5_open_set               EXPLORATORY until the protocol is confirmed: held-out-family vs seen-family fakes,
                            AUROC of p_unknown_gen (two-head LOO runs); status "exploratory", stamped on the figure
  architecture              baseline per-generator results grouped by the taxonomy's denoiser

Missing results are never filled in: a cell or bar without its run is left empty and labelled "pending". Each
figure lists the planned runs it needs (NEEDS, from planned_runs); if any of them, a seed, a family or a JPEG
quality is missing, a drawn figure becomes "partial" and figures_status.csv names the missing combinations
(column missing). The runs column lists exactly the runs whose numbers are plotted. While queue.log has no "ALL DONE" line every figure carries a
"PRELIMINARY" stamp. The metadata-vs-CNN figure is only "drawn" when the metadata classifier scored exactly the
row ids of each compared CNN run (from metadata_preds.parquet and the run's preds.parquet) for every set; otherwise
its status is "not comparable (shared rows only)", it is drawn on the shared rows only, titled and stamped as
PROVISIONAL and not a full-set comparison, with the shared row counts per panel, and the differences are listed in
metadata_vs_cnn_coverage.csv. Dataset resize robustness (C x0.75 / x0.5) was cancelled and has no figure.

Owner: Analysis & App.
"""
from __future__ import annotations

import argparse
import json
import textwrap
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from analysis import metrics as M  # noqa: E402
from analysis import transfer_matrix as TM  # noqa: E402
from analysis.run_catalog import catalog, queue_log  # noqa: E402
from common import paths  # noqa: E402

# ---- what was planned (mirrors scripts/run_experiments.sh, commit c0a4973) ---------------------------------

FAMILIES = ["sd12", "sdxl", "sd35", "flux1", "flux2", "proprietary", "video"]
TEST_ONLY = ["other_dit", "wild", "unknown_arch"]
JPEG_QUALITIES = [95, 85, 75, 60, 50]
FORMAT_FLIP = "@fakejpeg75"
SIZE_FLIP_PREFIX = None        # set name suffix of the size flip (e.g. "fakesize") once the team confirms it; until
                               # then any other @fake* set is listed as unconfirmed and never drawn
BASE = "baseline_all_families"
PRIMARY = ("resnet50", "C+FE", "two_heads")          # backbone, protocol, head


def planned_runs() -> pd.DataFrame:
    """Every run (and robustness pass) scripts/run_experiments.sh queues, with its experiment."""
    rows = []
    add = lambda rid, exp: rows.append({"run_id": rid, "planned_for": exp})  # noqa: E731
    for s in (0, 1, 2):
        add(f"{BASE}_resnet50_s{s}", "E0 baseline")
        add(f"{BASE}_convnext_tiny_s{s}", "E0 baseline (ConvNeXt-T)")
    for f in [*FAMILIES, "sdxl_with_anime"]:
        add(f"single_family_{f}_resnet50_s0", "E1 single family" + (" (style ablation)" if "anime" in f else ""))
    for s in (0, 1, 2):
        for f in FAMILIES:
            add(f"leave_one_out_without_{f}_resnet50_s{s}", "E2 leave one out")
    for s in (0, 1, 2):
        add(f"{BASE}_resnet50_s{s}_binary", "E5 binary head")
    for f in FAMILIES:
        add(f"leave_one_out_without_{f}_resnet50_s0_binary", "E5 binary head")
    for v in ("N", "R"):
        add(f"{BASE}_resnet50_s0_view{v}", f"E3 protocol {v}")
        for f in FAMILIES:
            add(f"leave_one_out_without_{f}_resnet50_s0_view{v}", f"E3 protocol {v}")
    for f in FAMILIES:
        add(f"leave_one_out_without_{f}_convnext_tiny_s0", "E2 leave one out (ConvNeXt-T)")
    add(f"{BASE}_resnet50_s0 robustness", "E4 JPEG + E3 format flip")
    for f in FAMILIES:
        add(f"leave_one_out_without_{f}_resnet50_s0 robustness", "E4 JPEG + E3 format flip")
    return pd.DataFrame(rows)


def _loo(f: str, seed: int, suffix: str = "") -> str:
    return f"leave_one_out_without_{f}_resnet50_s{seed}{suffix}"


E0_RESNET = [f"{BASE}_resnet50_s{s}" for s in (0, 1, 2)]
ROBUSTNESS = [f"{BASE}_resnet50_s0 robustness"] + [f"{_loo(f, 0)} robustness" for f in FAMILIES]
NEEDS = {   # planned runs (planned_runs) each figure needs to be complete; a missing one makes it "partial"
    "e0_baseline_per_lineage": E0_RESNET + [f"{BASE}_convnext_tiny_s{s}" for s in (0, 1, 2)],
    "e1_transfer_auroc": [f"single_family_{f}_resnet50_s0" for f in FAMILIES] + E0_RESNET,
    "e1_style_ablation": ["single_family_sdxl_resnet50_s0", "single_family_sdxl_with_anime_resnet50_s0"],
    "e2_loo_held_out": [_loo(f, s) for f in FAMILIES for s in (0, 1, 2)] + E0_RESNET,
    "e2_loo_gap_heatmap": [_loo(f, s) for f in FAMILIES for s in (0, 1, 2)] + E0_RESNET,
    "e2_flux2": [_loo("flux2", s) for s in (0, 1, 2)] + E0_RESNET,
    "e3_flip_tests": ROBUSTNESS,
    "e3_protocols": [f"{BASE}_resnet50_s0{v}" for v in ("", "_viewN", "_viewR")]
                    + [_loo(f, 0, v) for f in FAMILIES for v in ("", "_viewN", "_viewR")],
    "e3_metadata_vs_cnn": E0_RESNET,
    "e3_metadata_importance": [],
    "e4_jpeg_robustness": ROBUSTNESS,
    "e5_binary_vs_two_head": E0_RESNET + [f"{BASE}_resnet50_s{s}_binary" for s in (0, 1, 2)]
                             + [_loo(f, 0, v) for f in FAMILIES for v in ("", "_binary")],
    "e5_open_set": [_loo(f, s) for f in FAMILIES for s in (0, 1, 2)],
    "architecture": E0_RESNET,
}


def missing_runs(cat: pd.DataFrame) -> pd.DataFrame:
    plan = planned_runs()
    by_id = cat.set_index("run_id") if len(cat) else pd.DataFrame(columns=["status", "robustness_queue"])
    status = []
    for rid in plan["run_id"]:
        base, _, robust = rid.partition(" ")
        if base not in by_id.index:
            status.append("not started (no run directory)")
        elif robust:
            r = by_id.loc[base]
            rq = r["robustness_queue"] if isinstance(r["robustness_queue"], str) else "not started"
            status.append("done" if rq == "done" and r["ready"] else f"pending (robustness: {rq}; run: {r['status']})")
        else:
            status.append(by_id.loc[base, "status"])
    plan["status"] = status
    plan["ready"] = plan["status"].isin(["ready", "done"])
    return plan


# ---- style (palette: dataviz reference instance; light surface) --------------------------------------------

SERIES = ["#257de0", "#f47230", "#00b894"]          # categorical slots 1-3 (validated all-pairs); never cycled
INK, INK2, GRID, AXIS, PENDING = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#efefef"
HEADER_IN = {"legend": 0.05, "title": 0.08, "line": 0.24}   # inches above the panels for legend, title, stamp
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96"])
DIV = LinearSegmentedColormap.from_list("div", ["#0f4a96", "#6aabf1", "#efefef", "#f18a8a", "#a81d1e"])
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
                     "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
                     "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight"})


@dataclass
class Inputs:
    root: Path
    cat: pd.DataFrame
    lineage: pd.DataFrame            # per-lineage rows of every ready run (test sets, no @ sets)
    generator: pd.DataFrame
    stale: list[str]                 # ready runs whose per-run CSVs are missing or out of date
    all_done: bool
    set_name: str = TM.PRIMARY_SET
    watermark: str | None = None
    n_boot: int = M.N_BOOT
    meta_dir: Path | None = None
    plan: pd.DataFrame | None = None  # missing_runs(cat)
    _all_sets: dict = field(default_factory=dict)

    def ready(self) -> pd.DataFrame:
        return self.cat[self.cat["ready"]]

    def robustness_done(self) -> list[str]:
        """Runs whose planned robustness pass is done (only these can be checked for missing @ sets)."""
        st = self.plan.set_index("run_id")["status"]
        return [r.split(" ")[0] for r in ROBUSTNESS if st.get(r) == "done"]

    def missing_of(self, run_ids: list[str]) -> list[str]:
        """Planned runs (or robustness passes) that are not ready, or whose per-run metrics are stale."""
        status = self.plan.set_index("run_id")["status"]
        out = []
        for rid in run_ids:
            st = status.get(rid, "not planned")
            if st not in ("ready", "done"):
                out.append(f"{rid} ({st})")
            elif rid.split(" ")[0] in self.stale:
                out.append(f"{rid} (per-run metrics out of date)")
        return out

    def per_run_all_sets(self, by: str = "lineage") -> pd.DataFrame:
        """Like transfer_matrix.load_tables but keeping the @jpeg / @fake* sets (robustness and flip tests)."""
        if by not in self._all_sets:
            parts = []
            for _, run in self.ready().iterrows():
                if not M.analysis_current(Path(run["path"])):
                    continue
                t = pd.read_csv(M.analysis_dir(run["path"]) / f"per_{by}.csv")
                for c in TM.RUN_COLS:
                    t[c] = run[c]
                parts.append(t)
            self._all_sets[by] = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=TM.RUN_COLS)
        return self._all_sets[by]


@dataclass
class Result:
    status: str                      # drawn | partial | pending | not comparable
    detail: str
    fig: plt.Figure | None = None
    runs: list[str] = field(default_factory=list)      # the runs whose numbers are plotted
    missing: list[str] = field(default_factory=list)   # expected combinations not in the figure (beyond NEEDS)


def variant_rows(df: pd.DataFrame, backbone=PRIMARY[0], protocol=PRIMARY[1], head=PRIMARY[2]) -> pd.DataFrame:
    if df.empty:
        return df
    return df[(df["backbone"] == backbone) & (df["protocol"] == protocol) & (df["head"] == head)]


def metric_for(set_name: str, part: pd.DataFrame) -> tuple[str, str]:
    """AUROC where the set has reals; the detection rate at tau on fake-only sets (supplement_t2i)."""
    if len(part) and part["status"].astype(str).str.startswith("fake-only").all():
        return "tpr_at_tau", "detection rate at tau"
    return "auroc", "AUROC"


def stamp(fig: plt.Figure, inp: Inputs, note: str = "", provisional: bool = False, extra_flag: str = "") -> None:
    n = int(inp.cat["ready"].sum()) if len(inp.cat) else 0
    foot = f"{n} queue-confirmed runs | generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC"
    width = int(fig.get_figwidth() * 17)          # characters per line at 7 pt
    if note:
        foot = textwrap.fill(note, width) + "\n" + foot
    fig.canvas.draw()                             # place the footnote under the lowest tick label / axis title
    low = fig.get_tightbbox(fig.canvas.get_renderer()).y0 / fig.get_figheight()
    fig.text(0.01, low - 0.06 / fig.get_figheight(), foot, ha="left", va="top", fontsize=7, color=INK2)
    flags = []
    if inp.watermark:
        flags.append(inp.watermark)
    if not inp.all_done:
        flags.append("PRELIMINARY: training still running")
    if provisional:
        flags.append("PROVISIONAL: shared rows only, not the full test sets")
    if extra_flag:
        flags.append(extra_flag)
    if flags:
        y = getattr(fig, "_flag_y", 1.0 + HEADER_IN["title"] / fig.get_figheight())
        fig.text(0.01, y, " | ".join(flags), ha="left", va="bottom", fontsize=8, color="#a81d1e", weight="bold")


def header(fig: plt.Figure, title: str, axes=None) -> None:
    """Title, then one legend for the figure (from the panel with the most series), above every panel."""
    h_in = fig.get_figheight()
    top = max(a.get_position().y1 for a in fig.axes) if fig.axes else 1.0
    h, labels = [], []
    if axes is not None:
        h, labels = max((a.get_legend_handles_labels() for a in np.ravel(axes)), key=lambda hl: len(hl[0]))
    y = max(top, 1.0) + HEADER_IN["legend"] / h_in
    if len(h) > 1:
        fig.legend(h, labels, loc="lower left", bbox_to_anchor=(0.01, y), ncol=len(h), fontsize=8,
                   handlelength=1.2, columnspacing=1.5, borderaxespad=0, borderpad=0)
        y += HEADER_IN["line"] / h_in
    fig.suptitle(title, x=0.01, y=y, ha="left", va="bottom", fontsize=10.5, weight="bold", color=INK)
    fig._flag_y = y + HEADER_IN["line"] / h_in


def bars(ax, labels, series: dict[str, list], errs: dict[str, list] | None = None, ylabel="", ylim=(0, 1.02)):
    """Grouped bars, one colour per series in fixed slot order; NaN bars are left empty and marked 'pending'."""
    x = np.arange(len(labels))
    k = max(len(series), 1)
    w = 0.8 / k
    for i, (name, vals) in enumerate(series.items()):
        vals = np.asarray(vals, dtype=float)
        pos = x - 0.4 + w * (i + 0.5)
        yerr = None
        if errs and name in errs:
            yerr = np.asarray(errs[name], dtype=float)
            yerr = np.where(np.isnan(yerr), 0, yerr)
        ax.bar(pos, np.nan_to_num(vals), w * 0.92, color=SERIES[i], label=name, yerr=yerr,
               error_kw={"elinewidth": 0.8, "ecolor": INK2, "capsize": 2})
        for p, v in zip(pos, vals):
            if np.isnan(v):
                ax.text(p, 0.02, "pending", rotation=90, ha="center", va="bottom", fontsize=6.5, color=INK2)
    ax.set_xticks(x, labels, rotation=30, ha="right")
    pad = max(0.0, (3 - len(labels)) / 2)          # a lone group keeps normal bar widths
    ax.set_xlim(-0.6 - pad, len(labels) - 0.4 + pad)
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)


def heatmap(ax, mat: pd.DataFrame, cmap, vmin, vmax, fmt="{:.2f}", outline=None):
    vals = mat.to_numpy(dtype=float)
    shown = np.ma.masked_invalid(vals)
    cm = cmap.with_extremes(bad=PENDING)
    im = ax.imshow(shown, cmap=cm, vmin=vmin, vmax=vmax, aspect="auto")
    for (i, j), v in np.ndenumerate(vals):
        if np.isnan(v):
            ax.text(j, i, "-", ha="center", va="center", fontsize=7, color=INK2)
        else:
            rgba = cm((v - vmin) / (vmax - vmin) if vmax > vmin else 0.5)
            light = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2] > 0.55
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=7, color=INK if light else "white")
    ax.set_xticks(range(mat.shape[1]), mat.columns, rotation=30, ha="right")
    ax.set_yticks(range(mat.shape[0]), mat.index)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if outline:
        for i, j in outline:
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.2))
    return im


def ordered(names, first=FAMILIES, then=TEST_ONLY) -> list[str]:
    names = list(dict.fromkeys(names))
    rank = {n: i for i, n in enumerate([*first, *then])}
    return sorted(names, key=lambda n: (rank.get(n, len(rank)), n))


# ---- E0 -------------------------------------------------------------------------------------------------------

def fig_e0_baseline(inp: Inputs) -> Result:
    base = inp.lineage[(inp.lineage["experiment"] == "baseline") & (inp.lineage["protocol"] == PRIMARY[1])
                       & (inp.lineage["head"] == PRIMARY[2])]
    if base.empty:
        return Result("pending", "no ready E0 baseline run")
    summ = TM.seed_summary(base, ["backbone"])
    sets = [s for s in [inp.set_name, "core_test", "reddit_test", "supplement_t2i", "supplement_edit"]
            if s in set(summ["set"])]
    backbones = [b for b in ("resnet50", "convnext_tiny") if b in set(summ["backbone"])]
    fig, axes = plt.subplots(1, len(sets), figsize=(4.2 * len(sets), 3.4), squeeze=False)
    for ax, s in zip(axes[0], sets):
        part = summ[summ["set"] == s]
        metric, label = metric_for(s, part)
        groups = ordered(part["group"])
        series, errs = {}, {}
        for b in backbones:
            p = part[part["backbone"] == b].set_index("group").reindex(groups)
            seeds = p["seeds"].dropna().iloc[0] if p["seeds"].notna().any() else ""
            name = f"{b} ({seeds})"
            series[name] = p[f"{metric}_mean"].tolist()
            errs[name] = p[f"{metric}_sd"].tolist()
        bars(ax, groups, series, errs, ylabel=label)
        ax.set_title(s)
    header(fig, "E0 baseline: per-lineage detection (mean +/- sd over seeds)", axes)
    missing = [b for b in ("resnet50", "convnext_tiny") if b not in backbones]
    stamp(fig, inp, "Balanced per lineage: each lineage's fakes vs an equal number of the set's reals."
          + (f" Missing backbone: {missing}." if missing else ""))
    runs = sorted(base.loc[base["set"].isin(sets) & base["backbone"].isin(backbones), "run_id"].unique())
    return Result("partial" if missing else "drawn", f"backbones {backbones}; sets {sets}", fig, runs)


# ---- E1 -------------------------------------------------------------------------------------------------------

def fig_e1_transfer(inp: Inputs) -> Result:
    tm = TM.transfer_matrix(inp.lineage)
    if tm.empty:
        return Result("pending", "no ready single-family or baseline run")
    tm = variant_rows(tm)
    part = tm[tm["set"] == inp.set_name]
    if part.empty:
        return Result("pending", f"no primary-variant transfer rows on {inp.set_name}")
    mat = part.pivot_table(index="train_family", columns="test_lineage", values="auroc_mean", aggfunc="first")
    rows = ["all_families", *FAMILIES]
    mat = mat.reindex(index=rows, columns=ordered(mat.columns))
    mat.index = ["all (baseline)" if r == "all_families" else r for r in mat.index]
    outline = [(i, j) for i, r in enumerate(mat.index) for j, c in enumerate(mat.columns) if r == c]
    fig, ax = plt.subplots(figsize=(1.0 + 0.62 * mat.shape[1], 1.0 + 0.42 * mat.shape[0]))
    im = heatmap(ax, mat, SEQ, 0.5, 1.0, outline=outline)
    fig.colorbar(im, ax=ax, shrink=0.8, label="AUROC")
    ax.set_xlabel("test lineage")
    ax.set_ylabel("trained on")
    header(fig, f"E1 transfer matrix ({inp.set_name}, {'/'.join(PRIMARY)})")
    pend = [f for f in FAMILIES if f not in set(part["train_family"])]
    stamp(fig, inp, "Outlined: the training family's own lineage. Grey '-': run pending or lineage not in the set."
          + (f" Pending training families: {pend}." if pend else ""))
    lin = variant_rows(inp.lineage)
    runs = sorted(lin.loc[lin["experiment"].isin(["single_family", "baseline"]) & lin["family"].isin(["all_families",
                          *FAMILIES]) & (lin["set"] == inp.set_name), "run_id"].unique())
    return Result("partial" if pend else "drawn", f"pending training families: {pend}" if pend else "all families",
                  fig, runs)


def fig_e1_style(inp: Inputs) -> Result:
    st = TM.style_ablation(inp.lineage, inp.generator)
    if st.empty:
        return Result("pending", "needs single_family_sdxl and single_family_sdxl_with_anime (same variant and seed)")
    g = variant_rows(st[(st["level"] == "generator") & (st["set"] == inp.set_name)])
    if g.empty:
        return Result("pending", f"no SDXL generators on {inp.set_name}")
    g = g.sort_values("diff_auroc")
    fig, ax = plt.subplots(figsize=(6.0, 0.9 + 0.32 * len(g)))
    y = np.arange(len(g))
    ax.barh(y, g["diff_auroc"], color=SERIES[0], height=0.6)
    labels = [f"{n}  [{s}]" if isinstance(s, str) and s else n for n, s in zip(g["group"], g.get("style", [""] * len(g)))]
    ax.set_yticks(y, labels)
    ax.axvline(0, color=AXIS, lw=0.8)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("AUROC with anime/illustration data - without")
    header(fig, f"E1 SDXL style ablation, per SDXL generator ({inp.set_name})")
    stamp(fig, inp, "[style] from taxonomy/generator_taxonomy.csv. One seed per run (s0).")
    sf = variant_rows(inp.generator)
    sf = sf[(sf["experiment"] == "single_family") & (sf["set"] == inp.set_name)]
    seeds = set(sf.loc[sf["family"] == "sdxl", "seed"]) & set(sf.loc[sf["family"] == "sdxl_with_anime", "seed"])
    runs = sorted(sf.loc[sf["family"].isin(["sdxl", "sdxl_with_anime"]) & sf["seed"].isin(seeds), "run_id"].unique())
    return Result("drawn", f"{len(g)} SDXL generators", fig, runs)


# ---- E2 -------------------------------------------------------------------------------------------------------

def _paired_runs(inp: Inputs, families=FAMILIES, set_name: str | None = None) -> list[str]:
    """Primary-variant leave-one-out runs that have a baseline run with the same seed, and those baseline runs:
    exactly the runs behind transfer_matrix.loo_gaps' numbers."""
    lin = variant_rows(inp.lineage)
    if lin.empty:
        return []
    if set_name:
        lin = lin[lin["set"] == set_name]
    base = lin[lin["experiment"] == "baseline"]
    loo = lin[(lin["experiment"] == "leave_one_out") & lin["family"].isin(families) & lin["seed"].isin(base["seed"])]
    return sorted(set(loo["run_id"]) | set(base.loc[base["seed"].isin(loo["seed"]), "run_id"]))


def _held(inp: Inputs) -> pd.DataFrame:
    return variant_rows(TM.held_out_rows(TM.loo_gaps(inp.lineage)))


def fig_e2_held_out(inp: Inputs) -> Result:
    held = _held(inp)
    if held.empty:
        return Result("pending", "no ready leave-one-out run of the primary variant")
    part = held[held["set"] == inp.set_name].set_index("held_out").reindex(FAMILIES)
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    bars(ax, FAMILIES, {"with it in training (baseline)": part["base_auroc"].tolist(),
                        "left out": part["auroc"].tolist()},
         {"left out": part["gap_auroc_sd"].tolist()}, ylabel="AUROC on the held-out lineage", ylim=(0, 1.12))
    ticks = []
    for i, f in enumerate(FAMILIES):
        r = part.loc[f]
        if pd.notna(r.get("gap_auroc")):
            top = np.nanmax([r["base_auroc"], r["auroc"]])
            ax.text(i, top + 0.02, f"{-r['gap_auroc']:+.2f}", ha="center", fontsize=7.5, color=INK)
            ticks.append(f"{f}\n({r['seeds']})")
        elif isinstance(r.get("pending_seeds"), str) and r["pending_seeds"]:
            ticks.append(f"{f}\n(no baseline {r['pending_seeds']})")
        else:
            ticks.append(f)
    ax.set_xticks(range(len(FAMILIES)), ticks, rotation=0, ha="center", fontsize=8)
    for t in ax.get_xticklabels():
        if t.get_text().startswith("flux2"):
            t.set_fontweight("bold")
    header(fig, f"E2 leave one family out: the held-out lineage ({inp.set_name}, {'/'.join(PRIMARY)})", ax)
    pend = [f for f in FAMILIES if pd.isna(part.loc[f, "gap_auroc"])]
    stamp(fig, inp, "Number above each pair: AUROC change when the family is left out (mean over the matching "
          "seeds in brackets). Error bars: sd of that change over seeds." + (f" Pending: {pend}." if pend else ""))
    return Result("partial" if pend else "drawn", f"pending: {pend}" if pend else "every family", fig,
                  _paired_runs(inp, set_name=inp.set_name))


def fig_e2_gap_heatmap(inp: Inputs) -> Result:
    gaps = variant_rows(TM.loo_gaps(inp.lineage))
    part = gaps[gaps["set"] == inp.set_name] if len(gaps) else gaps
    if part.empty or part["gap_auroc"].notna().sum() == 0:
        return Result("pending", "no paired leave-one-out / baseline seeds yet")
    mat = part.pivot_table(index="held_out", columns="test_lineage", values="gap_auroc", aggfunc="first")
    mat = mat.reindex(index=FAMILIES, columns=ordered(mat.columns))
    lim = max(0.05, float(np.nanmax(np.abs(mat.to_numpy()))))
    outline = [(i, j) for i, r in enumerate(mat.index) for j, c in enumerate(mat.columns) if r == c]
    fig, ax = plt.subplots(figsize=(1.0 + 0.62 * mat.shape[1], 1.0 + 0.42 * mat.shape[0]))
    im = heatmap(ax, mat, DIV, -lim, lim, fmt="{:+.2f}", outline=outline)
    fig.colorbar(im, ax=ax, shrink=0.8, label="AUROC gap (baseline - left out)")
    ax.set_xlabel("test lineage")
    ax.set_ylabel("left out of training")
    header(fig, f"E2 AUROC gap per test lineage ({inp.set_name}, {'/'.join(PRIMARY)})")
    stamp(fig, inp, "Red: worse without the family. Outlined: the held-out lineage itself. "
          "Grey '-': no matching baseline seed or run pending.")
    pend = [f for f in FAMILIES if f not in set(part.dropna(subset=["gap_auroc"])["held_out"])]
    return Result("partial" if pend else "drawn", f"pending: {pend}" if pend else "every family", fig,
                  _paired_runs(inp, set_name=inp.set_name))


def fig_e2_flux2(inp: Inputs, family: str = "flux2") -> Result:
    held = _held(inp)
    part = held[held["held_out"] == family] if len(held) else held
    if part.empty or (part["gap_auroc"].notna().sum() == 0 and part["gap_tpr_at_tau"].notna().sum() == 0):
        return Result("pending", f"needs leave_one_out_without_{family} and a baseline run with the same seed")
    rows = []
    for _, r in part.iterrows():
        fake_only = str(r.get("status", "")).startswith("fake-only")
        m = "tpr_at_tau" if fake_only else "auroc"
        rows.append({"set": r["set"] + (" (detection rate)" if fake_only else ""), "base": r[f"base_{m}"],
                     "loo": r[m], "seeds": r["seeds"]})
    t = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(1.6 + 1.3 * len(t), 3.4))
    bars(ax, t["set"].tolist(), {"FLUX.2 in training (baseline)": t["base"].tolist(),
                                 "FLUX.2 left out": t["loo"].tolist()}, ylabel="AUROC / detection rate on FLUX.2 fakes")
    for i, (b, lo, s) in enumerate(zip(t["base"], t["loo"], t["seeds"])):
        if pd.notna(b) and pd.notna(lo):
            ax.text(i, max(b, lo) + 0.02, f"{b:.2f} -> {lo:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(range(len(t)), [f"{a}\n({s})" for a, s in zip(t["set"], t["seeds"])], rotation=0, ha="center",
                  fontsize=8)
    ax.set_ylim(0, 1.12)
    header(fig, "E2 headline: FLUX.2 left in vs left out of training", ax)
    stamp(fig, inp, "Mean over seeds that have both runs. Sets without reals show the detection rate at tau.")
    return Result("drawn", f"sets {t['set'].tolist()}", fig, _paired_runs(inp, [family]))


# ---- E3 flip tests and protocols; E5 heads ------------------------------------------------------------------

def fig_e3_flips(inp: Inputs) -> Result:
    allt = variant_rows(inp.per_run_all_sets("lineage"))
    sets = allt["set"].astype(str) if len(allt) else pd.Series(dtype=str)
    found = sorted({s.split("@", 1)[1] for s in sets if "@fake" in s and s.split("@", 1)[0] == inp.set_name})
    size = [f for f in found if SIZE_FLIP_PREFIX and f.startswith(SIZE_FLIP_PREFIX)]
    unconfirmed = [f for f in found if not f.startswith("fakejpeg") and f not in size]
    flips = [f for f in found if f.startswith("fakejpeg")] + size
    size_note = (f"size flip sets {size}" if size else
                 "size flip pending: set naming not confirmed" + (f" (unconfirmed sets present, not drawn: {unconfirmed})"
                                                                   if unconfirmed else ""))
    if not flips:
        return Result("pending", f"no format-flip sets ({inp.set_name}@fakejpeg*) yet: the robustness passes have not "
                      f"finished; {size_note}")
    runs = sorted(allt.loc[sets.isin([f"{inp.set_name}@{f}" for f in flips]), "run_id"].unique())
    panels = []
    base = allt[(allt["experiment"] == "baseline") & allt["run_id"].isin(runs)]
    if len(base):
        panels.append(("baseline (trained on every family): per lineage", base, None))
    loo = allt[(allt["experiment"] == "leave_one_out") & allt["run_id"].isin(runs)]
    if len(loo):
        panels.append(("leave one out: the held-out lineage", loo, "held_out"))
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 3.5), squeeze=False)
    plotted = set()
    for ax, (title, df, mode) in zip(axes[0], panels):
        if mode is None:
            run = sorted(df["run_id"].unique())[0]
            df = df[df["run_id"] == run]
            groups = ordered(df.loc[df["set"] == inp.set_name, "group"])
            pick = lambda s, g: df[(df["set"] == s) & (df["group"] == g)]  # noqa: E731
            title = f"baseline ({run}): per lineage"
        else:
            df = df[df["family"] == df["group"]]
            groups = ordered(df["family"].unique())
            pick = lambda s, g: df[(df["set"] == s) & (df["family"] == g) & (df["seed"] == 0)]  # noqa: E731
        series = {"original": [], **{f"fakes only: {f.replace('fake', '')}": [] for f in flips}}
        for g in groups:
            r = pick(inp.set_name, g)
            series["original"].append(r["tpr_at_tau"].iloc[0] if len(r) else np.nan)
            for f in flips:
                r = pick(f"{inp.set_name}@{f}", g)
                series[f"fakes only: {f.replace('fake', '')}"].append(r["tpr_at_tau"].iloc[0] if len(r) else np.nan)
                if len(r):
                    plotted |= set(r["run_id"])
        bars(ax, groups, dict(list(series.items())[:3]), ylabel="fakes detected at tau")
        ax.set_title(title, fontsize=9)
    header(fig, f"E3 flip tests on {inp.set_name}: transform the fakes only, reals untouched", axes)
    stamp(fig, inp, "A detector that relies on format/size cues loses fakes when only the fakes are changed. "
          + (f"Size flip: {size_note}." if not size else f"Size flip sets: {size}."))
    have = set(allt.loc[sets == f"{inp.set_name}{FORMAT_FLIP}", "run_id"])
    lacking = [f"{rid} robustness: no {inp.set_name}{FORMAT_FLIP}" for rid in inp.robustness_done()
               if rid in set(allt["run_id"]) and rid not in have]
    return Result("drawn" if size else "partial", f"flip sets {flips}; {size_note}", fig, sorted(plotted),
                  lacking)


def _ablation(inp: Inputs, key: str, values: list[str], fixed: dict, title: str) -> Result:
    """Variants that differ only in `key`: baseline AUROC per lineage, and leave-one-out AUROC on the held-out
    lineage. Each bar averages only the seeds that every compared variant has for that lineage/family."""
    df = inp.lineage
    if df.empty:
        return Result("pending", "no ready run")
    for k, v in fixed.items():
        df = df[df[k] == v]
    df = df[df[key].isin(values) & df["experiment"].isin(["baseline", "leave_one_out"]) & (df["set"] == inp.set_name)]
    df = df[(df["experiment"] == "baseline") | (df["family"] == df["group"])]      # LOO: the held-out lineage only
    present = [v for v in values if v in set(df[key])]
    if len(present) < 2:
        return Result("pending", f"needs at least two of {values}; ready: {present}")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    used, plotted = set(), set()
    for ax, exp in zip(axes, ["baseline", "leave_one_out"]):
        part = df[df["experiment"] == exp]
        groups = ordered(part["group"])
        series = {v: [] for v in present}
        for g in groups:
            cell = part[part["group"] == g]
            have = [v for v in present if (cell[key] == v).any()]   # a variant without a run here: 'pending'
            common = set.intersection(*[set(cell.loc[cell[key] == v, "seed"]) for v in have]) if have else set()
            used |= common
            for v in present:
                c = cell[(cell[key] == v) & cell["seed"].isin(common)]
                series[v].append(c["auroc"].mean() if len(c) else np.nan)
                plotted |= set(c["run_id"])
        bars(ax, groups, series, ylabel="AUROC" + (" on the held-out lineage" if exp == "leave_one_out" else ""))
        ax.set_title("baseline: per lineage" if exp == "baseline" else "leave one out: held-out lineage", fontsize=9)
    header(fig, f"{title} ({inp.set_name})", axes)
    stamp(fig, inp, f"Each group: mean over the seeds that all of its ready variants share ({TM.seed_list(used) or 'none'}). "
          "'pending': that variant's run for the lineage/family is not ready.")
    missing = [v for v in values if v not in present]
    return Result("partial" if missing else "drawn", f"variants {present}" + (f"; pending {missing}" if missing else ""),
                  fig, sorted(plotted))


def fig_e3_protocols(inp: Inputs) -> Result:
    return _ablation(inp, "protocol", ["C+FE", "N", "R+FE"], {"backbone": "resnet50", "head": "two_heads"},
                     "E3 pixel protocols: C+FE (crops, JPEG-equalized) vs N (native crops) vs R (resized)")


def fig_e5_heads(inp: Inputs) -> Result:
    return _ablation(inp, "head", ["two_heads", "binary"], {"backbone": "resnet50", "protocol": "C+FE"},
                     "E5 ablation: two heads (real/fake + attribution) vs binary head only")


# ---- E4 -------------------------------------------------------------------------------------------------------

def fig_e4_jpeg(inp: Inputs) -> Result:
    allt = variant_rows(inp.per_run_all_sets("lineage"))
    if allt.empty or not allt["set"].astype(str).str.contains("@jpeg").any():
        return Result("pending", "no JPEG robustness sets yet (robustness passes run last in the queue)")
    xs = ["orig", *[str(q) for q in JPEG_QUALITIES]]
    set_of = {"orig": inp.set_name, **{str(q): f"{inp.set_name}@jpeg{q}" for q in JPEG_QUALITIES}}
    lins = [f for f in FAMILIES]
    fig, axes = plt.subplots(1, len(lins), figsize=(2.0 * len(lins), 2.8), sharey=True)
    pending, runs = [], set()
    for ax, lin in zip(axes, lins):
        drawn = False
        for i, (label, exp, fam) in enumerate([("trained on it (baseline)", "baseline", "all_families"),
                                               ("held out (leave one out)", "leave_one_out", lin)]):
            d = allt[(allt["experiment"] == exp) & (allt["family"] == fam) & (allt["seed"] == 0) & (allt["group"] == lin)]
            y = [d.loc[d["set"] == set_of[x], "auroc"].mean() if (d["set"] == set_of[x]).any() else np.nan for x in xs]
            if np.isnan(y[1:]).all():
                pending.append(f"{lin}: {label}")
                continue
            drawn = True
            runs |= set(d["run_id"])
            ax.plot(xs, y, color=SERIES[i], lw=2, marker="o", ms=4, label=label)
        ax.set_title(lin, fontsize=9)
        ax.set_ylim(0.4, 1.0)
        ax.tick_params(axis="x", labelsize=7)
        if not drawn:
            ax.set_xticks([])
            ax.text(0.5, 0.5, "pending", transform=ax.transAxes, ha="center", fontsize=8, color=INK2)
    axes[0].set_ylabel("AUROC")
    axes[len(lins) // 2].set_xlabel("JPEG quality (every image)")
    header(fig, f"E4 JPEG robustness per lineage ({inp.set_name}, seed 0)", axes)
    stamp(fig, inp, "Dataset resize robustness (C x0.75/x0.5) was cancelled." + (f" Pending: {pending}." if pending else ""))
    sets_of = allt.groupby("run_id")["set"].agg(set)
    lacking = [f"{rid} robustness: no {inp.set_name}@jpeg{q}" for rid in inp.robustness_done()
               if rid in sets_of.index for q in JPEG_QUALITIES if f"{inp.set_name}@jpeg{q}" not in sets_of[rid]]
    return Result("partial" if pending else "drawn", f"pending: {pending}" if pending else "every lineage", fig,
                  sorted(runs), lacking)


# ---- E5 open set ----------------------------------------------------------------------------------------------

def open_set_table(inp: Inputs) -> pd.DataFrame:
    """Per two-head leave-one-out run: AUROC of p_unknown_gen separating held-out-family fakes from seen-family
    fakes on the primary set (reals and test-only lineages left out)."""
    from sklearn.metrics import roc_auc_score
    runs = variant_rows(inp.ready())
    runs = runs[runs["experiment"] == "leave_one_out"]
    rows = []
    for _, r in runs.iterrows():
        t = pq.read_table(Path(r["path"]) / "preds.parquet",
                          columns=["row_id", "set", "label", "p_unknown_gen"]).to_pandas()
        t = t[(t["set"] == inp.set_name) & (t["label"] == 1)]
        if t.empty:
            continue
        idx = M.read_index(inp.root, pools=None, columns=("row_id", "lineage"), row_ids=t["row_id"].tolist())
        t = t.merge(idx, on="row_id", how="inner")
        t = t[t["lineage"].isin(FAMILIES) & t["p_unknown_gen"].notna()]
        y = (t["lineage"] == r["family"]).to_numpy()
        row = {"run_id": r["run_id"], "held_out": r["family"], "seed": r["seed"], "n_held_out": int(y.sum()),
               "n_seen": int((~y).sum()), "auroc_unknown": np.nan}
        if y.any() and (~y).any() and t["p_unknown_gen"].nunique() > 1:
            row["auroc_unknown"] = float(roc_auc_score(y, t["p_unknown_gen"]))
        rows.append(row)
    return pd.DataFrame(rows)


def fig_e5_open_set(inp: Inputs) -> Result:
    t = open_set_table(inp)
    if t.empty or t["auroc_unknown"].isna().all():
        return Result("pending", "no two-head leave-one-out run with p_unknown_gen scores on " + inp.set_name)
    g = t.groupby("held_out")["auroc_unknown"]
    mean, sd = g.mean().reindex(FAMILIES), g.std(ddof=1).reindex(FAMILIES)
    seeds = t.dropna(subset=["auroc_unknown"]).groupby("held_out")["seed"].agg(TM.seed_list).reindex(FAMILIES)
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    bars(ax, FAMILIES, {"p_unknown_gen": mean.tolist()}, {"p_unknown_gen": sd.tolist()},
         ylabel="AUROC: held-out vs seen fakes")
    ax.axhline(0.5, color=AXIS, lw=0.8, ls="--")
    ax.set_xticks(range(len(FAMILIES)), [f"{f}\n({s})" if isinstance(s, str) else f for f, s in zip(FAMILIES, seeds)],
                  rotation=0, ha="center", fontsize=8)
    header(fig, f"EXPLORATORY | E5 open set: does the unknown-generator score flag the held-out family? "
           f"({inp.set_name})")
    stamp(fig, inp, "Exploratory: this protocol (AUROC of p_unknown_gen, held-out family's fakes as positives vs fakes of "
          "the families the run trained on) is not yet confirmed by the Modeling role; not a reported result. "
          "Dashed: chance.", extra_flag="EXPLORATORY: protocol not confirmed")
    pend = [f for f in FAMILIES if pd.isna(mean.get(f))]
    return Result("exploratory", "protocol not confirmed" + (f"; pending: {pend}" if pend else ""), fig,
                  sorted(t.dropna(subset=["auroc_unknown"])["run_id"]))


# ---- E3.1 metadata baseline -------------------------------------------------------------------------------------

def metadata_source(inp: Inputs, needed: list[str]) -> tuple[dict | None, str]:
    """The finished E3.1 evaluation's source.json, if every needed output still has the hash it was written with."""
    src_path = inp.meta_dir / "metadata_eval_source.json"
    fix = "run `python -m analysis.shortcut_baseline --evaluate-only` (AWS)"
    if not src_path.exists():
        return None, f"no finished metadata evaluation in {inp.meta_dir} ({src_path.name} missing): {fix}"
    src = json.loads(src_path.read_text())
    hashes = src.get("outputs_sha256") or {}
    for f in needed:
        if f not in hashes:
            return None, f"{f} was not produced by the last metadata evaluation: {fix}"
        if not (inp.meta_dir / f).exists() or M.sha256(inp.meta_dir / f) != hashes[f]:
            return None, f"{f} is missing or not the one the last metadata evaluation wrote (stale): {fix}"
    return src, ""


def comparison_frames(meta_set: pd.DataFrame, cnn_sets: dict[str, pd.DataFrame]):
    """The rows every given CNN run and the metadata model scored (one common intersection), as the metadata frame
    and one frame per CNN run with the same row_id / label / lineage columns and only p_fake replaced. Balanced
    samples drawn from these frames are therefore identical for the metadata model and every CNN run."""
    common = set(meta_set["row_id"])
    for p in cnn_sets.values():
        common &= set(p["row_id"])
    rows = meta_set[meta_set["row_id"].isin(common)].sort_values("row_id", kind="stable").reset_index(drop=True)
    cnn = {r: rows.drop(columns=["p_fake"]).merge(p[["row_id", "p_fake"]].drop_duplicates("row_id"), on="row_id",
                                                   how="left", validate="one_to_one")
           for r, p in cnn_sets.items()}
    return rows, cnn


def metadata_vs_cnn(inp: Inputs) -> dict:
    """Row-id coverage of every E0 baseline run against the metadata model's scored rows, and the comparison.

    A (run, set) pair whose labels disagree with the metadata rows is excluded and flagged, never rescored with
    the metadata labels. For each backbone and set the comparison uses one common intersection of the rows that the
    metadata model and every included run of that backbone scored, so the metadata side is the same for every seed.
    Returns coverage, comparison, problem (text), frames {(backbone, set): (metadata rows, {run: CNN rows})}.
    """
    res = {"coverage": pd.DataFrame(), "comparison": pd.DataFrame(), "problem": "", "frames": {}, "pending": ""}
    src, why = metadata_source(inp, ["metadata_preds.parquet"])
    if src is None:
        res["pending"] = why
        return res
    meta = pd.read_parquet(inp.meta_dir / "metadata_preds.parquet")
    split_name = "/".join(Path(src["split"]).with_suffix("").parts[-2:])
    problems = []
    split_now = inp.root / "splits" / f"{split_name}.parquet"
    if split_now.exists() and M.sha256(split_now) != src.get("split_sha256"):
        problems.append(f"{split_name} changed since the metadata evaluation: rerun --evaluate-only")
    if M.sha256(paths.TAXONOMY_CSV) != src.get("taxonomy_sha256"):
        problems.append("taxonomy changed since the metadata evaluation: rerun --evaluate-only")
    runs = inp.ready()
    runs = runs[(runs["experiment"] == "baseline") & (runs["split"] == split_name)
                & (runs["protocol"] == PRIMARY[1]) & (runs["head"] == PRIMARY[2])]          # E0 runs
    if runs.empty:
        res["pending"] = f"no ready CNN baseline run on {split_name}"
        return res
    cov, preds, taus = [], {}, {}
    meta_by_set = {s: g for s, g in meta.groupby("set")}
    for _, r in runs.iterrows():
        run = M.read_run(r["path"])
        p = run["preds"]
        preds[r["run_id"]] = p[~p["set"].str.contains("@") & (p["set"] != "dev")]   # test sets, as the metadata model
        taus[r["run_id"]] = run["card"]["tau"]
        p = preds[r["run_id"]]
        for s in sorted(set(meta_by_set) | set(p["set"].unique())):
            ps, ms = p[p["set"] == s], meta_by_set.get(s, meta.iloc[:0])
            c_ids, m_ids = set(ps["row_id"]), set(ms["row_id"])
            both = c_ids & m_ids
            cl = ps[ps["row_id"].isin(both)].drop_duplicates("row_id").set_index("row_id")["label"].sort_index()
            ml = ms[ms["row_id"].isin(both)].drop_duplicates("row_id").set_index("row_id")["label"].sort_index()
            mismatch = int((cl.astype(int) != ml.astype(int)).sum()) if both else 0
            cov.append({"run_id": r["run_id"], "backbone": r["backbone"], "seed": r["seed"], "set": s,
                        "n_cnn": len(c_ids), "n_metadata": len(m_ids), "n_both": len(both),
                        "cnn_only": len(c_ids - m_ids), "metadata_only": len(m_ids - c_ids),
                        "label_mismatch": mismatch, "exact": bool(c_ids) and c_ids == m_ids and mismatch == 0,
                        "included": bool(both) and mismatch == 0})
    coverage = pd.DataFrame(cov)
    bad_labels = coverage[coverage["label_mismatch"] > 0]
    if len(bad_labels):
        problems.append("labels disagree with the metadata rows, excluded until resolved: "
                        + str([f"{a}:{b} ({n} rows)" for a, b, n in bad_labels[["run_id", "set", "label_mismatch"]]
                               .itertuples(index=False)]))
    differ = coverage[~coverage["exact"] & (coverage["label_mismatch"] == 0)]
    if len(differ):
        problems.append(f"row ids differ for {[f'{a}:{b}' for a, b in differ[['run_id', 'set']].itertuples(index=False)]}")

    comp = []
    for (backbone, s), g in coverage.groupby(["backbone", "set"]):
        use = g[g["included"]]
        if use.empty or s not in meta_by_set:
            continue
        rows, cnn = comparison_frames(meta_by_set[s], {r: preds[r][preds[r]["set"] == s] for r in use["run_id"]})
        if rows.empty:
            continue
        full = bool(g["exact"].all())
        label = "exact (full set)" if full else (f"shared rows only (not the full set): {len(rows):,} rows common to "
                                                f"the metadata model and {len(use)} of {len(g)} run(s)")
        res["frames"][(backbone, s)] = (rows, cnn)
        parts = [M.evaluate_groups(rows, src["tau"], by="lineage", n_boot=inp.n_boot).assign(model="metadata")]
        parts += [M.evaluate_groups(f, taus[r], by="lineage", n_boot=inp.n_boot).assign(model=r) for r, f in cnn.items()]
        for t in parts:
            t["compare_group"], t["rows"], t["n_rows_compared"] = backbone, label, len(rows)
            comp.append(t)
    res.update(coverage=coverage, comparison=pd.concat(comp, ignore_index=True) if comp else pd.DataFrame(),
               problem="; ".join(problems))
    return res


COMPARISON_FILES = ("metadata_vs_cnn.csv", "metadata_vs_cnn_coverage.csv")


def fig_e3_metadata_vs_cnn(inp: Inputs, out: Path | None = None) -> Result:
    if out is not None:                       # never leave an earlier comparison looking current
        for f in COMPARISON_FILES:
            if (out / f).exists():
                (out / f).rename(out / f.replace(".csv", ".stale.csv"))
    res = metadata_vs_cnn(inp)
    coverage, comp, problem = res["coverage"], res["comparison"], res["problem"]
    if out is not None and len(coverage):
        coverage.to_csv(out / COMPARISON_FILES[1], index=False)
        if len(comp):
            comp.to_csv(out / COMPARISON_FILES[0], index=False)
    if res["pending"]:
        return Result("pending", res["pending"])
    primary = comp[comp["compare_group"] == PRIMARY[0]] if len(comp) else comp
    if primary.empty:
        return Result("pending", "nothing to compare for the primary backbone" + (f": {problem}" if problem else ""))
    sets = [s for s in [inp.set_name, "core_test", "reddit_test", "supplement_t2i", "supplement_edit"]
            if s in set(primary["set"])]
    exact = not problem
    fig, axes = plt.subplots(1, len(sets), figsize=(4.4 * len(sets), 3.4), squeeze=False)
    plotted = set()
    for ax, s in zip(axes[0], sets):
        part = primary[primary["set"] == s]
        metric, label = metric_for(s, part)
        groups = ordered(part["group"])
        cnn = part[part["model"] != "metadata"]
        plotted |= set(cnn["model"])
        n = cnn["model"].nunique()
        series = {f"CNN baseline (mean of {n} seed{'s' if n > 1 else ''})":
                  cnn.groupby("group")[metric].mean().reindex(groups).tolist(),
                  "metadata only (E3.1)": part[part["model"] == "metadata"].set_index("group")[metric]
                  .reindex(groups).tolist()}
        errs = {list(series)[0]: cnn.groupby("group")[metric].std(ddof=1).reindex(groups).tolist()}
        bars(ax, groups, series, errs, ylabel=label)
        c = coverage[(coverage["backbone"] == PRIMARY[0]) & (coverage["set"] == s)]
        k = int(part["n_rows_compared"].iloc[0])
        if part["rows"].iloc[0].startswith("exact"):
            ax.set_title(f"{s} (full set, {k:,} rows)")
        else:
            ax.set_title(f"{s}: shared rows only\n{k:,} common rows; CNN runs {int(c['n_cnn'].min()):,}-"
                         f"{int(c['n_cnn'].max()):,}, metadata {int(c['n_metadata'].max()):,}", fontsize=8.5)
    header(fig, "E3.1 shortcut audit: metadata-only classifier vs CNN on the same images" if exact else
           "E3.1 shortcut audit (PROVISIONAL): metadata-only vs CNN on the rows both scored, NOT the full test sets",
           axes)
    stamp(fig, inp, ("Row ids identical to every compared CNN run's preds.parquet for every set. " if exact else
                     f"Not an exact full-set comparison: {problem}. ") +
          "Per set, one common set of rows for the metadata model and every included CNN seed, scored with "
          "analysis.metrics.evaluate_groups (metadata_vs_cnn_coverage.csv). Each model at its own tau.",
          provisional=not exact)
    status = "not comparable (shared rows only)" if problem else "drawn"
    return Result(status, (f"PROVISIONAL, not a full-set comparison: {problem}" if problem else
                           "row ids identical for every compared run and set"), fig, sorted(plotted))


def fig_e3_importance(inp: Inputs) -> Result:
    src, why = metadata_source(inp, ["metadata_importance.csv"])
    if src is None:
        return Result("pending", why)
    p = inp.meta_dir / "metadata_importance.csv"
    t = pd.read_csv(p).sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(6.0, 0.9 + 0.3 * len(t)))
    y = np.arange(len(t))
    ax.barh(y, t["importance_mean"], xerr=t["importance_std"], color=SERIES[0], height=0.6,
            error_kw={"elinewidth": 0.8, "ecolor": INK2})
    ax.set_yticks(y, t["feature"])
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("drop in ROC-AUC when the feature is shuffled (dev)")
    header(fig, "E3.1 metadata-only classifier: permutation importance")
    note = f"{int(t['n_rows'].iloc[0]):,} balanced dev rows, {int(t['n_repeats'].iloc[0])} repeats."
    rules, _ = metadata_source(inp, ["metadata_single_feature.csv"])
    if rules is not None:
        r = pd.read_csv(inp.meta_dir / "metadata_single_feature.csv")
        best = r[r["best"]].iloc[0]
        note += f" Best single-feature rule: {best['rule']} (dev balanced accuracy {best['dev_balanced_acc']:.3f})."
    stamp(fig, inp, note)
    return Result("drawn", "from metadata_importance.csv", fig, [])


# ---- architecture ------------------------------------------------------------------------------------------------

def fig_architecture(inp: Inputs) -> Result:
    gen = variant_rows(inp.generator[inp.generator["experiment"] == "baseline"])
    if gen.empty:
        return Result("pending", "no ready primary-variant baseline run")
    summ = TM.seed_summary(gen, ["backbone"])
    tax = pd.read_csv(paths.TAXONOMY_CSV, usecols=["canonical", "denoiser"]).dropna().drop_duplicates("canonical")
    summ = summ.merge(tax.rename(columns={"canonical": "group"}), on="group", how="left")
    summ["denoiser"] = summ["denoiser"].fillna("not in taxonomy")
    sets = [s for s in [inp.set_name, "core_test", "supplement_t2i"] if s in set(summ["set"])]
    fig, axes = plt.subplots(1, len(sets), figsize=(4.6 * len(sets), 3.6), squeeze=False)
    for ax, s in zip(axes[0], sets):
        part = summ[summ["set"] == s]
        metric, label = metric_for(s, part)
        cats = sorted(part["denoiser"].unique(), key=lambda c: (-part.loc[part["denoiser"] == c, f"{metric}_mean"].median(), c))
        rng = np.random.default_rng(0)
        for i, c in enumerate(cats):
            v = part.loc[part["denoiser"] == c, f"{metric}_mean"].dropna()
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=22, color=SERIES[0], edgecolor="white", lw=0.6, zorder=3)
            if len(v):
                ax.hlines(v.median(), i - 0.3, i + 0.3, color=INK, lw=1.2, zorder=4)
            ax.text(i, 0.02, f"n={len(v)}", ha="center", fontsize=6.5, color=INK2, transform=ax.get_xaxis_transform())
        ax.set_xticks(range(len(cats)), cats, rotation=30, ha="right")
        ax.set_ylim(0, 1.02)
        ax.set_ylabel(f"{label} per generator")
        ax.set_title(s)
    header(fig, "Baseline detection per generator, grouped by denoiser architecture")
    stamp(fig, inp, "One dot per generator (mean over seeds); line: median. Denoiser labels from the taxonomy "
          "(some marked 'verify' there).")
    return Result("drawn", f"sets {sets}", fig, sorted(gen.loc[gen["set"].isin(sets), "run_id"].unique()))


FIGURES = {
    "e0_baseline_per_lineage": fig_e0_baseline,
    "e1_transfer_auroc": fig_e1_transfer,
    "e1_style_ablation": fig_e1_style,
    "e2_loo_held_out": fig_e2_held_out,
    "e2_loo_gap_heatmap": fig_e2_gap_heatmap,
    "e2_flux2": fig_e2_flux2,
    "e3_flip_tests": fig_e3_flips,
    "e3_protocols": fig_e3_protocols,
    "e3_metadata_vs_cnn": fig_e3_metadata_vs_cnn,
    "e3_metadata_importance": fig_e3_importance,
    "e4_jpeg_robustness": fig_e4_jpeg,
    "e5_binary_vs_two_head": fig_e5_heads,
    "e5_open_set": fig_e5_open_set,
    "architecture": fig_architecture,
}


def load_inputs(root: Path, args) -> Inputs:
    cat = catalog(root, use_queue=not args.no_queue, allow_unlogged=args.allow_unlogged)
    lineage, stale = TM.load_tables(cat, "lineage")
    generator, _ = TM.load_tables(cat, "generator")
    q = queue_log(root)
    all_done = q.exists() and any(ln.strip().endswith("ALL DONE") for ln in q.read_text().splitlines())
    return Inputs(root=root, cat=cat, lineage=lineage, generator=generator, stale=stale, all_done=all_done,
                  plan=missing_runs(cat),
                  set_name=args.set, watermark=args.watermark, n_boot=args.n_boot,
                  meta_dir=Path(args.metadata_dir) if args.metadata_dir else root / "analysis" / "metadata")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=None, help="root holding runs/, logs/, splits/ and analysis/ (default OF_DATA)")
    ap.add_argument("--out", default=None, help="output folder (default <data root>/analysis/figures)")
    ap.add_argument("--set", default=TM.PRIMARY_SET, help="evaluation set for single-set figures")
    ap.add_argument("--only", nargs="+", choices=sorted(FIGURES), help="draw only these figures")
    ap.add_argument("--metadata-dir", default=None, help="E3.1 outputs (default <data root>/analysis/metadata)")
    ap.add_argument("--n-boot", type=int, default=M.N_BOOT, help="bootstrap resamples (metadata vs CNN)")
    ap.add_argument("--pdf", action="store_true", help="also write a PDF of each figure")
    ap.add_argument("--watermark", default=None, help="text stamped on every figure (e.g. for test or demo data)")
    ap.add_argument("--no-queue", action="store_true", help="trust the artifacts, not queue.log")
    ap.add_argument("--allow-unlogged", action="store_true", help="accept complete runs missing from queue.log")
    args = ap.parse_args(argv)
    if args.allow_unlogged or args.no_queue:
        args.watermark = " | ".join(filter(None, [args.watermark, "NOT QUEUE-CONFIRMED"]))
        print("WARNING: runs not confirmed by queue.log may be included; every figure is stamped NOT QUEUE-CONFIRMED")

    root = Path(args.data_root).expanduser() if args.data_root else paths.OF_DATA
    out = Path(args.out) if args.out else root / "analysis" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    inp = load_inputs(root, args)
    miss = inp.plan
    miss.to_csv(out / "missing_runs.csv", index=False)
    print(f"{int(inp.cat['ready'].sum())} ready runs; {int(miss['ready'].sum())} of {len(miss)} planned runs/passes "
          f"done; queue.log ALL DONE: {inp.all_done}")
    if inp.stale:
        print(f"left out, per-run metrics missing or out of date (run analysis.metrics --all): {inp.stale}")

    status = []
    for name in args.only or FIGURES:
        fn = FIGURES[name]
        try:
            res = fn(inp, out) if name == "e3_metadata_vs_cnn" else fn(inp)
        except Exception as e:  # one broken input must not stop the other figures; it is reported, not hidden
            res = Result("error", f"{type(e).__name__}: {e}")
        missing = inp.missing_of(NEEDS[name]) + res.missing
        if missing and res.status == "drawn":       # drawn, but not from every run / seed / family / quality planned
            res.status = "partial"
        if missing and res.status not in ("pending", "error"):
            res.detail += f"; {len(missing)} expected run(s) or set(s) missing (see the missing column)"
        files = []
        if res.fig is not None:
            for ext in ("png", "pdf") if args.pdf else ("png",):
                res.fig.savefig(out / f"{name}.{ext}")
                files.append(f"{name}.{ext}")
            plt.close(res.fig)
        else:
            for ext in ("png", "pdf"):               # never leave an older figure that no longer has its data
                old = out / f"{name}.{ext}"
                if old.exists():
                    old.rename(out / f"{name}.stale.{ext}")
        status.append({"figure": name, "status": res.status, "detail": res.detail, "files": " ".join(files),
                       "preliminary": not inp.all_done, "n_runs": len(res.runs), "runs": " ".join(res.runs),
                       "missing": " | ".join(missing)})
        print(f"{res.status:15s} {name}: {res.detail}")
    pd.DataFrame(status).to_csv(out / "figures_status.csv", index=False)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
