"""Build the figures of the group report (and the presentation) from files already in the repository.

Run from anywhere:  python Final-Group-Project-Report/make_figures.py
Needs Pillow, NumPy and Matplotlib. Writes Final-Group-Project-Report/figures/.

Sources (no metric is recomputed here):
  results/summary/*.csv, results/per_run/*/per_lineage.csv
      Analysis role (Code/analysis/metrics.py, transfer_matrix.py). Three charts of Code/analysis/figures.py are
      re-plotted from these committed tables, with that module's palette, because its own entry point needs the
      run directories on the course instance: e1_transfer, e2_loo_held_out and e4_jpeg_robustness. They show F1
      at the run's dev threshold, the report's main metric, where that module plots AUROC (pass "auroc" to the
      functions below for its version). Other changes are layout only: "family" for "lineage" in the axis titles,
      no seed list under each bar, larger text, and the JPEG panels in two rows. format_flip_f1 re-plots, in F1,
      the format-flip chart of the Modeling role's report.
  muhannad-...final-project.docx  Modeling role: the two-head diagram.
  fahad-...final-project.docx     Analysis & App role: screenshot of the app's Detect page (the footnote and
                                  checkbox under the attribution table are cropped).
  alexander-...figures/shortcut_cues.svg  Data role (alexander-silberman-individual-project/Code/report_figures.py).
"""
from __future__ import annotations

import csv
import io
import shutil
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from PIL import Image  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
OUT = Path(__file__).resolve().parent / "figures"

# ---- style: the palette of Code/analysis/figures.py ------------------------------------------------------------
SERIES = ["#257de0", "#f47230"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96"])
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.titlesize": 10.5,
                     "axes.titleweight": "bold", "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "savefig.dpi": 220, "savefig.bbox": "tight"})

FAMILIES = ["sd12", "sdxl", "sd35", "flux1", "flux2", "proprietary", "video"]
LABEL = {"f1": "F1", "auroc": "AUROC"}
TEST_ONLY = ["other_dit"]
JPEG = [("orig", ""), ("95", "@jpeg95"), ("85", "@jpeg85"), ("75", "@jpeg75"), ("60", "@jpeg60"), ("50", "@jpeg50")]
PRIMARY = {"backbone": "resnet50", "protocol": "C+FE", "head": "two_heads"}
SET = "core_validation"

# (docx, member inside it, output name, text bands to drop at the bottom, ink threshold, light text on dark)
FROM_DOCX = [
    ("muhannad-alhamoudi-individual-project/Individual-Final-Project-Report/muhannad-alhamoudi-final-project.docx",
     "word/media/image1.png", "two_head_detector.png", 0, 200, False),
    ("fahad-aloqayli-individual-project/Individual-Final-Project-Report/fahad-aloqayli-final-project.docx",
     "word/media/image1.png", "app_detect.png", 2, 110, True),
]

COPIED = [
    ("alexander-silberman-individual-project/Individual-Final-Project-Report/figures/shortcut_cues.svg",
     "shortcut_cues.svg"),
]


def rows(path: Path, **match) -> list[dict]:
    with open(path, newline="") as f:
        return [r for r in csv.DictReader(f) if all(r[k] == v for k, v in match.items())]


def text_bands(gray: np.ndarray, ink: int, dark: bool) -> list[tuple[int, int]]:
    """Row ranges [start, end) that hold any text pixel: darker than `ink`, or lighter if `dark`."""
    hit = ((gray > ink) if dark else (gray < ink)).any(axis=1)
    bands, i = [], 0
    while i < len(hit):
        if hit[i]:
            j = i
            while j < len(hit) and hit[j]:
                j += 1
            bands.append((i, j))
            i = j
        else:
            i += 1
    return bands


def crop_footer(im: Image.Image, n_footer: int, ink: int, dark: bool) -> Image.Image:
    """Drop the last `n_footer` text bands, cutting halfway through the gap above them."""
    if n_footer == 0:
        return im
    bands = text_bands(np.asarray(im.convert("L")), ink, dark)
    if len(bands) < n_footer + 1:
        raise ValueError(f"only {len(bands)} text bands")
    bottom = (bands[-n_footer - 1][1] + bands[-n_footer][0]) // 2
    return im.crop((0, 0, im.width, bottom))


# ---- re-plotted charts -------------------------------------------------------------------------------------------

def fig_transfer(dst: Path, metric: str = "f1") -> None:
    """Transfer matrix: single-family runs (rows) and the baseline, per-family F1 (or AUROC) on core_validation."""
    part = rows(RESULTS / "summary" / "transfer_matrix.csv", set=SET, **PRIMARY)
    col = f"{metric}_mean"
    val = {(r["train_family"], r["test_lineage"]): float(r[col]) for r in part if r[col]}
    lo = 0.0 if metric == "f1" else 0.5     # F1 reaches 0.07 off the diagonal; AUROC 0.5 is guessing
    train = ["all_families", *FAMILIES]
    test = [*FAMILIES, *TEST_ONLY]
    mat = np.array([[val.get((t, c), np.nan) for c in test] for t in train])
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    im = ax.imshow(mat, cmap=SEQ, vmin=lo, vmax=1.0, aspect="auto")
    for (i, j), v in np.ndenumerate(mat):
        rgba = SEQ((v - lo) / (1.0 - lo))
        light = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2] > 0.55
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9, color=INK if light else "white")
        if train[i] == test[j]:
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.4))
    ax.set_xticks(range(len(test)), test, rotation=30, ha="right")
    ax.set_yticks(range(len(train)), ["all (baseline)" if t == "all_families" else t for t in train])
    ax.axhline(0.5, color="white", lw=3)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("test family")
    ax.set_ylabel("training family")
    fig.colorbar(im, ax=ax, shrink=0.85, label=LABEL[metric])
    fig.savefig(dst)
    plt.close(fig)


def fig_loo(dst: Path, metric: str = "f1") -> None:
    """Leave one family out: the held-out family's F1 (or AUROC) with it in training and left out (mean over seeds)."""
    part = {r["held_out"]: r for r in rows(RESULTS / "summary" / "loo_held_out.csv", set=SET, **PRIMARY)}
    base = [float(part[f][f"base_{metric}"]) for f in FAMILIES]
    left = [float(part[f][metric]) for f in FAMILIES]
    sd = [float(part[f][f"gap_{metric}_sd"] or 0) for f in FAMILIES]
    x = np.arange(len(FAMILIES))
    w = 0.38
    fig, ax = plt.subplots(figsize=(6.6, 3.1))
    ax.bar(x - w / 2 - 0.01, base, w, color=SERIES[0], label="with it in training (baseline)")
    ax.bar(x + w / 2 + 0.01, left, w, color=SERIES[1], label="left out",
           yerr=sd, error_kw={"elinewidth": 0.9, "ecolor": INK2, "capsize": 2})
    for i, f in enumerate(FAMILIES):
        ax.text(i, max(base[i], left[i]) + 0.03, f"{left[i] - base[i]:+.2f}", ha="center", fontsize=9.5,
                color=INK, weight="bold" if f == "flux2" else "normal")
    ax.set_xticks(x, FAMILIES)
    for t in ax.get_xticklabels():
        if t.get_text() == "flux2":
            t.set_fontweight("bold")
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel(f"{LABEL[metric]} on the held-out family")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.2, handlelength=1.2)
    fig.savefig(dst)
    plt.close(fig)


def fig_jpeg(dst: Path, metric: str = "f1") -> None:
    """JPEG robustness, seed 0: per-family F1 (or AUROC) on core_validation at each JPEG quality, two rows of panels."""
    def curve(run: str, fam: str) -> list[float]:
        got = {r["set"]: float(r[metric])
               for r in rows(RESULTS / "per_run" / run / "per_lineage.csv", group_by="lineage", group=fam)
               if r["set"].startswith(SET)}
        return [got[SET + suffix] for _, suffix in JPEG]

    curves = {f: (curve("baseline_all_families_resnet50_s0", f),
                  curve(f"leave_one_out_without_{f}_resnet50_s0", f)) for f in FAMILIES}
    low = min(min(a + b) for a, b in curves.values())
    ymin = min(0.7, np.floor((low - 0.02) * 20) / 20)     # leave room under the lowest point
    xs = [q for q, _ in JPEG]
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.4), sharey=True)
    for ax, f in zip(axes.flat, FAMILIES):
        for i, (label, y) in enumerate(zip(["trained on it (baseline)", "left out (leave one out)"], curves[f])):
            ax.plot(xs, y, color=SERIES[i], lw=2, marker="o", ms=4.5, label=label)
        ax.set_title(f)
        ax.set_ylim(ymin, 1.0)
        ax.tick_params(axis="x", labelsize=8.5)
    for ax in axes[:, 0]:
        ax.set_ylabel(LABEL[metric])
    for ax in axes[1, :3]:
        ax.set_xlabel("JPEG quality")
    key = axes[1, 3]
    key.axis("off")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    key.legend(handles, labels, loc="center", fontsize=9.5, handlelength=1.6)
    fig.tight_layout(h_pad=1.2, w_pad=0.6)
    fig.savefig(dst)
    plt.close(fig)


def fig_flip(dst: Path, metric: str = "f1") -> None:
    """Format flip, baseline seed 0: mean per-family F1 (or AUROC) of the three pixel protocols on the clean test
    sets and with only the fakes JPEG-compressed at quality 75."""
    runs = [("C", "baseline_all_families_resnet50_s0"), ("R", "baseline_all_families_resnet50_s0_viewR"),
            ("N", "baseline_all_families_resnet50_s0_viewN")]
    sets = ["core_test", "reddit_test"]

    def mean(run: str, name: str) -> float:
        got = [float(r[metric]) for r in rows(RESULTS / "per_run" / run / "per_lineage.csv",
                                               group_by="lineage", set=name)]
        return float(np.mean(got))

    x = np.arange(len(runs))
    w = 0.38
    fig, axes = plt.subplots(1, len(sets), figsize=(6.6, 3.1), sharey=True)
    for ax, s in zip(axes, sets):
        clean = [mean(r, s) for _, r in runs]
        flip = [mean(r, s + "@fakejpeg75") for _, r in runs]
        ax.bar(x - w / 2 - 0.01, clean, w, color=SERIES[0], label="clean")
        ax.bar(x + w / 2 + 0.01, flip, w, color=SERIES[1], label="fakes JPEG-compressed (quality 75)")
        for i in range(len(runs)):
            ax.text(x[i], max(clean[i], flip[i]) + 0.03, f"{flip[i] - clean[i]:+.2f}", ha="center", fontsize=9.5,
                    color=INK, weight="bold" if runs[i][0] == "N" else "normal")
        ax.set_xticks(x, [k for k, _ in runs])
        ax.set_title(s)
        ax.set_ylim(0, 1.12)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axes[0].set_ylabel(f"mean per-family {LABEL[metric]}")
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncol=2, borderaxespad=0.2, handlelength=1.2)
    fig.savefig(dst)
    plt.close(fig)


def main() -> int:
    OUT.mkdir(exist_ok=True)
    for name, fn in [("e1_transfer_f1", fig_transfer), ("e2_loo_held_out_f1", fig_loo),
                     ("e4_jpeg_robustness_f1", fig_jpeg), ("format_flip_f1", fig_flip)]:
        fn(OUT / f"{name}.png", "f1")
        print(f"{name}.png: re-plotted from results/")
    for docx, member, name, n_footer, ink, dark in FROM_DOCX:
        with zipfile.ZipFile(REPO / docx) as z:
            data = z.read(member)
        if n_footer == 0:
            (OUT / name).write_bytes(data)
            print(f"{name}: from {Path(docx).name}")
            continue
        im = Image.open(io.BytesIO(data)).convert("RGB")
        out = crop_footer(im, n_footer, ink, dark)
        out.save(OUT / name, optimize=True)
        print(f"{name}: from {Path(docx).name}, rows 0-{out.height} of {im.height}")
    for src, name in COPIED:
        shutil.copyfile(REPO / src, OUT / name)
        print(f"{name}: copied")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
