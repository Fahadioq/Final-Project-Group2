"""Figures for the individual report, made from the committed result tables (no images from the dataset).

    python alexander-silberman-individual-project/Code/report_figures.py      # from the repo root

Reads  results/header_summary_core_train.csv   (written by Code/etl/census.py)
Writes alexander-silberman-individual-project/Individual-Final-Project-Report/figures/shortcut_cues.svg
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "alexander-silberman-individual-project" / "Individual-Final-Project-Report" / "figures"

# Reference categorical palette (dataviz skill), validated for two series: real = slot 1, fake = slot 2.
REAL, FAKE = "#257de0", "#f47230"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"

ROWS = [  # (label, lineage, row name); top to bottom
    ("real", "real", "Real: LAION + Pexels"),
    ("fake", "sd12", "SD 1.x / 2.x"),
    ("fake", "sdxl", "SDXL"),
    ("fake", "sd35", "SD 3.5"),
    ("fake", "flux1", "FLUX.1"),
    ("fake", "flux2", "FLUX.2"),
    ("fake", "proprietary", "Proprietary"),
    ("fake", "video", "Video frames"),
    ("fake", "other_dit", "Other open DiT"),
]


def shortcut_cues(summary: pd.DataFrame, path: Path) -> None:
    s = summary.set_index(["label", "lineage"])
    rows = [(lab, lin, name, s.loc[(lab, lin)]) for lab, lin, name in ROWS]
    y = list(range(len(rows)))[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.1), sharey=True,
                             gridspec_kw={"width_ratios": [1, 1.25, 1], "wspace": 0.12})
    panels = [("Saved as PNG (%)", "frac_png"), ("Megapixels: median, p10 to p90", "mp"),
              ("Width and height divisible by 64 (%)", "frac_div64")]
    for ax, (title, col) in zip(axes, panels):
        for yi, (lab, _, _, r) in zip(y, rows):
            color, marker = (REAL, "o") if lab == "real" else (FAKE, "s")
            if col == "mp":
                ax.plot([r["mp_p10"], r["mp_p90"]], [yi, yi], color=color, lw=2, solid_capstyle="round", zorder=2)
                ax.scatter(r["mp_median"], yi, s=42, color=color, marker=marker, edgecolor="white", lw=1.2, zorder=3)
            else:
                ax.scatter(100 * r[col], yi, s=42, color=color, marker=marker, edgecolor="white", lw=1.2, zorder=3)
        if col == "mp":
            ax.set_xscale("log")
            ax.set_xlim(0.05, 40)
            ax.set_xticks([0.1, 1, 10])
            ax.set_xticklabels(["0.1", "1", "10"])
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        else:
            ax.set_xlim(-5, 105)
            ax.set_xticks([0, 50, 100])
        ax.set_title(title, fontsize=8.5, color=TEXT, loc="left")
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=TEXT_2, labelsize=8, length=0)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([name for _, _, name, _ in rows], fontsize=8.5, color=TEXT)
    axes[0].set_ylim(-0.6, len(rows) - 0.4)
    handles = [plt.Line2D([], [], color=REAL, marker="o", lw=0, markersize=6, label="real"),
               plt.Line2D([], [], color=FAKE, marker="s", lw=0, markersize=6, label="fake")]
    fig.legend(handles=handles, loc="upper right", ncol=2, frameon=False, fontsize=8.5, bbox_to_anchor=(0.99, 1.04))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    summary = pd.read_csv(REPO / "results" / "header_summary_core_train.csv")
    shortcut_cues(summary, OUT / "shortcut_cues.svg")
    print(f"wrote {OUT / 'shortcut_cues.svg'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
