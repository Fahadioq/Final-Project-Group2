"""Build the figures of the group report from files already in the repository.

Run from anywhere:  python Final-Group-Project-Report/make_figures.py
Needs Pillow and NumPy. Writes Final-Group-Project-Report/figures/.

Sources (nothing is recomputed here; every figure was made by its owner's code):
  results/figures/*.png        Analysis role (Code/analysis/figures.py). Their title band and footer are cropped,
                               because the report's captions replace them.
  muhannad-...final-project.docx  Modeling role: the two-head diagram and the format-flip chart.
  fahad-...final-project.docx     Analysis & App role: screenshot of the app's Detect page.
  alexander-...figures/shortcut_cues.svg  Data role (alexander-silberman-individual-project/Code/report_figures.py).
"""
from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "figures"

# figure name -> number of footer text lines to drop (the first text band, the title, is always dropped)
CROPPED = {
    "e1_transfer_auroc": 2,
    "e2_loo_held_out": 3,
    "e4_jpeg_robustness": 2,
}

# (docx, member inside it, output name)
FROM_DOCX = [
    ("muhannad-alhamoudi-individual-project/Individual-Final-Project-Report/muhannad-alhamoudi-final-project.docx",
     "word/media/image1.png", "two_head_detector.png"),
    ("muhannad-alhamoudi-individual-project/Individual-Final-Project-Report/muhannad-alhamoudi-final-project.docx",
     "word/media/image4.png", "format_flip.png"),
    ("fahad-aloqayli-individual-project/Individual-Final-Project-Report/fahad-aloqayli-final-project.docx",
     "word/media/image1.png", "app_detect.png"),
]

COPIED = [
    ("alexander-silberman-individual-project/Individual-Final-Project-Report/figures/shortcut_cues.svg",
     "shortcut_cues.svg"),
]


def text_bands(gray: np.ndarray, ink: int = 200) -> list[tuple[int, int]]:
    """Row ranges [start, end) that contain any pixel darker than `ink`."""
    rows = (gray < ink).any(axis=1)
    bands, i = [], 0
    while i < len(rows):
        if rows[i]:
            j = i
            while j < len(rows) and rows[j]:
                j += 1
            bands.append((i, j))
            i = j
        else:
            i += 1
    return bands


def crop_title_and_footer(src: Path, dst: Path, n_footer: int) -> None:
    """Drop the first text band (title) and the last `n_footer` bands, cutting halfway through each gap."""
    im = Image.open(src).convert("RGB")
    bands = text_bands(np.asarray(im.convert("L")))
    if len(bands) < n_footer + 2:
        raise ValueError(f"{src.name}: only {len(bands)} text bands")
    top = (bands[0][1] + bands[1][0]) // 2
    last_kept, first_footer = bands[-n_footer - 1], bands[-n_footer]
    bottom = (last_kept[1] + first_footer[0]) // 2
    im.crop((0, top, im.width, bottom)).save(dst, optimize=True)
    print(f"{dst.name}: rows {top}-{bottom} of {im.height}")


def main() -> int:
    OUT.mkdir(exist_ok=True)
    for name, n_footer in CROPPED.items():
        crop_title_and_footer(REPO / "results" / "figures" / f"{name}.png", OUT / f"{name}.png", n_footer)
    for docx, member, name in FROM_DOCX:
        with zipfile.ZipFile(REPO / docx) as z:
            (OUT / name).write_bytes(z.read(member))
        print(f"{name}: from {Path(docx).name}")
    for src, name in COPIED:
        shutil.copyfile(REPO / src, OUT / name)
        print(f"{name}: copied")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
