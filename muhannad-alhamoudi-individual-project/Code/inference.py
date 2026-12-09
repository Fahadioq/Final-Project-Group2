"""Inference API for the app: load(run_dir) -> Detector; Detector.predict(pil_image) -> dict.

    from inference import load
    detector = load("~/of_data/runs/E0_resnet50_s0")     # model.pt + model_card.json
    result = detector.predict(pil_image)                  # any PIL image, any size >= 256 px on the short side
    result["p_fake"], result["is_fake"], result["top"]

    # an image the app has already prepared (uint8 H x W x 3, e.g. the 256 view or the 224 crop it displays)
    result = detector.predict_array(model_input)

    # command line: score image files with a trained run
    python Code/inference.py --run ~/of_data/runs/E0_resnet50_s0 photo1.jpg photo2.png

An image goes through exactly the steps of evaluation, so the app shows the same numbers as the report:
  1. the stored view the run was trained on (model_card.json "view"), built by etl/views.py like the ETL does
     (C: density cap then center 256 crop; R: short side resized to 256; N: native-resolution 256 crop)
  2. center crop to model_card.json "eval_crop" (224), ImageNet normalization (data/gpu_aug.py)
  3. the network, with bf16 on a GPU, as in models/runs.predict
The decision uses the threshold tau fixed on the dev set: fake when p_fake >= tau.

Result keys:
  p_fake          probability the image is AI-generated (0 to 1)
  is_fake         p_fake >= tau
  tau             the run's threshold
  top             [(class, probability), ...] best attribution classes, highest first ([] for a binary-only run)
  p_unknown_gen   probability of "unknown-generator" (None when the run has no such class)
  p_unknown_real  probability of "unknown-real" (None when the run has no such class)
  run_id          which run produced the answer
"""
from __future__ import annotations

import argparse
import io
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data.gpu_aug import GpuAugment
from etl import views
from models.heads import probabilities
from models.runs import UNKNOWN_GEN, UNKNOWN_REAL, load_run

VIEW_BUILDERS = {"C": views.view_c, "R": views.view_r, "N": views.view_n}


class Detector:
    """A trained run, ready to score single images or small batches."""

    def __init__(self, run_dir: Path | str, device: torch.device | str | None = None, top_k: int = 3):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, self.card = load_run(Path(run_dir).expanduser(), self.device)
        self.classes = self.card["classes"]
        self.tau = float(self.card["tau"])
        self.crop = int(self.card["eval_crop"])
        self.view = self.card["view"]
        self.top_k = top_k
        self.aug = GpuAugment(device=self.device, crop=self.crop)

    def prepare(self, image: Image.Image) -> np.ndarray:
        """PIL image -> the uint8 256 x 256 x 3 view the run was trained on (raises ValueError if too small)."""
        if image.mode != "RGB":                 # decode like the ETL: 16-bit is scaled down, alpha is dropped
            buf = io.BytesIO()
            try:
                image.save(buf, format="PNG")   # lossless, so load_rgb sees the same pixels
                image = views.load_rgb(buf.getvalue())
            except (OSError, ValueError, KeyError):
                image = image.convert("RGB")    # modes PNG can't store, e.g. CMYK
        return VIEW_BUILDERS[self.view](image)

    def predict(self, image: Image.Image) -> dict:
        """Score one PIL image."""
        return self.predict_array(self.prepare(image))

    def predict_array(self, pixels) -> dict | list[dict]:
        """Score uint8 pixels: one image [H, W, 3] -> dict, or a batch [N, H, W, 3] -> list of dicts.

        H and W must be at least the evaluation crop (224); larger images are center-cropped to it.
        """
        x = torch.from_numpy(np.array(pixels, dtype=np.uint8))       # a copy: arrays from Pillow are read-only
        single = x.ndim == 3
        if single:
            x = x.unsqueeze(0)
        if x.ndim != 4 or x.shape[-1] != 3:
            raise ValueError(f"expected uint8 pixels shaped [H, W, 3] or [N, H, W, 3], got {tuple(x.shape)}")
        if min(x.shape[1], x.shape[2]) < self.crop:
            raise ValueError(f"image is {x.shape[2]}x{x.shape[1]} px; at least {self.crop}x{self.crop} is needed")
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                             enabled=self.device.type == "cuda"):
            probs = probabilities(self.model(self.aug.eval(x)))
        results = [self._result(probs, i) for i in range(x.shape[0])]
        return results[0] if single else results

    def _result(self, probs: dict[str, torch.Tensor], i: int) -> dict:
        p_fake = float(probs["p_fake"][i])
        attr = probs["attr_probs"][i].cpu().numpy() if "attr_probs" in probs else np.zeros(0)

        def class_prob(name: str) -> float | None:
            return float(attr[self.classes.index(name)]) if name in self.classes else None

        order = np.argsort(-attr)[: self.top_k]
        return {
            "p_fake": p_fake,
            "is_fake": p_fake >= self.tau,
            "tau": self.tau,
            "top": [(self.classes[j], float(attr[j])) for j in order],
            "p_unknown_gen": class_prob(UNKNOWN_GEN),
            "p_unknown_real": class_prob(UNKNOWN_REAL),
            "run_id": self.card["run_id"],
        }


def load(run_dir: Path | str, device: torch.device | str | None = None) -> Detector:
    """Load a trained run directory (written by train.py) for inference."""
    return Detector(run_dir, device)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run directory written by train.py")
    ap.add_argument("images", nargs="+", help="image files to score")
    ap.add_argument("--device", help="cuda or cpu (default: cuda when available)")
    args = ap.parse_args(argv)

    detector = load(args.run, args.device)
    print(f"run {detector.card['run_id']} ({detector.card['backbone']}), tau {detector.tau:.3f}, {detector.device}")
    for path in args.images:
        try:
            r = detector.predict(views.load_rgb(Path(path).read_bytes()))
        except ValueError as e:
            print(f"{path}: skipped ({e})")
            continue
        top = ", ".join(f"{name} {p:.2f}" for name, p in r["top"])
        print(f"{path}: {'FAKE' if r['is_fake'] else 'REAL'} (p_fake {r['p_fake']:.3f})"
              + (f" | most likely source: {top}" if top else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
