"""Checks for inference.py (no pytest, no weight download; uses the GPU when there is one).

    cd Code && python -m tests.test_inference

The key check: the app's numbers match the report's. A dev image scored through inference.py must get the same
p_fake that train.py saved for it in preds.parquet.
"""
from __future__ import annotations

import io
import tempfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

from data.memmap_dataset import ViewDataset
from data.standin import make_standin_store
from inference import load, main
from train import DEFAULT_CONFIG, load_config, train

ATOL = 1e-2 if torch.cuda.is_available() else 1e-5     # bf16 on the GPU keeps about 3 significant digits


def _run(tmp: Path, two_heads: bool = True):
    store = tmp / "store"
    split = make_standin_store(store, n_shards=2, rows_per_shard=60, seed=0)
    cfg = load_config(DEFAULT_CONFIG, ["backbone=resnet18", "pretrained=false", "epochs=1", "batch_size=8",
                                       "eval_batch_size=16", "workers=0", f"two_heads={str(two_heads).lower()}"])
    run_dir = tmp / "runs" / "r"
    train(cfg, split, run_dir, data_root=store, views_root=store, max_steps=2)
    return store, split, run_dir


def test_matches_saved_dev_predictions():
    with tempfile.TemporaryDirectory() as t:
        store, split, run_dir = _run(Path(t))
        det = load(run_dir)
        dev = ViewDataset(split, ["dev"], classes=det.classes, data_root=store, views_root=store)
        saved = pq.read_table(run_dir / "preds.parquet").to_pandas().set_index("row_id")["p_fake"]
        pixels = np.stack([dev[i][0].numpy() for i in range(len(dev))])
        results = det.predict_array(pixels)                                  # a batch of 256 views
        for i, r in enumerate(results):
            assert abs(r["p_fake"] - saved[dev.rows["row_id"].iloc[i]]) < ATOL
        center = pixels[0][16:240, 16:240]                                  # the 224 crop the app displays
        assert abs(det.predict_array(center)["p_fake"] - results[0]["p_fake"]) < ATOL


def test_result_fields_and_threshold():
    with tempfile.TemporaryDirectory() as t:
        _, _, run_dir = _run(Path(t))
        det = load(run_dir)
        r = det.predict(Image.fromarray(np.random.default_rng(0).integers(0, 256, (300, 400, 3), np.uint8)))
        assert set(r) == {"p_fake", "is_fake", "tau", "top", "p_unknown_gen", "p_unknown_real", "run_id"}
        assert 0 <= r["p_fake"] <= 1 and r["is_fake"] == (r["p_fake"] >= r["tau"])
        assert len(r["top"]) == 3 and r["top"][0][1] >= r["top"][1][1] >= r["top"][2][1]
        assert all(name in det.classes for name, _ in r["top"])
        assert r["p_unknown_gen"] is None                                  # synthetic store has no such class


def test_binary_only_run():
    with tempfile.TemporaryDirectory() as t:
        _, _, run_dir = _run(Path(t), two_heads=False)
        r = load(run_dir).predict_array(np.zeros((256, 256, 3), np.uint8))
        assert r["top"] == [] and r["p_unknown_gen"] is None and r["p_unknown_real"] is None


def test_too_small_and_wrong_shape_are_rejected():
    with tempfile.TemporaryDirectory() as t:
        _, _, run_dir = _run(Path(t))
        det = load(run_dir)
        for bad in (np.zeros((100, 100, 3), np.uint8), np.zeros((256, 256), np.uint8)):
            try:
                det.predict_array(bad)
            except ValueError:
                continue
            raise AssertionError(f"shape {bad.shape} must be rejected")


def test_command_line():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        _, _, run_dir = _run(tmp)
        good, small = tmp / "good.png", tmp / "small.jpg"
        Image.fromarray(np.full((512, 512, 3), 128, np.uint8)).save(good)
        buf = io.BytesIO()
        Image.fromarray(np.zeros((64, 64, 3), np.uint8)).save(buf, "JPEG")
        small.write_bytes(buf.getvalue())
        assert main(["--run", str(run_dir), str(good), str(small)]) == 0     # a too-small file is skipped, not fatal


def main_tests() -> int:
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main_tests())
