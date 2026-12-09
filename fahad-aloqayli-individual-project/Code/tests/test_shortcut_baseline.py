"""Checks for analysis/shortcut_baseline.py (E3.1) on small SYNTHETIC index fixtures (no real data, no GPU).

    cd Code && python -m tests.test_shortcut_baseline

Tier 1 runs anywhere. Tier 2 fits the classifier and needs scikit-learn with dev-set early stopping
(fit(..., X_val, y_val); 1.9.0 on the remote): otherwise those tests print SKIPPED, so run the full suite
on the AWS remote before review. Scores on these fixtures check the plumbing, not a finding.
"""
from __future__ import annotations

import io
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from analysis import shortcut_baseline as SB
from common import paths, schemas
from etl.selection import row_hash

LINEAGE = {"sdxl": "sdxl", "flux.1-dev": "flux1", "sd-1.5": "sd12", "tiny-random-sana": "exclude",
           "laion": "real", "pexels": "real"}


def _pool_rows(rng, n_fake_per_model: int, n_real_per_source: int, extra: bool = False) -> dict:
    """Synthetic header rows with a planted shortcut: fakes mostly PNG 1024 px, reals JPEG of varied size."""
    rows = []
    for m in ("sdxl", "flux.1-dev", "sd-1.5"):
        for i in range(n_fake_per_model):
            png = rng.random() < 0.85
            w, h = (1024, 1024) if png else (int(rng.integers(300, 3000)), int(rng.integers(300, 2000)))
            rows.append(dict(label="fake", model=m, prompt_hash=f"{m}-p{i // 3:05d}", fmt="PNG" if png else "JPEG",
                             width=w, height=h, file_bytes=int(w * h * (1.3 if png else 0.3)),
                             jpeg_quality=None if png else int(rng.integers(75, 96)),
                             jpeg_subsampling=None if png else "420", has_exif=False, header_ok=True))
    for s in ("laion", "pexels"):
        for _ in range(n_real_per_source):
            w, h = int(rng.integers(300, 4000)), int(rng.integers(300, 3000))
            rows.append(dict(label="real", model=s, prompt_hash=None, fmt="JPEG", width=w, height=h,
                             file_bytes=int(w * h * rng.uniform(0.15, 0.4)), jpeg_quality=int(rng.integers(70, 96)),
                             jpeg_subsampling=str(rng.choice(["420", "444"])), has_exif=bool(rng.random() < 0.4),
                             header_ok=True))
    if extra:  # rows load_pool must drop: the never-use lineage and unreadable headers
        rows += [dict(label="fake", model="tiny-random-sana", prompt_hash=f"sana-{i}", fmt="JPEG", width=1024,
                      height=1024, file_bytes=50_000, jpeg_quality=95, jpeg_subsampling="420", has_exif=False,
                      header_ok=True) for i in range(40)]
        rows += [dict(label="real", model="laion", prompt_hash=None, fmt=None, width=-1, height=-1, file_bytes=10,
                      jpeg_quality=None, jpeg_subsampling=None, has_exif=False, header_ok=False) for _ in range(15)]
    return rows


def _write_pool(root: Path, pool: str, rows: list[dict]) -> None:
    n = len(rows)
    cols = {f.name: [None] * n for f in schemas.INDEX_SCHEMA}
    for k in rows[0]:
        cols[k] = [r[k] for r in rows]
    cols["row_id"] = [f"{pool}-{i:06d}" for i in range(n)]
    cols["pool"] = [pool] * n
    cols["lineage"] = [LINEAGE[r["model"]] for r in rows]
    cols["has_icc"] = [False] * n
    table = pa.table(cols, schema=schemas.INDEX_SCHEMA)
    schemas.validate(table, schemas.INDEX_SCHEMA)
    path = paths.index_path(pool, "synthetic-00000", root=root)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def _fixture(root: Path) -> Path:
    """core_train, core_validation, core_test and a fake-only supplement_t2i. reddit_test is absent."""
    rng = np.random.default_rng(0)
    _write_pool(root, "core_train", _pool_rows(rng, 600, 900, extra=True))
    _write_pool(root, "core_validation", _pool_rows(rng, 100, 150))
    _write_pool(root, "core_test", _pool_rows(rng, 80, 120))
    _write_pool(root, "supplement_t2i", [r for r in _pool_rows(rng, 40, 0)])
    return root


def _png(w: int, h: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (120, 30, 200)).save(buf, format="PNG")
    return buf.getvalue()


def _jpeg(w: int, h: int, q: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (120, 30, 200)).save(buf, format="JPEG", quality=q)
    return buf.getvalue()


def _raises(fn, exc=Exception) -> str:
    try:
        fn()
    except exc as e:
        return str(e)
    raise AssertionError(f"expected {exc.__name__}")


# Tier 1: any scikit-learn version

def test_feature_columns_and_encoding():
    df = pd.DataFrame([
        dict(fmt="PNG", width=1024, height=768, file_bytes=1024 * 768, jpeg_quality=None, jpeg_subsampling=None,
             has_exif=False, has_icc=True, model="sdxl", lineage="sdxl", row_id="a"),
        dict(fmt="BMP", width=300, height=200, file_bytes=6000, jpeg_quality=None, jpeg_subsampling="411",
             has_exif=None, has_icc=False, model="laion", lineage="real", row_id="b"),
    ])
    X = SB.build_features(df)
    assert list(X.columns) == SB.FEATURES and len(SB.FEATURES) == 12
    assert all(X.dtypes == np.float32)
    leaks = {"row_id", "model", "lineage", "bucket", "prompt_hash", "label", "pool", "shard"}
    assert not leaks & set(X.columns)
    assert X.loc[0, "fmt"] == SB.CATEGORIES["fmt"].index("PNG") and X.loc[1, "fmt"] == 3      # BMP -> other
    assert X.loc[1, "jpeg_subsampling"] == 3                                                 # unknown -> none
    assert math.isnan(X.loc[0, "jpeg_quality"])
    assert X.loc[0, "w_mod64"] == 0 and X.loc[0, "h_mod64"] == 0 and X.loc[1, "w_mod64"] == 300 % 64
    assert math.isclose(X.loc[0, "megapixels"], 1024 * 768 / 1e6, rel_tol=1e-6)
    assert math.isclose(X.loc[0, "bytes_per_pixel"], 1.0, rel_tol=1e-6)
    assert X.loc[0, "has_icc"] == 1 and X.loc[1, "has_exif"] == 0


def test_features_from_bytes():
    png = SB.features_from_bytes(_png(320, 256)).iloc[0]
    assert png["fmt"] == SB.CATEGORIES["fmt"].index("PNG") and png["width"] == 320 and png["w_mod64"] == 0
    assert math.isnan(png["jpeg_quality"])
    jpg = SB.features_from_bytes(_jpeg(300, 200, 80)).iloc[0]
    assert jpg["fmt"] == SB.CATEGORIES["fmt"].index("JPEG") and abs(jpg["jpeg_quality"] - 80) <= 2
    assert jpg["jpeg_subsampling"] == SB.CATEGORIES["jpeg_subsampling"].index("420")
    assert "unreadable" in _raises(lambda: SB.features_from_bytes(b"not an image"), ValueError)


def test_load_pool_exclusions_and_missing_pool():
    with tempfile.TemporaryDirectory() as tmp:
        root = _fixture(Path(tmp))
        df, counts = SB.load_pool("core_train", root)
        assert counts["unreadable"] == 15 and counts["never_use"] == 40
        assert counts["used"] == len(df) == 3 * 600 + 2 * 900
        assert "exclude" not in set(df["lineage"]) and df["header_ok"].all()
        assert set(df["y"]) == {0, 1}
        missing, c = SB.load_pool("reddit_test", root)
        assert missing is None and c["status"].startswith("incomplete")


def test_dev_mask():
    with tempfile.TemporaryDirectory() as tmp:
        df, _ = SB.load_pool("core_train", _fixture(Path(tmp)))
        dev = SB.dev_mask(df)
        assert (dev == SB.dev_mask(df)).all()                                          # deterministic
        fakes = df[df["y"] == 1].assign(dev=dev[df["y"] == 1])
        assert (fakes.groupby("prompt_hash")["dev"].nunique() == 1).all()             # prompts never split
        reals = df[df["y"] == 0]
        expect = np.array([row_hash(r) < SB.DEV_FRAC for r in reals["row_id"]])
        assert (dev[df["y"] == 0] == expect).all()                                     # reals: row_id fallback
        assert dev[df["y"] == 1].any() and dev[df["y"] == 0].any()
    big = pd.DataFrame({"row_id": [f"r{i}" for i in range(40_000)], "prompt_hash": None})
    assert 0.04 < SB.dev_mask(big).mean() < 0.06


def test_single_feature_rules():
    rng = np.random.default_rng(1)
    n = 4000
    y = np.r_[np.ones(n // 2, np.int8), np.zeros(n // 2, np.int8)]
    X = rng.normal(size=(n, 12)).astype(np.float32)
    col = {f: SB.FEATURES.index(f) for f in SB.FEATURES}
    X[:, col["jpeg_subsampling"]] = rng.integers(0, 4, n)                             # valid category codes
    X[:, col["has_exif"]], X[:, col["has_icc"]] = rng.integers(0, 2, n), rng.integers(0, 2, n)
    X[:, col["megapixels"]] = np.where(y == 1, rng.uniform(0.9, 1.1, n), rng.uniform(1.5, 20, n))
    X[:, col["fmt"]] = np.where((y == 1) & (rng.random(n) < 0.8), 1, 0)               # PNG for most fakes
    X[:, col["jpeg_quality"]] = np.where((y == 1) & (rng.random(n) < 0.7), np.nan, 85)
    mp = SB.fit_rule(X[:, col["megapixels"]], y, "megapixels")
    assert mp["direction"] == "<=" and 1.0 <= mp["threshold"] < 2.0
    assert SB.balanced_accuracy(y, SB.apply_rule(mp, X)) > 0.99
    q = SB.fit_rule(X[:, col["jpeg_quality"]], y, "jpeg_quality")
    assert q["nan_label"] == 1 and "missing: fake" in SB.rule_text(q)
    fmt = SB.fit_rule(X[:, col["fmt"]], y, "fmt")
    assert fmt["fake_values"] == [1.0] and "PNG" in SB.rule_text(fmt)
    table = SB.single_feature_table(X[::2], y[::2], X[1::2], y[1::2], {"dev": (X[1::2], y[1::2])})
    assert len(table) == 12 and table["best"].sum() == 1
    assert table.loc[table["best"], "feature"].item() == "megapixels"


def test_youden_and_incomplete_rows():
    assert math.isclose(SB.youden_tau([0, 0, 1, 1], [0.1, 0.2, 0.7, 0.9]), 0.7)
    row = SB.evaluate_set("supplement_t2i", [1, 1, 1], [0.9, 0.8, 0.7], 0.5, n_boot=10)
    assert row["status"] == "incomplete: no reals" and math.isnan(row["auroc"])
    assert SB.incomplete_row("reddit_test", "incomplete: pool not found")["status"].startswith("incomplete")


class _NoEmptyModel:
    """Stand-in model that fails if asked to score an empty array."""
    def predict_proba(self, X):
        assert len(X) > 0, "predict_proba called on an empty array"
        return np.tile([0.5, 0.5], (len(X), 1))


def test_empty_or_missing_eval_pool_is_incomplete():
    with tempfile.TemporaryDirectory() as tmp:
        rows = _pool_rows(np.random.default_rng(2), 0, 0, extra=True)  # only never-use and unreadable rows
        _write_pool(Path(tmp), "supplement_edit", rows)
        row, rule_set = SB.evaluate_pool("supplement_edit", tmp, _NoEmptyModel(), 0.5, n_boot=10)
        assert row["status"] == "incomplete: no usable rows after filtering" and rule_set is None
        assert row["n_fake"] == row["n_real"] == 0 and math.isnan(row["auroc"])
        row, rule_set = SB.evaluate_pool("reddit_test", tmp, _NoEmptyModel(), 0.5)
        assert row["status"] == "incomplete: pool not found" and rule_set is None


def test_requires_dev_early_stopping():
    if SB.supports_dev_early_stopping():
        SB.require_dev_early_stopping()
    else:
        assert "AWS" in _raises(SB.require_dev_early_stopping, RuntimeError)
        assert "AWS" in _raises(lambda: SB.main(["--data-root", "/nonexistent"]), RuntimeError)


# Tier 2: needs fit(..., X_val, y_val)

def _fit_fixture(tmp: str):
    df, _ = SB.load_pool("core_train", _fixture(Path(tmp)))
    X, y, dev = SB.build_features(df).to_numpy(), df["y"].to_numpy(), SB.dev_mask(df)
    return SB.fit_model(X[~dev], y[~dev], X[dev], y[dev]), X[dev], y[dev]


def test_fit_with_dev_early_stopping():
    with tempfile.TemporaryDirectory() as tmp:
        model, X_dev, y_dev = _fit_fixture(tmp)
        assert model.n_iter_ <= SB.MAX_ITER and len(model.validation_score_) == model.n_iter_ + 1
        tau = SB.youden_tau(y_dev, SB.p_fake(model, X_dev))
        assert 0.0 <= tau <= 1.0


def test_save_load_roundtrip():
    with tempfile.TemporaryDirectory() as tmp:
        model, X_dev, _ = _fit_fixture(tmp)
        d = SB.save_model(model, {"features": SB.FEATURES, "categories": SB.CATEGORIES, "tau": 0.5}, Path(tmp) / "m")
        loaded, meta = SB.load_model(d)
        assert np.array_equal(SB.p_fake(model, X_dev), SB.p_fake(loaded, X_dev)) and meta["tau"] == 0.5
        meta["features"] = SB.FEATURES[::-1]
        (d / "meta.json").write_text(json.dumps(meta))
        assert "different feature" in _raises(lambda: SB.load_model(d), ValueError)


def test_end_to_end_cli():
    with tempfile.TemporaryDirectory() as tmp:
        root, results, model_dir = _fixture(Path(tmp)), Path(tmp) / "results", Path(tmp) / "model"
        SB.main(["--data-root", str(root), "--results-dir", str(results), "--model-dir", str(model_dir),
                 "--n-boot", "50"])
        m = pd.read_csv(results / "metadata_metrics.csv").set_index("set")
        assert list(m.index) == ["dev", *SB.EVAL_POOLS]
        assert (m.loc[["dev", "core_validation", "core_test"], "status"] == "ok").all()
        assert m.loc["reddit_test", "status"] == "incomplete: pool not found"
        assert m.loc["supplement_edit", "status"] == "incomplete: pool not found"
        assert m.loc["supplement_t2i", "status"] == "incomplete: no reals"
        assert (m.loc["core_test", "n_fake"] == m.loc["core_test", "n_real"])          # class-balanced
        assert m.loc["core_test", "auroc"] > 0.8                                        # planted shortcut found
        imp = pd.read_csv(results / "metadata_importance.csv")
        assert sorted(imp["feature"]) == sorted(SB.FEATURES)
        rules = pd.read_csv(results / "metadata_single_feature.csv")
        assert len(rules) == 12 and rules["best"].sum() == 1 and "core_test_balanced_acc" in rules
        model, meta = SB.load_model(model_dir)
        assert meta["n_iter"] == model.n_iter_ and meta["excluded_lineages"] == ["exclude", "unmapped"]


# Evaluation only (runs on any scikit-learn: the test classifier is fitted without X_val)

def _eval_fixture(tmp: Path):
    """Synthetic store + a saved classifier (plain fit, not the E3.1 method) + a baseline split whose test rows are a
    subset of the pools, plus one row id missing from the index. Returns (root, model_dir, split rows)."""
    import sklearn
    from sklearn.ensemble import HistGradientBoostingClassifier

    root = _fixture(tmp)
    df, _ = SB.load_pool("core_train", root)
    dev = SB.dev_mask(df)
    X, y = SB.build_features(df).to_numpy(), df["y"].to_numpy()
    model = HistGradientBoostingClassifier(max_iter=20, categorical_features=SB.CATEGORICAL, random_state=0)
    model.fit(X[~dev], y[~dev])
    meta = {"features": SB.FEATURES, "categories": SB.CATEGORIES, "tau": 0.5, "sklearn": sklearn.__version__,
            "n_train": int((~dev).sum()), "n_dev": int(dev.sum()), "n_iter": int(model.n_iter_)}
    model_dir = SB.save_model(model, meta, tmp / "model")
    parts = []
    for pool, step in (("core_validation", 2), ("core_test", 1), ("supplement_t2i", 1)):
        ids = pq.read_table(paths.index_path(pool, "synthetic-00000", root=root), columns=["row_id"]).column("row_id")
        ids = ids.to_pylist()[::step]
        parts.append(pd.DataFrame({"row_id": ids, "pool": pool, "role": f"test:{pool}"}))
    parts.append(pd.DataFrame({"row_id": ["core_validation-999999"], "pool": "core_validation",
                               "role": "test:core_validation"}))                       # not in the index
    parts.append(pd.DataFrame({"row_id": df["row_id"][:50], "pool": "core_train", "role": "train"}))
    split = pd.concat(parts, ignore_index=True).assign(attr_class="x", bce_mask=True)
    path = root / "splits" / "baseline" / "all_families.parquet"
    path.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pandas(split, schema=schemas.SPLIT_SCHEMA, preserve_index=False), path)
    return root, model_dir, split


def _hashes(model_dir: Path) -> dict:
    from analysis import metrics as M
    return {f: M.sha256(model_dir / f) for f in ("model.joblib", "meta.json")}


def test_evaluate_only_scores_the_split_rows_and_keeps_the_model():
    from analysis import metrics as M
    with tempfile.TemporaryDirectory() as tmp:
        root, model_dir, split = _eval_fixture(Path(tmp))
        before = _hashes(model_dir)
        SB.main(["--evaluate-only", "--data-root", str(root), "--model-dir", str(model_dir), "--n-boot", "20"])
        assert _hashes(model_dir) == before                                         # classifier never written
        out = root / "analysis" / "metadata"                                        # default: outside git and model
        assert not (paths.RESULTS_DIR / "metadata_eval_source.json").exists()
        m = pd.read_csv(out / "metadata_metrics.csv").set_index("set")
        assert list(m.index) == ["dev", *SB.EVAL_POOLS]
        assert m.loc["core_test", "status"] == "ok" and m.loc["core_test", "n_fake"] == m.loc["core_test", "n_real"]
        assert "1 split rows missing" in m.loc["core_validation", "status"]
        want = split[split["role"] == "test:core_validation"]
        src = json.loads((out / "metadata_eval_source.json").read_text())
        cov = {c["set"]: c for c in src["test_rows"]}
        assert cov["core_validation"]["split_rows"] == len(want) and cov["core_validation"]["found"] == len(want) - 1
        assert m.loc["reddit_test", "status"] == "incomplete: set not in the split"
        t2i = m.loc["supplement_t2i"]
        assert t2i["status"].startswith("fake-only") and math.isnan(t2i["auroc"]) and 0 <= t2i["tpr_at_tau"] <= 1
        assert src["mode"] == "evaluate-only" and src["tau"] == 0.5 and not src["rebuilt_differs"]
        lin = pd.read_csv(out / "metadata_per_lineage.csv")
        gen = pd.read_csv(out / "metadata_per_generator.csv")
        assert set(lin["set"]) == {"core_validation", "core_test", "supplement_t2i"} and len(gen) >= len(lin)
        scored = pd.read_parquet(out / "metadata_preds.parquet")                   # the exact rows scored
        assert set(scored.loc[scored["set"] == "core_validation", "row_id"]) == set(want["row_id"][:-1])
        assert not scored["row_id"].duplicated().any() and set(scored["set"]) == set(lin["set"])
        assert len(pd.read_csv(out / "metadata_importance.csv")) == 12
        rules = pd.read_csv(out / "metadata_single_feature.csv")
        assert rules["best"].sum() == 1 and "core_test_balanced_acc" in rules
        assert src["outputs_sha256"]["metadata_preds.parquet"] == M.sha256(out / "metadata_preds.parquet")
        assert src["n_scored_rows"] == len(scored)

        # a later evaluation that scores nothing must not leave the earlier rows and tables looking current
        SB.main(["--evaluate-only", "--data-root", str(root), "--model-dir", str(model_dir), "--n-boot", "20",
                 "--eval-pools", "reddit_test"])
        assert not (out / "metadata_preds.parquet").exists() and not (out / "metadata_per_lineage.csv").exists()
        src = json.loads((out / "metadata_eval_source.json").read_text())
        assert src["n_scored_rows"] == 0 and "metadata_preds.parquet" not in src["outputs_sha256"]
        try:                                                                       # fails after scoring
            SB.main(["--evaluate-only", "--data-root", str(root), "--model-dir", str(model_dir), "--n-boot", "20",
                     "--train-pool", "no_such_pool"])
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("a missing training pool must fail")
        assert not (out / "metadata_eval_source.json").exists()                    # nothing looks finished


def test_evaluate_only_pairs_the_same_images_as_the_cnn():
    from analysis import metrics as M
    with tempfile.TemporaryDirectory() as tmp:
        root, model_dir, split = _eval_fixture(Path(tmp))
        SB.main(["--evaluate-only", "--data-root", str(root), "--model-dir", str(model_dir), "--n-boot", "20"])
        meta_lin = pd.read_csv(root / "analysis" / "metadata" / "metadata_per_lineage.csv")
        # a CNN run scored on the same split rows, analysed with the same analysis.metrics code
        test = split[split["role"].str.startswith("test:")]
        cnn = test.drop(columns="pool").merge(M.read_index(root, row_ids=test["row_id"].tolist()), on="row_id")
        cnn["set"] = cnn["role"].str[len("test:"):]
        cnn["label"] = (cnn["label"] == "fake").astype(int)
        cnn["p_fake"] = np.random.default_rng(1).random(len(cnn))          # any scores: only the sampling is compared
        cnn_lin = M.evaluate_groups(cnn, 0.5, by="lineage", n_boot=20)
        key = ["set", "group", "n_fake", "n_real"]
        a = meta_lin[key].sort_values(key[:2]).reset_index(drop=True)
        b = cnn_lin[key].sort_values(key[:2]).reset_index(drop=True)
        assert a.equals(b)                                                          # identical balanced samples


def test_evaluate_only_refuses_other_sklearn_and_model_dir_output():
    with tempfile.TemporaryDirectory() as tmp:
        root, model_dir, _ = _eval_fixture(Path(tmp))
        before = _hashes(model_dir)
        args = ["--evaluate-only", "--data-root", str(root), "--model-dir", str(model_dir), "--n-boot", "20"]
        assert "model folder" in _raises(lambda: SB.main([*args, "--results-dir", str(model_dir)]), ValueError)
        assert _hashes(model_dir) == before                                         # never writes into the model
        meta = json.loads((model_dir / "meta.json").read_text())
        meta["sklearn"] = "0.0.0"
        (model_dir / "meta.json").write_text(json.dumps(meta))
        assert "0.0.0" in _raises(lambda: SB.main(args), RuntimeError)
        assert _hashes(model_dir)["model.joblib"] == before["model.joblib"]
        assert not (root / "analysis" / "metadata").exists()                        # nothing written


def test_training_mode_still_requires_dev_early_stopping():
    if not SB.supports_dev_early_stopping():
        assert "AWS" in _raises(lambda: SB.main(["--data-root", "/nonexistent"]), RuntimeError)


TIER2 = {"test_fit_with_dev_early_stopping", "test_save_load_roundtrip", "test_end_to_end_cli"}

if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    ran = skipped = 0
    for name, fn in tests:
        if name in TIER2 and not SB.supports_dev_early_stopping():
            print(f"SKIPPED  {name}: needs scikit-learn with fit(X_val, y_val); run on the AWS remote")
            skipped += 1
            continue
        fn()
        ran += 1
        print(f"ok  {name}")
    print(f"{ran} tests passed, {skipped} skipped")
