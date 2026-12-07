"""Tests for the Streamlit app (no pytest, no real data, no GPU).

    cd Code && python -m tests.test_app

Every page runs through streamlit.testing.v1.AppTest against small temporary fixtures that follow common.schemas:
MOCK runs (no checkpoint), and two tiny runs trained here on the synthetic stand-in store (data.standin) with
the real train.py, one per backbone (resnet50 and convnext_tiny, random weights, 2 steps), so the live
predictions go through the real Code/inference.py. Their numbers mean nothing; only the plumbing is checked.
"""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import sklearn
import yaml
from PIL import Image
from streamlit.testing.v1 import AppTest

from analysis import shortcut_baseline as SB
from common import paths, schemas

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))
import app_utils as U  # noqa: E402

PAGES = {"detect": "pages/1_Detect.py", "shortcut": "pages/2_Shortcut_lens.py",
         "stress": "pages/3_Stress_test.py", "results": "pages/4_Results.py"}
RNG = np.random.default_rng(0)


def _png(w: int, h: int) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(RNG.integers(0, 256, (h, w, 3), dtype=np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def _write_fixture(root: Path) -> Path:
    """Two MOCK runs under <root>/runs (root plays OF_DATA): one with analysis CSVs, one without.
    Returns the runs folder."""
    classes = ["sdxl", "unknown-generator", "laion", "unknown-real"]
    for name, with_analysis in (("MOCK-fixture-s0", True), ("MOCK-noanalysis-s0", False)):
        run = root / "runs" / name
        run.mkdir(parents=True)
        card = {"run_id": name, "backbone": "resnet50", "classes": classes, "tau": 0.5,
                "view": "C", "eval_crop": 224, "mock": True}
        (run / "model_card.json").write_text(json.dumps(card))
        (run / "metrics.json").write_text(json.dumps({"run_id": name, "dev_auroc": 0.9, "tau": 0.5, "mock": True}))
        (run / "config.yaml").write_text(yaml.safe_dump({"mock": True}))
        attr = [[0.25] * 4, [0.25] * 4]
        preds = pa.table({"row_id": ["a", "b"], "set": ["core_test"] * 2, "label": np.array([1, 0], np.int8),
                          "p_fake": np.array([0.8, 0.2], np.float32), "attr_probs": attr,
                          "p_unknown_gen": np.array([0.25, 0.25], np.float32),
                          "p_unknown_real": np.array([0.25, 0.25], np.float32)}, schema=schemas.PREDS_SCHEMA)
        schemas.validate(preds, schemas.PREDS_SCHEMA)
        pq.write_table(preds, run / "preds.parquet")
        if with_analysis:                                   # where analysis.metrics writes: <root>/analysis/<run>
            out = root / "analysis" / name
            out.mkdir(parents=True)
            for by, groups in (("generator", ["sdxl", "flux.1-dev"]), ("lineage", ["sdxl", "flux1"])):
                rows = [{"run_id": name, "mock": True, "set": "core_test", "group_by": by, "group": g,
                         "n_fake": 100, "n_real": 100, "fakes_dropped": 0, "small": False,
                         **{m: v for m in ("f1", "auroc", "tpr_at_5fpr", "balanced_acc", "oracle_f1")},
                         **{f"{m}_{e}": v for m in ("f1", "auroc", "tpr_at_5fpr", "balanced_acc", "oracle_f1")
                            for e in ("lo", "hi")}}
                        for g, v in zip(groups, (0.9, 0.6))]
                pd.DataFrame(rows).to_csv(out / f"per_{by}.csv", index=False)
            from analysis import metrics as M
            (out / "source.json").write_text(json.dumps(M.inputs_of(run)))
    return root / "runs"


def _app(page: str | None, runs_root: Path, **state) -> AppTest:
    """Run one page with OF_DATA set to the parent of runs_root, as common.paths expects."""
    os.environ["OF_DATA"] = str(runs_root.parent)
    os.environ.pop("OF_RUN_DIR", None)
    at = AppTest.from_file(str(APP / (PAGES[page] if page else "Home.py")), default_timeout=60)
    for k, v in state.items():
        at.session_state[k] = v
    at.run()
    assert not at.exception, at.exception
    return at


def _texts(elements) -> str:
    return " ".join(str(e.value) for e in elements)


def test_list_runs_and_mock():
    with tempfile.TemporaryDirectory() as tmp:
        runs = _write_fixture(Path(tmp))
        found = U.list_runs(runs)
        assert [r.name for r in found] == ["MOCK-fixture-s0", "MOCK-noanalysis-s0"]
        assert all(U.is_mock(r) for r in found)
        assert U.list_runs(Path(tmp) / "missing") == []


def test_preprocessing_reuses_the_pipeline():
    from etl import views
    img = Image.open(io.BytesIO(_png(900, 700))).convert("RGB")
    with tempfile.TemporaryDirectory() as tmp:
        run = _write_fixture(Path(tmp)) / "MOCK-fixture-s0"
        view = U.model_view(run, img)
        assert view.shape == (256, 256, 3) and np.array_equal(view, views.view_c(img))
        assert U.center(view, 224).shape == (224, 224, 3)
        assert np.array_equal(views.view_c(U.downscale(img, 0.6)), views.view_c_scaled(img, 0.6))   # same recipe
        assert U.downscale(img, 1.0) is img
        try:
            U.model_view(run, Image.open(io.BytesIO(_png(100, 100))))
        except ValueError:
            pass
        else:
            raise AssertionError("an image smaller than the view must be refused")
    crop = U.center(view, 224)
    assert U.jpeg_eval(crop, 50).shape == crop.shape and not np.array_equal(U.jpeg_eval(crop, 50), crop)


def test_load_detector_reasons_never_predict():
    with tempfile.TemporaryDirectory() as tmp:
        run = _write_fixture(Path(tmp)) / "MOCK-fixture-s0"
        assert U.load_detector(None) == (None, "No run selected.")
        det, why = U.load_detector(run)
        assert det is None and "no checkpoint" in why and "mock" in why
        (run / "model.pt").write_bytes(b"placeholder")
        det, why = U.load_detector(run)                                   # mock, not queue-confirmed: never loaded
        assert det is None and "not a finished, queue-confirmed run" in why
    root = _trained_root()
    os.environ["OF_DATA"] = str(root)
    busy = root / "runs" / "leave_one_out_without_flux2_resnet50_s0"
    det, why = U.load_detector(busy)                                       # still training: its checkpoint is not read
    assert det is None and "not a finished, queue-confirmed run (in progress)" in why
    broken = root / "runs" / "single_family_sdxl_resnet50_s0"
    det, why = U.load_detector(broken)                                     # the real inference.py, broken file
    assert det is None and "Could not load run single_family_sdxl_resnet50_s0" in why
    det, why = _with_inference(types.ModuleType("inference"), lambda: U.load_detector(broken))
    assert det is None and "not merged" in why
    det, why = _with_inference(None, lambda: U.load_detector(broken))      # dependency missing: import fails
    assert det is None and "could not be imported" in why


def test_home():
    with tempfile.TemporaryDirectory() as tmp:
        at = _app(None, _write_fixture(Path(tmp)))
        assert "MOCK" in _texts(at.warning)
        empty = Path(tmp) / "empty" / "runs"
        empty.mkdir(parents=True)
        _app(None, empty)  # no runs: must still render


def test_pages_without_image():
    with tempfile.TemporaryDirectory() as tmp:
        runs = _write_fixture(Path(tmp))
        for page in ("detect", "shortcut", "stress"):
            assert "Upload" in _texts(_app(page, runs).info), page


def test_pages_with_shared_image():
    with tempfile.TemporaryDirectory() as tmp:
        runs = _write_fixture(Path(tmp))
        state = {"image_bytes": _png(600, 400), "image_name": "test.png"}
        for page in ("detect", "stress"):
            at = _app(page, runs, **state)
            assert "no checkpoint" in _texts(at.warning), page          # the reason, and no prediction
            assert not [m for m in at.metric if m.label == "P(fake)"], page
        assert len(_app("shortcut", runs, **state).dataframe) >= 1


def test_detect_rejects_small_image():
    with tempfile.TemporaryDirectory() as tmp:
        at = _app("detect", _write_fixture(Path(tmp)), image_bytes=_png(100, 100))
        assert "cannot be scored" in _texts(at.error)


def _results(runs: Path, source: str, **state) -> AppTest:
    at = _app("results", runs, **state)
    at.radio[0].set_value(source).run()
    assert not at.exception, at.exception
    return at


def test_results_page():
    with tempfile.TemporaryDirectory() as tmp:
        runs = _write_fixture(Path(tmp))
        at = _results(runs, "Selected run", run_name="MOCK-fixture-s0")
        assert "MOCK" in _texts(at.warning) and len(at.dataframe) == 1
        at = _results(runs, "Selected run", run_name="MOCK-noanalysis-s0")
        assert "No per_generator.csv" in _texts(at.info)
        preds = runs / "MOCK-fixture-s0" / "preds.parquet"                 # predictions changed after the metrics
        pq.write_table(pq.read_table(preds).slice(0, 1), preds)
        at = _results(runs, "Selected run", run_name="MOCK-fixture-s0")
        assert "older predictions" in _texts(at.error) and not at.dataframe


def test_run_paths_follow_common_paths():
    with tempfile.TemporaryDirectory() as tmp:
        runs = _write_fixture(Path(tmp))
        os.environ["OF_DATA"] = tmp
        os.environ.pop("OF_RUN_DIR", None)
        assert U.runs_root() == Path(tmp) / "runs" and len(U.list_runs()) == 2
        os.environ["OF_RUN_DIR"] = str(runs / "MOCK-noanalysis-s0")  # PLAN section 13: one run
        try:
            assert [r.name for r in U.list_runs()] == ["MOCK-noanalysis-s0"]
        finally:
            os.environ.pop("OF_RUN_DIR")


def test_clear_image_resets_uploader():
    with tempfile.TemporaryDirectory() as tmp:
        at = _app("detect", _write_fixture(Path(tmp)), image_bytes=_png(600, 400), image_name="a.png")
        at.button(key="clear_detect").click().run()
        assert not at.exception, at.exception
        assert "image_bytes" not in at.session_state
        assert at.session_state["upload_gen"] == 1  # every uploader gets a new, empty key
        assert "Upload" in _texts(at.info)


def test_read_and_check_csv():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "empty.csv").write_text("")
        (d / "binary.csv").write_bytes(b"\xff\xfe\x00garbage\x00\xff")
        (d / "missing.csv").write_text("set,group\ncore_test,sdxl\n")
        (d / "bad_values.csv").write_text("set,group,n_fake,n_real,small,auroc,auroc_lo,auroc_hi\n"
                                          "core_test,sdxl,100,100,False,oops,0.8,0.9\n")
        assert U.read_csv_safely(d / "empty.csv")[1] is not None
        df, err = U.read_csv_safely(d / "binary.csv")
        assert err is not None or U.check_metrics_table(df, "binary.csv")[1] is not None
        df, _ = U.read_csv_safely(d / "missing.csv")
        assert "missing columns" in U.check_metrics_table(df, "missing.csv")[1]
        df, _ = U.read_csv_safely(d / "bad_values.csv")
        ok, err = U.check_metrics_table(df, "bad_values.csv")
        assert err is None and pd.isna(ok["auroc"].iloc[0]) and not ok["small"].iloc[0]


def test_results_page_malformed_csv():
    with tempfile.TemporaryDirectory() as tmp:
        runs = _write_fixture(Path(tmp))
        run = runs / "MOCK-fixture-s0"
        out = Path(tmp) / "analysis" / "MOCK-fixture-s0"
        (out / "per_generator.csv").write_text("set,group\ncore_test,sdxl\n")
        from analysis import metrics as M
        assert M.analysis_current(run)                                      # still current: the CSV itself is bad
        at = _results(runs, "Selected run", run_name="MOCK-fixture-s0")
        assert "missing columns" in _texts(at.error)


def _results_source(runs: Path, results_dir: Path) -> AppTest:
    """Results page on the 'Repository results/' source, with results/ redirected to results_dir."""
    old = paths.RESULTS_DIR
    paths.RESULTS_DIR = results_dir  # the page reads common.paths at run time
    try:
        return _results(runs, "Repository results/")
    finally:
        paths.RESULTS_DIR = old


def test_repository_results_rejects_mock():
    with tempfile.TemporaryDirectory() as tmp:
        runs = _write_fixture(Path(tmp))
        results = Path(tmp) / "results"
        results.mkdir()
        mock_csv = Path(tmp) / "analysis" / "MOCK-fixture-s0" / "per_generator.csv"
        (results / "per_generator.csv").write_text(mock_csv.read_text())
        at = _results_source(runs, results)
        assert "Mock results do not belong" in _texts(at.error)

        real = pd.read_csv(mock_csv).drop(columns="mock")  # same table without mock rows
        real.to_csv(results / "per_generator.csv", index=False)
        at = _results_source(runs, results)
        assert not at.error and len(at.dataframe) == 1


# Shortcut lens: E3.1 metadata verdict and CNN comparison

def _jpeg(w: int, h: int) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(RNG.integers(0, 256, (h, w, 3), dtype=np.uint8)).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _write_metadata_model(root: Path, *, sklearn_version: str | None = None, tau: float = 0.5,
                          garbage: bool = False) -> Path:
    """A tiny classifier for app tests only (plain fit, not the E3.1 method), saved like E3.1 and marked mock."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    rng = np.random.default_rng(3)
    X = rng.normal(size=(200, len(SB.FEATURES))).astype(np.float32)
    model = HistGradientBoostingClassifier(max_iter=10, random_state=0).fit(X, (X[:, 1] > 0).astype(int))
    meta = {"features": SB.FEATURES, "categories": SB.CATEGORIES, "tau": tau, "n_train": 200,
            "train_pool": "synthetic", "sklearn": sklearn_version or sklearn.__version__, "mock": True}
    d = SB.save_model(model, meta, root / "shortcut" / "metadata_hgb")
    if garbage:
        (d / "model.joblib").write_bytes(b"not a pickle")
    return d


class _FixedModel:
    """Stand-in metadata model that returns a fixed probability or raises."""
    def __init__(self, out):
        self.out = out

    def predict_proba(self, X):
        if isinstance(self.out, Exception):
            raise self.out
        return np.array([[1 - self.out, self.out]])


def _stub_inference(p_fake: float, tau: float = 0.5) -> types.ModuleType:
    """Stand-in for the Code/inference.py contract (prepare, predict_array), used only to test validation."""
    class Detector:
        def prepare(self, image):
            return np.zeros((256, 256, 3), np.uint8)

        def predict_array(self, pixels):
            r = {"p_fake": p_fake, "tau": tau, "is_fake": p_fake >= tau, "top": [], "p_unknown_gen": None,
                 "p_unknown_real": None, "run_id": "MOCK-fixture-s0"}
            return [dict(r) for _ in range(len(pixels))] if np.ndim(pixels) == 4 else r

    mod = types.ModuleType("inference")
    mod.load = lambda run_dir, device=None: Detector()
    return mod


def _with_inference(mod, fn):
    old = sys.modules.get("inference")
    sys.modules["inference"] = mod
    U._load_detector_cached.clear()           # a cached detector would bypass the swapped module
    try:
        return fn()
    finally:
        U._load_detector_cached.clear()
        if old is None:
            sys.modules.pop("inference", None)
        else:
            sys.modules["inference"] = old


def test_check_probability():
    assert U.check_probability(0, "x") == 0.0 and U.check_probability("1", "x") == 1.0
    for bad in (float("nan"), float("inf"), -0.1, 1.5, "abc", None, True):
        try:
            U.check_probability(bad, "x")
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad!r}")


def test_metadata_model_loading_errors():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        model, _, err = U.load_metadata_model(root / "nothing")
        assert model is None and "not found" in err
        d = _write_metadata_model(root / "a", sklearn_version="0.0.0-other", garbage=True)
        model, _, err = U.load_metadata_model(d)                 # garbage file: proves it is never unpickled
        assert model is None and "0.0.0-other" in err and sklearn.__version__ in err
        model, _, err = U.load_metadata_model(_write_metadata_model(root / "b", tau=1.5))
        assert model is None and "tau" in err
        model, _, err = U.load_metadata_model(_write_metadata_model(root / "c", garbage=True))
        assert model is None and "Could not load" in err


def test_metadata_verdict_uses_file_bytes():
    with tempfile.TemporaryDirectory() as tmp:
        model, meta, err = U.load_metadata_model(_write_metadata_model(Path(tmp)))
        assert err is None
        for data in (_png(600, 400), _jpeg(640, 480)):
            r, err = U.metadata_verdict(model, meta, data)
            assert err is None and 0 <= r["p_fake"] <= 1 and r["is_fake"] == (r["p_fake"] >= r["tau"])
        assert "failed" in U.metadata_verdict(model, meta, b"not an image")[1]


def test_metadata_prediction_errors():
    for out in (1.7, float("nan"), RuntimeError("boom")):
        r, err = U.metadata_verdict(_FixedModel(out), {"tau": 0.5}, _png(600, 400))
        assert r is None and "Metadata prediction failed" in err
    r, err = U.metadata_verdict(_FixedModel(0.2), {"tau": float("inf")}, _png(600, 400))
    assert r is None and "tau" in err


def test_cnn_verdict_reasons_and_validation():
    with tempfile.TemporaryDirectory() as tmp:
        run = _write_fixture(Path(tmp)) / "MOCK-fixture-s0"
        assert "No run" in U.cnn_verdict(None, b"")[1]
        assert "checkpoint" in U.cnn_verdict(run, _png(600, 400))[1]
        (run / "model.pt").write_bytes(b"placeholder")
        assert "not a finished, queue-confirmed run" in U.cnn_verdict(run, _png(600, 400))[1]
    root = _trained_root()
    os.environ["OF_DATA"] = str(root)
    broken = root / "runs" / "single_family_sdxl_resnet50_s0"
    assert "Could not load run" in U.cnn_verdict(broken, _png(600, 400))[1]
    r, err = _with_inference(_stub_inference(float("nan")), lambda: U.cnn_verdict(broken, _png(600, 400)))
    assert r is None and "CNN prediction failed" in err
    r, err = _with_inference(_stub_inference(0.7), lambda: U.cnn_verdict(broken, _png(600, 400)))
    assert err is None and r["run_id"] == "single_family_sdxl_resnet50_s0" and not r["mock"] and r["is_fake"]


def test_shortcut_page_metadata_verdict():
    with tempfile.TemporaryDirectory() as tmp:
        runs = _write_fixture(Path(tmp))
        _write_metadata_model(Path(tmp))
        at = _app("shortcut", runs, image_bytes=_png(600, 400))
        values = {m.label: m.value for m in at.metric}
        assert values["Metadata verdict"] in ("Real", "Fake") and "Saved threshold tau" in values
        assert "MOCK classifier" in _texts(at.caption)
        assert "no checkpoint" in _texts(at.info)                         # no CNN verdict, none invented


def test_shortcut_page_without_model():
    with tempfile.TemporaryDirectory() as tmp:
        at = _app("shortcut", _write_fixture(Path(tmp)), image_bytes=_png(600, 400))
        assert "not found" in _texts(at.warning) and not at.metric


def test_shortcut_page_cnn_comparison():
    with tempfile.TemporaryDirectory() as tmp:
        runs = _write_fixture(Path(tmp))
        _write_metadata_model(Path(tmp))
        (runs / "MOCK-fixture-s0" / "model.pt").write_bytes(b"placeholder")
        at = _with_inference(_stub_inference(0.9), lambda: _app("shortcut", runs, image_bytes=_png(600, 400)))
        assert "not a finished, queue-confirmed run" in _texts(at.info)  # a mock run is never scored
        assert not [d for d in at.dataframe if "Model" in d.value.columns]
        assert "MOCK classifier" in _texts(at.caption)                     # the metadata side is still labelled


# Live predictions through the real Code/inference.py, with tiny runs trained here (both backbones)

_TRAINED: dict = {}


def _trained_root() -> Path:
    """<root>/runs with the two E0 seed-0 runs (resnet50, convnext_tiny) trained for 2 steps on the stand-in store,
    renamed and queue-confirmed like real runs, an in-progress copy, and a MOCK run. Built once per test process."""
    if "root" in _TRAINED:
        return _TRAINED["root"]
    import shutil
    from data.standin import make_standin_store
    from train import DEFAULT_CONFIG, load_config, train

    root = Path(tempfile.mkdtemp(prefix="app_trained_"))
    store = root / "store"
    split = make_standin_store(store, n_shards=2, rows_per_shard=60, seed=0)
    names = []
    for bb in ("resnet50", "convnext_tiny"):
        cfg = load_config(DEFAULT_CONFIG, [f"backbone={bb}", "pretrained=false", "epochs=1", "batch_size=8",
                                           "eval_batch_size=16", "workers=0"])
        run = root / "runs" / f"baseline_all_families_{bb}_s0"
        train(cfg, split, run, data_root=store, views_root=store, max_steps=2)
        conf = yaml.safe_load((run / "config.yaml").read_text())
        conf["split"] = str(root / "splits" / "baseline" / "all_families.parquet")   # as a real E0 run
        (run / "config.yaml").write_text(yaml.safe_dump(conf))
        m = json.loads((run / "metrics.json").read_text())
        (run / "metrics.json").write_text(json.dumps({**m, "eval": {}}))
        names.append(run.name)
    broken = root / "runs" / "single_family_sdxl_resnet50_s0"                # ready, but model.pt is unreadable
    shutil.copytree(root / "runs" / names[0], broken)
    conf = yaml.safe_load((broken / "config.yaml").read_text())
    conf["split"] = str(root / "splits" / "single_family" / "sdxl.parquet")
    (broken / "config.yaml").write_text(yaml.safe_dump(conf))
    (broken / "model.pt").write_bytes(b"placeholder")
    names.append(broken.name)
    busy = root / "runs" / "leave_one_out_without_flux2_resnet50_s0"
    shutil.copytree(root / "runs" / names[0], busy)
    conf = yaml.safe_load((busy / "config.yaml").read_text())
    conf["split"] = str(root / "splits" / "leave_one_out" / "without_flux2.parquet")
    (busy / "config.yaml").write_text(yaml.safe_dump(conf))
    _write_fixture(root)                                                    # MOCK runs next to the real ones
    log = root / "logs" / "runs" / "queue.log"
    log.parent.mkdir(parents=True)
    log.write_text("".join(f"Sun 20:0{i} start  {n}\nSun 20:1{i} done   {n}\n" for i, n in enumerate(names))
                   + f"Sun 21:00 start  {busy.name}\n")
    _TRAINED["root"] = root
    return root


def test_run_status_and_default_run():
    root = _trained_root()
    os.environ["OF_DATA"] = str(root)
    runs = U.list_runs()
    names = [r.name for r in runs]
    assert names[U.default_run_index(runs)] == "baseline_all_families_resnet50_s0"   # never a mock by default
    info = U.run_info(root / "runs" / "baseline_all_families_convnext_tiny_s0")
    assert info["ready"] and info["backbone"] == "convnext_tiny" and info["experiment"] == "baseline"
    busy = U.run_info(root / "runs" / "leave_one_out_without_flux2_resnet50_s0")
    assert not busy["ready"] and busy["status"] == "in progress"
    twin = U.matching_run(root / "runs" / "baseline_all_families_resnet50_s0", "convnext_tiny")
    assert twin is not None and twin.name == "baseline_all_families_convnext_tiny_s0"
    assert U.matching_run(root / "runs" / "leave_one_out_without_flux2_resnet50_s0", "convnext_tiny") is None
    assert "MOCK" in U.run_label(root / "runs" / "MOCK-fixture-s0")


def test_detect_live_prediction_matches_inference():
    import inference
    root = _trained_root()
    data = _png(600, 400)
    at = _app("detect", root / "runs", image_bytes=data)
    metrics = {m.label: m.value for m in at.metric}
    run = root / "runs" / "baseline_all_families_resnet50_s0"
    want = inference.load(run, "cpu").predict(Image.open(io.BytesIO(data)))
    assert metrics["P(fake)"] == f"{want['p_fake']:.3f}" and metrics["Verdict"] == ("Fake" if want["is_fake"] else "Real")
    assert "baseline_all_families_resnet50_s0" in _texts(at.caption)
    box = next(c for c in at.checkbox if "convnext_tiny" in c.label)
    box.check().run()
    assert not at.exception, at.exception
    table = next(d.value for d in at.dataframe if "Backbone" in d.value.columns)
    assert list(table["Backbone"]) == ["resnet50", "convnext_tiny"]


def test_detect_never_falls_back_from_a_run_without_checkpoint():
    root = _trained_root()
    at = _app("detect", root / "runs", image_bytes=_png(600, 400), run_name="MOCK-fixture-s0")
    assert "no checkpoint" in _texts(at.warning) and not [m for m in at.metric if m.label == "P(fake)"]
    at = _app("detect", root / "runs", image_bytes=_png(600, 400), run_name="leave_one_out_without_flux2_resnet50_s0")
    assert "Not a finished, queue-confirmed run" in _texts(at.sidebar.warning)
    assert "checkpoint is not loaded" in _texts(at.warning)                 # still training: no prediction at all
    assert not [m for m in at.metric if m.label == "P(fake)"]
    at = _app("stress", root / "runs", image_bytes=_png(600, 400), run_name="leave_one_out_without_flux2_resnet50_s0")
    assert "checkpoint is not loaded" in _texts(at.warning) and not at.dataframe


def test_stress_jpeg_matches_the_evaluation_path():
    import torch
    from models.heads import probabilities
    root = _trained_root()
    run = root / "runs" / "baseline_all_families_resnet50_s0"
    det, _ = U.load_detector(run)
    img = Image.open(io.BytesIO(_png(1200, 900))).convert("RGB")
    view = det.prepare(img)
    with torch.no_grad():                                                  # evaluate.py's path for set@jpeg50
        want = float(probabilities(det.model(det.aug.eval(torch.from_numpy(view[None].copy()), jpeg_quality=50)))
                     ["p_fake"][0])
    got, _ = U.score_arrays(det, run, [U.jpeg_eval(U.center(view, 224), 50)])
    assert abs(got[0]["p_fake"] - want) < 1e-5
    small, _ = U.score_arrays(det, run, [det.prepare(U.downscale(img, 0.5))])
    from etl import views
    direct = det.predict_array(views.view_c_scaled(img, 0.5))             # the robustness view recipe
    assert abs(small[0]["p_fake"] - direct["p_fake"]) < 1e-6


def test_stress_page_live():
    root = _trained_root()
    at = _app("stress", root / "runs", image_bytes=_png(600, 400))
    table = at.dataframe[0].value
    assert list(table["Input"]) == ["unchanged", "downscale x1.00"]
    assert table["P(fake)"].iloc[0] == table["P(fake)"].iloc[1]            # nothing changed: same score
    at.checkbox[0].check().run()                                            # JPEG on
    at.slider[1].set_value(50).run()
    assert not at.exception, at.exception
    assert at.dataframe[0].value["Input"].iloc[1] == "downscale x1.00, JPEG q50"
    sweep = next(c for c in at.checkbox if "sweep" in c.label)
    sweep.check().run()
    assert not at.exception, at.exception
    t = next(d.value for d in at.dataframe if "JPEG quality" in d.value.columns)
    assert list(t["JPEG quality"]) == ["unchanged", "95", "85", "75", "60", "50"]
    assert "not an experiment result" in _texts(at.caption)


def test_shortcut_lens_with_a_real_run():
    root = _trained_root()
    _write_metadata_model(root)
    at = _app("shortcut", root / "runs", image_bytes=_png(600, 400))
    table = next(d.value for d in at.dataframe if "Model" in d.value.columns)
    assert list(table["Model"]) == ["Metadata only", "CNN"]
    assert "run baseline_all_families_resnet50_s0" in table["Source"].iloc[1]


# Results: figures and summary tables from the analysis outputs

def _figures(root: Path, preliminary: bool = True) -> Path:
    d = root / "analysis" / "figures"
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, status in (("e2_flux2", "drawn"), ("e1_transfer_auroc", "partial"), ("e5_open_set", "exploratory"),
                         ("e3_metadata_vs_cnn", "not comparable (shared rows only)"), ("e4_jpeg_robustness", "pending"),
                         ("architecture", "drawn")):
        drawn = status != "pending"
        if drawn and name != "architecture":                                # architecture: listed but file missing
            Image.fromarray(np.full((40, 60, 3), 200, np.uint8)).save(d / f"{name}.png")
        rows.append({"figure": name, "status": status, "detail": f"detail of {name}",
                     "files": f"{name}.png" if drawn else "", "preliminary": preliminary,
                     "runs": "baseline_all_families_resnet50_s0" if drawn else "",
                     "missing": "x_s2 (not started) | y_s1 (in progress)" if status == "partial" else ""})
    pd.DataFrame(rows).to_csv(d / "figures_status.csv", index=False)
    return d


def _pick(at: AppTest, label: str, value: str) -> AppTest:
    next(s for s in at.selectbox if s.label == label).set_value(value).run()
    assert not at.exception, at.exception
    return at


def test_figure_badges():
    assert U.figure_badge("drawn", False) == ("success", U.FIGURE_STATUS["drawn"][1])
    level, text = U.figure_badge("drawn", True)
    assert level == "warning" and text.startswith("PRELIMINARY")
    assert U.figure_badge("exploratory", False)[1].startswith("Exploratory")
    assert U.figure_badge("not comparable (shared rows only)", False)[1].startswith("Provisional")
    assert U.figure_badge("pending", True) == ("info", "Pending: no results yet")
    assert U.figure_badge("something new", False)[0] == "warning"


def test_results_figures_are_labelled():
    with tempfile.TemporaryDirectory() as tmp:
        runs = _write_fixture(Path(tmp))
        at = _results(runs, "Figures")
        assert "No figures yet" in _texts(at.info)
        _figures(Path(tmp))
        at = _results(runs, "Figures")
        assert "PRELIMINARY: training is still running" in _texts(at.warning)
        expect = {"e2_flux2": ("PRELIMINARY", True), "e1_transfer_auroc": ("Partial", True),
                  "e5_open_set": ("Exploratory", True), "e3_metadata_vs_cnn": ("Provisional", True),
                  "e4_jpeg_robustness": ("Pending", False)}
        for name, (word, image) in expect.items():
            _pick(at, "Figure", name)
            shown = _texts(at.warning) + _texts(at.info) + _texts(at.success)
            assert word in shown, (name, shown)
            assert (len(at.get("image")) > 0) == image, name
        _pick(at, "Figure", "architecture")
        assert "listed but missing" in _texts(at.error)
        _figures(Path(tmp), preliminary=False)
        at = _results(runs, "Figures")
        _pick(at, "Figure", "e2_flux2")
        assert "Complete" in _texts(at.success) and "PRELIMINARY" not in _texts(at.warning)


def test_results_summary_tables():
    with tempfile.TemporaryDirectory() as tmp:
        runs = _write_fixture(Path(tmp))
        at = _results(runs, "Summary tables")
        assert "No summary tables" in _texts(at.info)
        d = Path(tmp) / "analysis" / "summary"
        d.mkdir(parents=True)
        pd.DataFrame({"held_out": ["flux2", "sdxl"], "gap_auroc": [0.37, None],
                      "comparison": ["paired seeds", "pending: no baseline run with a matching seed"]}).to_csv(
            d / "loo_held_out.csv", index=False)
        at = _results(runs, "Summary tables")
        assert "PRELIMINARY" in _texts(at.warning) and "1 row(s) pending" in _texts(at.caption)
        assert len(at.dataframe) == 1
        pd.DataFrame({"set": ["core_test"], "mock": [True]}).to_csv(d / "aaa_mock.csv", index=False)
        at = _results(runs, "Summary tables")
        assert "mock rows" in _texts(at.error)


def test_threads_are_capped():
    old = os.environ.get("OF_APP_THREADS")
    try:
        os.environ.pop("OF_APP_THREADS", None)
        assert U.app_threads() == min(2, os.cpu_count() or 1) and U.app_device() == "cpu"
        for value, want in (("1000", os.cpu_count() or 1), ("0", 1), ("abc", min(2, os.cpu_count() or 1))):
            os.environ["OF_APP_THREADS"] = value
            assert U.app_threads() == want, value
    finally:
        os.environ.pop("OF_APP_THREADS", None) if old is None else os.environ.__setitem__("OF_APP_THREADS", old)


def _copy_of_trained_root(tmp: Path) -> Path:
    import shutil
    root = tmp / "root"
    shutil.copytree(_trained_root(), root)
    os.environ["OF_DATA"] = str(root)
    return root


def test_stale_figures_and_tables_are_flagged():
    import time
    from analysis import figures as F
    from analysis import metrics as M
    with tempfile.TemporaryDirectory() as tmp:
        root = _copy_of_trained_root(Path(tmp))
        cat, _ = U.current_catalog()
        figs = _figures(root, preliminary=True)
        F.missing_runs(cat).to_csv(figs / "missing_runs.csv", index=False)         # as analysis.figures writes it
        summary = root / "analysis" / "summary"
        summary.mkdir(parents=True)
        cat.drop(columns=["path"]).to_csv(summary / "run_inventory.csv", index=False)
        assert U.figures_out_of_date(figs) == ([], None) and U.summary_out_of_date(summary) == ([], None)

        time.sleep(0.05)
        run = root / "runs" / "baseline_all_families_resnet50_s0"
        out = M.analysis_dir(run)
        out.mkdir(parents=True)
        (out / "source.json").write_text("{}")                                       # per-run metrics recomputed
        stale, _ = U.figures_out_of_date(figs)
        assert stale and "baseline_all_families_resnet50_s0" in stale[0]
        assert U.summary_out_of_date(summary)[0]

        log = root / "logs" / "runs" / "queue.log"                                    # the training run finishes
        log.write_text(log.read_text() + "Mon 09:00 done   leave_one_out_without_flux2_resnet50_s0\n")
        U._catalog_cached.clear()
        stale, _ = U.figures_out_of_date(figs)
        assert any("leave_one_out_without_flux2_resnet50_s0" in r and "changed status" in r for r in stale)
        stale, _ = U.summary_out_of_date(summary)
        assert any("new ['leave_one_out_without_flux2_resnet50_s0']" in r for r in stale)

        at = _results(root / "runs", "Figures")
        assert "OUT OF DATE" in _texts(at.error)
        at = _results(root / "runs", "Summary tables")
        assert "OUT OF DATE" in _texts(at.error)
        (root / "logs" / "runs" / "queue.log").unlink()
        U._catalog_cached.clear()
        assert U.figures_out_of_date(figs)[1] is not None                            # cannot check: said so


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
