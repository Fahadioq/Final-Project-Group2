"""Helpers shared by the app pages: run selection and status, mock labelling, the shared uploaded image,
live CNN predictions, and safe reading of the analysis outputs.

Nothing here reimplements another role's code:
  predictions      Code/inference.py (Modeling): inference.load(run).prepare / predict_array
  model input      etl/views.py (Data), through inference's view builders (the run's own view: C, R or N)
  stress JPEG      data/gpu_aug.jpeg (Modeling), the function evaluation uses, applied after the center crop
  run status       analysis.run_catalog (queue.log), per-run metrics analysis.metrics, figures analysis.figures

Run directories follow common.paths: <OF_DATA>/runs/<run_id>/ (OF_DATA defaults to ~/of_data).
OF_RUN_DIR (PLAN.md section 13) points the app at a single run instead.
The CNN runs on the CPU by default (OF_APP_DEVICE=cuda to change; the GPU is shared with training), with
OF_APP_THREADS (default 2) CPU threads. Checkpoints are loaded only from finished, queue-confirmed runs
(analysis.run_catalog "ready"), never from a run that is still training. A prediction is shown only when the
selected run's own checkpoint produced it: there is no fallback to another run or to mock numbers.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:  # pages import common/ and etl/ from Code/
    sys.path.insert(0, str(CODE_DIR))

import streamlit as st  # noqa: E402

from common import paths  # noqa: E402
from etl import views  # noqa: E402

EVAL_CROP = 224  # used when a model card has no eval_crop
MOCK_WARNING = "MOCK run: synthetic numbers for building and testing the app. These are not experiment results."
REQUIRED_COLUMNS = ("set", "group", "n_fake", "n_real", "small")
METRIC_COLUMNS = ("f1", "auroc", "tpr_at_5fpr", "balanced_acc", "oracle_f1")


# Runs

BASELINE_RUN = "baseline_all_families_resnet50_s0"   # preferred default: the E0 primary run


def of_data() -> Path:
    """OF_DATA (read on each call), default common.paths.OF_DATA."""
    return Path(os.environ.get("OF_DATA", paths.OF_DATA)).expanduser()


def runs_root() -> Path:
    """<OF_DATA>/runs, the same folder as common.paths.RUNS_DIR."""
    return of_data() / "runs"


def list_runs(root: Path | None = None) -> list[Path]:
    """Run directories (folders with a model_card.json), sorted by name. OF_RUN_DIR selects one run."""
    single = os.environ.get("OF_RUN_DIR")
    if root is None and single:
        run = Path(single).expanduser()
        return [run] if (run / "model_card.json").is_file() else []
    root = Path(root or runs_root())
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir() if (p / "model_card.json").is_file())


def read_card(run_dir: Path) -> dict:
    return json.loads((Path(run_dir) / "model_card.json").read_text())


def is_mock(run_dir: Path) -> bool:
    return bool(read_card(run_dir).get("mock")) or Path(run_dir).name.startswith("MOCK-")


def has_checkpoint(run_dir: Path | None) -> bool:
    return run_dir is not None and (Path(run_dir) / "model.pt").is_file()


@st.cache_data(ttl=30, show_spinner=False)
def _catalog_cached(root: str, queue_mtime: float) -> pd.DataFrame:
    from analysis.run_catalog import catalog
    return catalog(root)


def run_info(run_dir: Path) -> dict:
    """What the run is (analysis.run_catalog.describe) and its queue status (analysis.run_catalog.catalog).

    Never raises: unreadable runs and a missing queue.log are reported in "status".
    """
    from analysis import run_catalog as RC

    run_dir = Path(run_dir)
    info = {"run_id": run_dir.name, "status": "unknown", "ready": False}
    try:
        info.update(RC.describe(run_dir))
    except Exception as e:  # noqa: BLE001 -- shown, not raised
        info["status"] = f"unreadable run files ({type(e).__name__})"
        return info
    root = run_dir.parent.parent
    queue = RC.queue_log(root)
    if not queue.exists():
        info["status"] = "unknown (no logs/runs/queue.log next to the runs folder)"
        return info
    try:
        cat = _catalog_cached(str(root), queue.stat().st_mtime)
        row = cat.loc[cat["run_id"] == run_dir.name]
        if len(row):
            info["status"], info["ready"] = str(row["status"].iloc[0]), bool(row["ready"].iloc[0])
    except Exception as e:  # noqa: BLE001
        info["status"] = f"unknown (run catalog failed: {type(e).__name__})"
    return info


def run_label(run_dir: Path) -> str:
    info = run_info(run_dir)
    tag = "MOCK" if is_mock(run_dir) else ("ready" if info["ready"] else info["status"].split(" (")[0].split(":")[0])
    ckpt = "" if has_checkpoint(run_dir) else ", no checkpoint"
    return f"{Path(run_dir).name}  [{info.get('backbone') or '?'}; {tag}{ckpt}]"


def default_run_index(runs: list[Path]) -> int:
    """The E0 primary run if it is ready with a checkpoint, else the first ready real run with one, else the first
    real run. A mock run is the default only when there is nothing else."""
    real = [i for i, r in enumerate(runs) if not is_mock(r)]
    ready = [i for i in real if run_info(runs[i])["ready"] and has_checkpoint(runs[i])]
    named = [i for i in ready if runs[i].name == BASELINE_RUN]
    return (named or ready or real or [0])[0]


def matching_run(run_dir: Path, backbone: str, runs: list[Path] | None = None) -> Path | None:
    """The run with the same split, seed, protocol and head but another backbone, if ready with a checkpoint."""
    me = run_info(run_dir)
    for r in runs if runs is not None else list_runs():
        o = run_info(r)
        if (r != Path(run_dir) and o.get("backbone") == backbone and o["ready"] and has_checkpoint(r)
                and all(o.get(k) == me.get(k) for k in ("split", "seed", "protocol", "head"))):
            return r
    return None


def select_run() -> Path | None:
    """Sidebar run picker. The choice is kept in session state so every page uses the same run."""
    runs = list_runs()
    st.sidebar.caption(f"Runs: `{os.environ.get('OF_RUN_DIR') or runs_root()}`")
    if not runs:
        st.sidebar.info("No run directories found. Set OF_DATA (runs in <OF_DATA>/runs) or OF_RUN_DIR.")
        return None
    names = [r.name for r in runs]
    current = st.session_state.get("run_name")
    index = names.index(current) if current in names else default_run_index(runs)
    name = st.sidebar.selectbox("Run", names, index=index, format_func=lambda n: run_label(runs[names.index(n)]))
    st.session_state["run_name"] = name
    run_dir = runs[names.index(name)]
    info = run_info(run_dir)
    st.sidebar.caption(f"Status: {info['status']}")
    if is_mock(run_dir):
        st.sidebar.warning("MOCK run (synthetic)")
    elif not info["ready"]:
        st.sidebar.warning("Not a finished, queue-confirmed run: its numbers are not results"
                           + (" and its checkpoint may still change." if has_checkpoint(run_dir) else "."))
    return run_dir


def mock_banner(run_dir: Path | None) -> None:
    if run_dir is not None and is_mock(run_dir):
        st.warning(MOCK_WARNING)


# The uploaded image, shared across pages

def image_input(page: str) -> tuple[bytes, str] | None:
    """Upload widget. The last uploaded file is kept in session state and reused on every page.

    Clear image bumps a counter that is part of every uploader key, so all uploaders start empty again
    and the cleared file cannot come back on a rerun.
    """
    gen = st.session_state.get("upload_gen", 0)
    key = f"upload_{page}_{gen}"
    up = st.file_uploader("Image", type=["png", "jpg", "jpeg", "webp"], key=key)
    if up is not None:
        file_id = getattr(up, "file_id", up.name)
        if st.session_state.get(f"seen_{key}") != file_id:  # only a new file replaces the shared image
            st.session_state[f"seen_{key}"] = file_id
            st.session_state["image_bytes"] = up.getvalue()
            st.session_state["image_name"] = up.name
    if "image_bytes" not in st.session_state:
        return None
    left, right = st.columns([4, 1])
    left.caption(f"Current image: {st.session_state.get('image_name', 'uploaded image')}")
    if right.button("Clear image", key=f"clear_{page}"):
        st.session_state.pop("image_bytes", None)
        st.session_state.pop("image_name", None)
        st.session_state["upload_gen"] = gen + 1
        st.rerun()
    return st.session_state["image_bytes"], st.session_state.get("image_name", "uploaded image")


# The model input and live predictions (Code/inference.py)

def eval_crop(run_dir: Path | None) -> int:
    if run_dir is None:
        return EVAL_CROP
    return int(read_card(run_dir).get("eval_crop", EVAL_CROP))


def run_view(run_dir: Path) -> str:
    return str(read_card(run_dir).get("view", "C"))


def model_view(run_dir: Path, img: Image.Image) -> np.ndarray:
    """The 256 view the run was trained on, built by etl.views (the same builder inference.Detector.prepare uses).
    Raises ValueError when the image is too small for that view."""
    view = run_view(run_dir)
    builder = getattr(views, f"view_{view.lower()}", None)
    if builder is None:
        raise ValueError(f"unknown view {view!r} in model_card.json")
    return builder(img.convert("RGB"))


def center(view: np.ndarray, crop: int) -> np.ndarray:
    """The evaluation center crop (what the network sees), for display."""
    return views.center_crop(Image.fromarray(view), crop)


def downscale(img: Image.Image, factor: float) -> Image.Image:
    """Downscale the whole image with etl.views' resampler (as views.view_c_scaled does); 1.0 = unchanged."""
    if factor >= 1.0:
        return img
    w, h = img.size
    return views._resize(img, (max(1, round(w * factor)), max(1, round(h * factor))))


def jpeg_eval(crop: np.ndarray, quality: int) -> np.ndarray:
    """JPEG at `quality` with data.gpu_aug.jpeg, the function evaluation uses (on the cropped model input, as
    GpuAugment.eval does). Needs torch. On the CPU it uses torchvision's libjpeg; evaluation ran on the GPU
    (nvJPEG), so pixels can differ slightly."""
    import torch
    from data.gpu_aug import jpeg

    x = torch.from_numpy(np.array(crop, dtype=np.uint8)).permute(2, 0, 1).unsqueeze(0).contiguous()
    return jpeg(x, torch.tensor([int(quality)])).squeeze(0).permute(1, 2, 0).numpy()


def app_device() -> str:
    return os.environ.get("OF_APP_DEVICE", "cpu")


def app_threads() -> int:
    """CPU threads for the CNN: OF_APP_THREADS, default 2, never more than the machine has (training's data
    loaders share the CPU)."""
    try:
        n = int(os.environ.get("OF_APP_THREADS", "2"))
    except ValueError:
        n = 2
    return max(1, min(n, os.cpu_count() or 1))


@st.cache_resource(show_spinner=False)
def _load_detector_cached(run_dir: str, card_mtime: float, ckpt_mtime: float, device: str):
    """Loaded once per (run, file times, device): a new checkpoint replaces the cached model."""
    import torch
    import inference
    torch.set_num_threads(app_threads())
    return inference.load(run_dir, device)


def load_detector(run_dir: Path | None) -> tuple:
    """(detector, None) from Code/inference.py, or (None, reason). Never raises, never substitutes another run."""
    if run_dir is None:
        return None, "No run selected."
    run_dir = Path(run_dir)
    if not has_checkpoint(run_dir):
        return None, (f"Run {run_dir.name} has no checkpoint (model.pt), so it cannot score images"
                      + (" (mock runs never have one)." if is_mock(run_dir) else "."))
    info = run_info(run_dir)
    if not info["ready"]:              # never read a checkpoint that training may still be writing
        return None, (f"Run {run_dir.name} is not a finished, queue-confirmed run ({info['status']}), so its "
                      "checkpoint is not loaded. Pick a ready run.")
    try:
        import inference
    except Exception as e:  # noqa: BLE001 -- e.g. torch or timm missing in this environment
        return None, f"The inference code could not be imported ({type(e).__name__}: {e}). See Code/README.md."
    if not hasattr(inference, "load"):
        return None, "The inference API (Code/inference.py) is not merged in this checkout."
    try:
        det = _load_detector_cached(str(run_dir), (run_dir / "model_card.json").stat().st_mtime,
                                    (run_dir / "model.pt").stat().st_mtime, app_device())
    except Exception as e:  # noqa: BLE001
        return None, f"Could not load run {run_dir.name} ({type(e).__name__}: {e})."
    return det, None


def check_result(r: dict, run_dir: Path) -> dict:
    """inference's result with validated probabilities, labelled with the run directory's name (a renamed run's
    model card keeps its old id) and whether it is a mock run."""
    out = dict(r)
    out["p_fake"] = check_probability(r["p_fake"], "CNN p_fake")
    out["tau"] = check_probability(r["tau"], "CNN tau")
    out["is_fake"] = out["p_fake"] >= out["tau"]
    out["card_run_id"], out["run_id"] = r.get("run_id"), Path(run_dir).name
    out["mock"] = is_mock(run_dir)
    return out


def score_arrays(detector, run_dir: Path, pixels: list[np.ndarray]) -> tuple:
    """([result, ...], None) for uint8 views or crops (one batch), or (None, reason)."""
    try:
        raw = detector.predict_array(np.stack(pixels))
        return [check_result(r, run_dir) for r in raw], None
    except Exception as e:  # noqa: BLE001
        return None, f"CNN prediction failed ({type(e).__name__}: {e})."


# Result CSVs

def truthy(col: pd.Series) -> pd.Series:
    """Booleans from a CSV column that may hold True/False, 1/0 or strings."""
    return col.astype(str).str.strip().str.lower().isin(("true", "1", "yes"))


def read_csv_safely(path: Path) -> tuple[pd.DataFrame | None, str | None]:
    """Read a CSV; returns (table, None) or (None, error message)."""
    try:
        return pd.read_csv(path), None
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError, OSError) as e:
        return None, f"Could not read {Path(path).name}: {e}"


def has_mock_rows(df: pd.DataFrame) -> bool:
    return "mock" in df and bool(truthy(df["mock"]).any())


def check_metrics_table(df: pd.DataFrame, name: str) -> tuple[pd.DataFrame | None, str | None]:
    """Check the columns of a per-group metrics table (analysis.metrics output) and coerce their types."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df]
    if missing:
        return None, f"{name} is missing columns: {missing}"
    metrics = [m for m in METRIC_COLUMNS if m in df]
    if not metrics:
        return None, f"{name} has no metric columns (expected one of {list(METRIC_COLUMNS)})"
    if df.empty:
        return None, f"{name} has no rows"
    df = df.copy()
    numeric = ["n_fake", "n_real", *metrics, *[f"{m}_{e}" for m in metrics for e in ("lo", "hi") if f"{m}_{e}" in df]]
    for c in numeric:
        df[c] = pd.to_numeric(df[c], errors="coerce")  # malformed values become NaN and show as n/a
    df["small"] = truthy(df["small"])
    df["set"], df["group"] = df["set"].astype(str), df["group"].astype(str)
    return df, None


# Shortcut lens: E3.1 metadata-only classifier and the CNN comparison

def check_probability(value, name: str) -> float:
    """A finite number in [0, 1], or ValueError."""
    if isinstance(value, bool):
        raise ValueError(f"{name} is not a number: {value!r}")
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} is not a number: {value!r}") from None
    if not (math.isfinite(v) and 0.0 <= v <= 1.0):
        raise ValueError(f"{name} must be a finite number in [0, 1], got {v}")
    return v


def metadata_model_dir() -> Path:
    """<OF_DATA>/shortcut/metadata_hgb, where analysis.shortcut_baseline saves the classifier."""
    return of_data() / "shortcut" / "metadata_hgb"


@st.cache_resource(show_spinner=False)
def _load_metadata_cached(model_dir: str, meta_mtime: float, model_mtime: float):
    """Loaded once per (folder, file times): retraining replaces the cached model."""
    from analysis import shortcut_baseline as SB
    return SB.load_model(model_dir)


def load_metadata_model(model_dir: Path | None = None) -> tuple:
    """(model, meta, None) or (None, meta or None, reason). Never raises.

    The model is unpickled only with the exact scikit-learn version it was trained with.
    """
    import sklearn

    d = Path(model_dir or metadata_model_dir())
    meta_path, model_path = d / "meta.json", d / "model.joblib"
    if not (meta_path.is_file() and model_path.is_file()):
        return None, None, f"Metadata classifier not found in {d}. Train it with step 10a of Code/README.md."
    try:
        meta = json.loads(meta_path.read_text())
    except (OSError, ValueError) as e:
        return None, None, f"Could not read {meta_path}: {e}"
    trained = meta.get("sklearn")
    if trained != sklearn.__version__:
        return None, meta, (f"The metadata classifier was trained with scikit-learn {trained}; this environment has "
                            f"{sklearn.__version__}. Run the app where they match (the AWS remote, through an SSH "
                            "tunnel; see Code/README.md).")
    try:
        check_probability(meta.get("tau"), "saved tau")
        model, meta = _load_metadata_cached(str(d), meta_path.stat().st_mtime, model_path.stat().st_mtime)
    except Exception as e:  # noqa: BLE001 -- any loading problem is shown on the page, not raised
        return None, meta, f"Could not load the metadata classifier: {e}"
    return model, meta, None


def metadata_verdict(model, meta: dict, data: bytes) -> tuple:
    """(result, None) or (None, reason) for the ORIGINAL file bytes (headers only, no pixels)."""
    from analysis import shortcut_baseline as SB

    try:
        X = SB.features_from_bytes(data).to_numpy()
        p = check_probability(SB.p_fake(model, X)[0], "metadata p_fake")
        tau = check_probability(meta["tau"], "saved tau")
    except Exception as e:  # noqa: BLE001
        return None, f"Metadata prediction failed: {e}"
    return {"p_fake": p, "tau": tau, "is_fake": p >= tau}, None


def score_image(run_dir: Path | None, img: Image.Image) -> tuple:
    """(result, None) for a PIL image scored by the run through Code/inference.py (its own view, crop and
    threshold), or (None, reason). Never invents or substitutes a prediction."""
    det, reason = load_detector(run_dir)
    if det is None:
        return None, reason
    try:
        view = det.prepare(img)
    except Exception as e:  # noqa: BLE001 -- too small for the run's view
        return None, f"This image cannot be scored by run {Path(run_dir).name}: {e}"
    results, reason = score_arrays(det, run_dir, [view])
    return (results[0], None) if results else (None, reason)


def cnn_verdict(run_dir: Path | None, data: bytes) -> tuple:
    """score_image for the uploaded file's bytes (the Shortcut lens comparison)."""
    det, reason = load_detector(run_dir)       # the run's own reason first (no run, no checkpoint, ...)
    if det is None:
        return None, reason
    try:
        img = views.load_rgb(data)
    except Exception as e:  # noqa: BLE001
        return None, f"Could not decode the image: {e}"
    return score_image(run_dir, img)


# Analysis outputs (analysis.metrics, analysis.transfer_matrix, analysis.figures)

def analysis_root() -> Path:
    return of_data() / "analysis"


def queue_all_done(root: Path | None = None) -> bool:
    """True once scripts/run_experiments.sh has logged ALL DONE (every planned run finished)."""
    q = Path(root or of_data()) / "logs" / "runs" / "queue.log"
    return q.is_file() and any(ln.strip().endswith("ALL DONE") for ln in q.read_text().splitlines())


FIGURE_STATUS = {   # analysis.figures status -> (Streamlit level, label shown with the figure)
    "drawn": ("success", "Complete: drawn from every planned run, seed, family and quality"),
    "partial": ("warning", "Partial: some planned runs, seeds, families or qualities are missing"),
    "pending": ("info", "Pending: no results yet"),
    "exploratory": ("warning", "Exploratory: protocol not confirmed; not a reported result"),
    "not comparable (shared rows only)": ("warning", "Provisional: shared rows only, not the full test sets"),
    "error": ("error", "Error while drawing"),
}


def figure_badge(status: str, preliminary: bool, stale: bool = False) -> tuple[str, str]:
    """(level, text) for one figures_status.csv row; preliminary is added while training is still running, and
    OUT OF DATE when the figure's inputs changed after it was drawn."""
    level, text = FIGURE_STATUS.get(status, ("warning", f"Unrecognised status {status!r}"))
    if preliminary and status not in ("pending", "error"):
        level = "error" if level == "error" else "warning"
        text = "PRELIMINARY (training still running) · " + text
    if stale:
        level, text = "error", "OUT OF DATE (rerun analysis.figures) · " + text
    return level, text


def current_catalog() -> tuple[pd.DataFrame | None, str | None]:
    """analysis.run_catalog for <OF_DATA> now (cached for 30 s), or (None, why not)."""
    from analysis.run_catalog import queue_log
    q = queue_log(of_data())
    if not q.is_file():
        return None, f"no {q}"
    try:
        return _catalog_cached(str(of_data()), q.stat().st_mtime), None
    except Exception as e:  # noqa: BLE001
        return None, f"run catalog failed ({type(e).__name__}: {e})"


def _recomputed_since(cat: pd.DataFrame, t: float) -> list[str]:
    """Ready runs whose per-run metrics (analysis.metrics source.json) were written after time t."""
    from analysis import metrics as M
    out = []
    for _, r in cat[cat["ready"]].iterrows():
        src = M.analysis_dir(r["path"]) / "source.json"
        if src.is_file() and src.stat().st_mtime > t:
            out.append(r["run_id"])
    return out


def figures_out_of_date(fig_dir: Path) -> tuple[list[str], str | None]:
    """(reasons the figures no longer match their inputs, None) or ([], why it could not be checked).

    Compares the run and robustness-pass statuses saved with the figures (missing_runs.csv) with the current ones,
    and the per-run metrics and the metadata evaluation with the time the figures were written."""
    from analysis import figures as F
    status = Path(fig_dir) / "figures_status.csv"
    cat, why = current_catalog()
    if cat is None:
        return [], why
    t, reasons = status.stat().st_mtime, []
    then, error = read_csv_safely(Path(fig_dir) / "missing_runs.csv")
    if error or then is None or not {"run_id", "ready"} <= set(then):
        reasons.append("missing_runs.csv is missing or unreadable")
    else:
        now = F.missing_runs(cat)[["run_id", "ready"]]
        both = now.merge(then.assign(ready=truthy(then["ready"]))[["run_id", "ready"]], on="run_id", how="outer",
                         suffixes=("_now", "_then"))
        changed = both[both["ready_now"].fillna(False).astype(bool) != both["ready_then"].fillna(False).astype(bool)]
        if len(changed):
            reasons.append(f"{len(changed)} planned run(s) or robustness pass(es) changed status since: "
                           f"{sorted(changed['run_id'])}")
    newer = _recomputed_since(cat, t)
    if newer:
        reasons.append(f"per-run metrics recomputed since for {newer}")
    meta = analysis_root() / "metadata" / "metadata_eval_source.json"
    if meta.is_file() and meta.stat().st_mtime > t:
        reasons.append("the metadata evaluation was rerun since")
    return reasons, None


def summary_out_of_date(summary_dir: Path) -> tuple[list[str], str | None]:
    """Like figures_out_of_date for analysis.transfer_matrix's tables (their run_inventory.csv)."""
    inv_path = Path(summary_dir) / "run_inventory.csv"
    cat, why = current_catalog()
    if cat is None:
        return [], why
    inv, error = read_csv_safely(inv_path)
    if error or inv is None or not {"run_id", "ready"} <= set(inv):
        return ["run_inventory.csv is missing or unreadable"], None
    then = set(inv.loc[truthy(inv["ready"]), "run_id"])
    now = set(cat.loc[cat["ready"], "run_id"])
    reasons = []
    if then != now:
        reasons.append(f"ready runs changed since: new {sorted(now - then)}, gone {sorted(then - now)}")
    newer = _recomputed_since(cat, inv_path.stat().st_mtime)
    if newer:
        reasons.append(f"per-run metrics recomputed since for {newer}")
    return reasons, None


def read_figure_status(fig_dir: Path) -> tuple[pd.DataFrame | None, str | None]:
    path = Path(fig_dir) / "figures_status.csv"
    if not path.is_file():
        return None, (f"No figures yet ({path} missing). Generate them with `python -m analysis.figures` "
                      "(step 10c of Code/README.md).")
    df, error = read_csv_safely(path)
    if error:
        return None, error
    missing = [c for c in ("figure", "status", "detail") if c not in df]
    if missing:
        return None, f"figures_status.csv is missing columns: {missing}"
    df["preliminary"] = truthy(df["preliminary"]) if "preliminary" in df else True
    for c in ("files", "runs", "missing"):
        df[c] = df[c].fillna("").astype(str) if c in df else ""
    return df, None
