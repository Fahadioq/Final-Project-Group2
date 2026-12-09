"""Streamlit app entry point.  Run from the repo root: streamlit run Code/app/Home.py

Pages (Code/app/pages/): Detect, Shortcut lens, Stress test, Results. Predictions come from Code/inference.py
(the selected run's own checkpoint, view, crop and threshold); preprocessing from etl.views; results from the
analysis outputs under <OF_DATA>/analysis.
"""
import json

import streamlit as st

import app_utils as U

st.set_page_config(page_title="OpenFake generalization", layout="wide")
st.title("Cross-generator generalization on OpenFake")
st.write("Explore how a detector trained on some image generators handles generators it has never seen.")

run_dir = U.select_run()
U.mock_banner(run_dir)

st.subheader("Pages")
st.markdown(
    "- **Detect**: upload an image, see exactly what the model receives, and the selected run's prediction.\n"
    "- **Shortcut lens**: the file's metadata (format, size, JPEG settings), the metadata-only classifier's verdict "
    "on it, and the CNN's verdict on the same file.\n"
    "- **Stress test**: downscale or JPEG-compress the image and re-score it live (a demonstration on one image).\n"
    "- **Results**: the report's figures and tables, each marked complete, partial, preliminary, exploratory or "
    "provisional."
)
if not U.queue_all_done():
    st.info("Training is still running (queue.log has no ALL DONE): results are preliminary.")

if run_dir is not None:
    st.subheader("Selected run")
    card = U.read_card(run_dir)
    info = U.run_info(run_dir)
    metrics_path = run_dir / "metrics.json"
    try:
        metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    except (OSError, ValueError):
        metrics = {}
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Backbone", info.get("backbone") or card.get("backbone", "?"))
    c2.metric("Experiment", f"{info.get('experiment') or '?'} / {info.get('family') or '?'}")
    c3.metric("Seed / protocol", f"{info.get('seed', '?')} / {info.get('protocol', '?')}")
    c4.metric("Threshold tau", f"{card['tau']:.3f}" if isinstance(card.get("tau"), (int, float)) else "?")
    c5.metric("Checkpoint", "yes" if U.has_checkpoint(run_dir) else "no")
    auroc = metrics.get("dev_auroc")
    st.caption(f"`{run_dir}` | status: {info['status']} | head: {info.get('head', '?')} | dev AUROC "
               + (f"{auroc:.4f}" if isinstance(auroc, (int, float)) else "n/a"))
