"""Detect: upload an image, see exactly what the model receives (the run's own view, then the evaluation center
crop), and the selected run's live prediction from Code/inference.py. No prediction is shown without the run's
own checkpoint: there is no fallback to another run or to mock numbers."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # Code/app, for app_utils

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import app_utils as U  # noqa: E402
from etl import views  # noqa: E402

st.set_page_config(page_title="Detect", layout="wide")
st.title("Detect")
run_dir = U.select_run()
U.mock_banner(run_dir)

image = U.image_input("detect")
if image is None:
    st.info("Upload an image to see what the model receives and the selected run's prediction.")
    st.stop()
if run_dir is None:
    st.info("Select a run in the sidebar.")
    st.stop()

data, _ = image
img = views.load_rgb(data)
crop = U.eval_crop(run_dir)
view_name = U.run_view(run_dir)
detector, reason = U.load_detector(run_dir)
try:
    view = detector.prepare(img) if detector is not None else U.model_view(run_dir, img)
except ValueError as e:
    st.error(f"This image cannot be scored by this run ({e}): its {view_name} view needs at least 256 x 256 px "
             "without upscaling, the same rule the dataset pipeline uses.")
    st.stop()

c1, c2, c3 = st.columns(3)
c1.image(img, caption=f"Uploaded ({img.width} x {img.height})", width=320)
c2.image(view, caption=f"{view_name} view (256 x 256), etl.views", width=256)
c3.image(U.center(view, crop), caption=f"Model input: center {crop} x {crop}", width=crop)

st.subheader("Prediction")
if detector is None:
    st.warning(f"No prediction: {reason}")
    st.stop()


def result_row(r: dict, info: dict) -> dict:
    return {"Run": r["run_id"] + (" (MOCK)" if r["mock"] else ""), "Backbone": info.get("backbone"),
            "Status": "ready" if info["ready"] else info["status"], "P(fake)": round(r["p_fake"], 3),
            "tau": round(r["tau"], 3), "Verdict": "Fake" if r["is_fake"] else "Real"}


results, reason = U.score_arrays(detector, run_dir, [view])
if results is None:
    st.error(reason)
    st.stop()
r, info = results[0], U.run_info(run_dir)
c1, c2, c3 = st.columns(3)
c1.metric("P(fake)", f"{r['p_fake']:.3f}")
c2.metric("Threshold tau (dev set)", f"{r['tau']:.3f}")
c3.metric("Verdict", "Fake" if r["is_fake"] else "Real")
st.caption(f"Run `{r['run_id']}` ({info.get('backbone')}, view {view_name}, seed {info.get('seed')}, "
           f"{info.get('head')}), on {U.app_device()} ({U.app_threads()} threads). Same preprocessing, crop and "
           "threshold as the evaluation.")

if r["top"]:
    st.markdown("**Most likely source** (attribution head)")
    st.dataframe(pd.DataFrame(r["top"], columns=["Class", "Probability"]).round(3), hide_index=True)
    if r["p_unknown_gen"] is not None:
        st.caption(f"P(unknown generator) = {r['p_unknown_gen']:.3f}. Open-set use of this score is exploratory "
                   "until its evaluation protocol is confirmed.")
else:
    st.caption("Binary-only run: no attribution head.")

other = "convnext_tiny" if info.get("backbone") == "resnet50" else "resnet50"
twin = U.matching_run(run_dir, other)
if twin is not None and st.checkbox(f"Also score with the matching {other} run ({twin.name})"):
    r2, reason2 = U.score_image(twin, img)
    if r2 is None:
        st.warning(f"No {other} prediction: {reason2}")
    else:
        st.dataframe(pd.DataFrame([result_row(r, info), result_row(r2, U.run_info(twin))]), hide_index=True)
elif twin is None:
    st.caption(f"No ready {other} run with the same split, seed, protocol and head to compare with.")
