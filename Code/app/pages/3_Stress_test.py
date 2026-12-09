"""Stress test: downscale and/or JPEG-compress the uploaded image and re-score it live with the selected run.

Downscaling uses etl.views' resampler on the whole image before the run's own view; JPEG uses data.gpu_aug.jpeg
(the evaluation's function) on the cropped model input, as evaluation does. This is an interactive demonstration on
one image, not an experiment result: the dataset-level resize robustness experiment was cancelled, and the report's
JPEG results (E4) come from analysis.figures."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # Code/app, for app_utils

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import app_utils as U  # noqa: E402
from etl import views  # noqa: E402

E4_QUALITIES = [95, 85, 75, 60, 50]   # the qualities scripts/run_experiments.sh evaluates

st.set_page_config(page_title="Stress test", layout="wide")
st.title("Stress test")
run_dir = U.select_run()
U.mock_banner(run_dir)

image = U.image_input("stress")
if image is None:
    st.info("Upload an image to stress-test it.")
    st.stop()
if run_dir is None:
    st.info("Select a run in the sidebar.")
    st.stop()

data, _ = image
img = views.load_rgb(data)
crop = U.eval_crop(run_dir)
detector, reason = U.load_detector(run_dir)
if detector is None:
    st.warning(f"No predictions: {reason}")
    st.stop()

c1, c2 = st.columns(2)
factor = c1.slider("Downscale factor (whole image, before the view)", 0.25, 1.0, 1.0, 0.05)
use_jpeg = c2.checkbox("Apply JPEG compression", value=False)
quality = c2.slider("JPEG quality", 10, 100, 75, 5, disabled=not use_jpeg)

try:
    base_view = detector.prepare(img)
except ValueError as e:
    st.error(f"This image cannot be scored by this run ({e}).")
    st.stop()
try:
    stressed_view = detector.prepare(U.downscale(img, factor))
except ValueError:
    st.error(f"At factor {factor:.2f} the image is smaller than the run's 256 px view. Use a larger factor.")
    st.stop()
base = U.center(base_view, crop)
stressed = U.center(stressed_view, crop)
if use_jpeg:
    try:
        stressed = U.jpeg_eval(stressed, quality)
    except Exception as e:  # noqa: BLE001 -- torchvision JPEG unavailable
        st.error(f"JPEG compression is unavailable here ({type(e).__name__}: {e}).")
        st.stop()

label = f"downscale x{factor:.2f}" + (f", JPEG q{quality}" if use_jpeg else "")
c1, c2 = st.columns(2)
c1.image(base, caption="Model input, unchanged", width=crop)
c2.image(stressed, caption=f"Model input, {label}", width=crop)

results, reason = U.score_arrays(detector, run_dir, [base, stressed])
if results is None:
    st.error(reason)
    st.stop()
orig, new = results
st.subheader("Prediction")
st.dataframe(pd.DataFrame([
    {"Input": "unchanged", "P(fake)": round(orig["p_fake"], 3), "Verdict": "Fake" if orig["is_fake"] else "Real"},
    {"Input": label, "P(fake)": round(new["p_fake"], 3), "Verdict": "Fake" if new["is_fake"] else "Real"},
]), hide_index=True)
delta = new["p_fake"] - orig["p_fake"]
st.markdown(f"P(fake) changes by **{delta:+.3f}** (threshold tau {orig['tau']:.3f})"
            + ("; **the verdict flips**." if new["is_fake"] != orig["is_fake"] else "; the verdict is unchanged."))

if st.checkbox("JPEG sweep at the E4 qualities (this image, no downscaling)"):
    try:
        inputs = [base] + [U.jpeg_eval(base, q) for q in E4_QUALITIES]
    except Exception as e:  # noqa: BLE001
        st.error(f"JPEG compression is unavailable here ({type(e).__name__}: {e}).")
        st.stop()
    sweep, reason = U.score_arrays(detector, run_dir, inputs)
    if sweep is None:
        st.error(reason)
    else:
        table = pd.DataFrame({"JPEG quality": ["unchanged", *map(str, E4_QUALITIES)],
                              "P(fake)": [round(s["p_fake"], 3) for s in sweep]})
        st.line_chart(table.set_index("JPEG quality"))
        st.dataframe(table, hide_index=True)

st.caption(f"Run `{orig['run_id']}` on {U.app_device()}. A demonstration on one image, not an experiment result: "
           "the dataset-level resize robustness experiment (C x0.75 / x0.5) was cancelled, and the report's JPEG "
           "results are on the Results page. JPEG here uses the evaluation's own function on the CPU (libjpeg); "
           "evaluation ran it on the GPU (nvJPEG), so values can differ slightly.")
