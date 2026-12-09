"""Shortcut lens: the uploaded file's header features, the E3.1 metadata-only classifier's verdict on them
(no pixels), and the CNN's verdict on the same file when a trained run and Code/inference.py are available."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # Code/app, for app_utils

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import app_utils as U  # noqa: E402
from common import paths  # noqa: E402
from etl.header_feats import header_features  # noqa: E402

st.set_page_config(page_title="Shortcut lens", layout="wide")
st.title("Shortcut lens")
run_dir = U.select_run()
U.mock_banner(run_dir)

image = U.image_input("shortcut")
if image is None:
    st.info("Upload an image to inspect its file metadata.")
    st.stop()

data, _ = image
hf = header_features(data)
if not hf["header_ok"]:
    st.error("Could not read this file's header.")
    st.stop()

w, h = hf["width"], hf["height"]
rows = {
    "Format": hf["fmt"],
    "Width x height": f"{w} x {h}",
    "Megapixels": f"{w * h / 1e6:.2f}",
    "Width and height divisible by 64": "yes" if w % 64 == 0 and h % 64 == 0 else "no",
    "File size (KB)": f"{hf['file_bytes'] / 1024:.0f}",
    "Bits per pixel": f"{hf['file_bytes'] * 8 / (w * h):.2f}",
    "JPEG quality (estimate)": hf["jpeg_quality"] if hf["jpeg_quality"] is not None else "n/a",
    "Chroma subsampling": hf["jpeg_subsampling"] or "n/a",
    "EXIF present": "yes" if hf["has_exif"] else "no",
    "ICC profile present": "yes" if hf["has_icc"] else "no",
}
st.dataframe(pd.DataFrame({"Feature": list(rows), "Value": [str(v) for v in rows.values()]}),
             hide_index=True)

st.subheader("Metadata-only classifier (E3.1)")
model, meta, error = U.load_metadata_model()
meta_result = None
if error:
    st.warning(error)
else:
    meta_result, error = U.metadata_verdict(model, meta, data)  # original upload bytes
    if error:
        st.warning(error)
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Metadata P(fake)", f"{meta_result['p_fake']:.3f}")
        c2.metric("Saved threshold tau", f"{meta_result['tau']:.3f}")
        c3.metric("Metadata verdict", "Fake" if meta_result["is_fake"] else "Real")
        kind = "MOCK classifier (synthetic)" if meta.get("mock") else "E3.1 classifier"
        n_train = meta.get("n_train")
        trained = f"{n_train:,} {meta.get('train_pool', 'core_train')} rows" if isinstance(n_train, int) else "core_train"
        st.caption(f"{kind}: uses only the file header (format, size, JPEG settings, EXIF/ICC), never pixels. "
                   f"Trained on {trained} with scikit-learn {meta.get('sklearn')}. The verdict says whether the "
                   "file's metadata resembles OpenFake's real or fake images, not what the image shows.")

st.subheader("Comparison with the CNN")
cnn, reason = U.cnn_verdict(run_dir, data)
if cnn is None:
    st.info(reason)
else:
    rows = []
    if meta_result is not None:
        rows.append({"Model": "Metadata only", "Source": "MOCK (synthetic)" if meta.get("mock") else "E3.1 classifier",
                     "P(fake)": round(meta_result["p_fake"], 3), "tau": round(meta_result["tau"], 3),
                     "Verdict": "Fake" if meta_result["is_fake"] else "Real"})
    rows.append({"Model": "CNN", "Source": f"MOCK run (synthetic): {cnn['run_id']}" if U.is_mock(run_dir)
                 else f"run {cnn['run_id']}", "P(fake)": round(cnn["p_fake"], 3), "tau": round(cnn["tau"], 3),
                 "Verdict": "Fake" if cnn["is_fake"] else "Real"})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    if meta_result is None:
        st.caption("Only the CNN verdict is available, so there is nothing to compare.")
    elif meta_result["is_fake"] == cnn["is_fake"]:
        st.markdown(f"The models **agree**: both say {'Fake' if cnn['is_fake'] else 'Real'}.")
    else:
        st.markdown(f"The models **disagree**: metadata says {'Fake' if meta_result['is_fake'] else 'Real'}, "
                    f"the CNN says {'Fake' if cnn['is_fake'] else 'Real'}.")

summary = paths.RESULTS_DIR / "header_summary_core_train.csv"
if summary.exists():
    with st.expander("For comparison: header statistics of the training split (core_train)"):
        st.dataframe(pd.read_csv(summary), hide_index=True)
