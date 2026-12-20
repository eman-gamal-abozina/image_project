"""
Blurred License-Plate Enhancement - Streamlit UI
Run with:  streamlit run app.py
"""
import time

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

import ocr
from filters import (
    load_uploaded_image,
    evaluate,
    histogram_equalization,
    CLAHE_cv,
    GammaCorrection,
    UnsharpMasking,
    WienerFilter,
    GaussianFilter_manual,
    MedianFilter_manual,
)

st.set_page_config(page_title="Image Enhancement Lab", layout="wide")

K_OPTIONS = [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
SLOW_FILTERS = {"Gaussian Filter (manual)", "Median Filter (manual)"}
SLOW_PIXEL_LIMIT = 150_000  # pure-python loops get slow above this


# ----------------------------------------------------------------------
# Filter registry: name -> (parameter widgets, function)
# Default values are the best parameters found in the notebook experiments.
# ----------------------------------------------------------------------
def params_histogram(key):
    st.caption("No parameters.")
    return {}


def params_clahe(key):
    clip = st.slider("Clip limit", 1.0, 10.0, 1.0, 0.5, key=f"{key}_clip")
    grid = st.select_slider("Tile grid (n x n)", options=[2, 4, 8, 16], value=8, key=f"{key}_grid")
    return {"clip_limit": clip, "tile_grid": (grid, grid)}


def params_gamma(key):
    return {"gamma": st.slider("Gamma", 0.2, 3.0, 0.8, 0.05, key=f"{key}_gamma")}


def params_unsharp(key):
    sigma = st.slider("Sigma", 0.1, 5.0, 0.5, 0.1, key=f"{key}_sigma")
    amount = st.slider("Amount", 0.0, 5.0, 0.5, 0.1, key=f"{key}_amount")
    return {"sigma": sigma, "amount": amount}


def params_wiener_gauss(key):
    sigma = st.slider("Sigma (Gaussian PSF)", 0.1, 5.0, 0.5, 0.1, key=f"{key}_sigma")
    K = st.select_slider("K", options=K_OPTIONS, value=0.001, key=f"{key}_K")
    return {"sigma": sigma, "K": K}


def params_wiener_motion(key):
    length = st.slider("Motion length", 3, 51, 31, 2, key=f"{key}_len")
    angle = st.slider("Motion angle (degrees)", 0, 180, 165, 1, key=f"{key}_ang")
    K = st.select_slider("K", options=K_OPTIONS, value=0.1, key=f"{key}_K")
    return {"K": K, "motion_length": length, "motion_angle": angle, "psf_type": "motion"}


def params_gaussian(key):
    return {"sigma": st.slider("Sigma", 0.5, 3.0, 1.0, 0.5, key=f"{key}_sigma")}


def params_median(key):
    return {"ksize": st.select_slider("Kernel size", options=[3, 5, 7], value=5, key=f"{key}_k")}


FILTERS = {
    "Histogram Equalization": (params_histogram, lambda img, **p: histogram_equalization(img)),
    "CLAHE": (params_clahe, lambda img, **p: CLAHE_cv(img, **p)),
    "Gamma Correction": (params_gamma, lambda img, **p: GammaCorrection(img, **p)),
    "Unsharp Masking": (params_unsharp, lambda img, **p: UnsharpMasking(img, **p)),
    "Wiener (Gaussian PSF)": (params_wiener_gauss, lambda img, **p: WienerFilter(img, **p)),
    "Wiener (Motion PSF)": (params_wiener_motion, lambda img, **p: WienerFilter(img, **p)),
    "Gaussian Filter (manual)": (params_gaussian, lambda img, **p: GaussianFilter_manual(img, **p)),
    "Median Filter (manual)": (params_median, lambda img, **p: MedianFilter_manual(img, **p)),
}


def describe(name, params):
    if not params:
        return name
    shown = {k: v for k, v in params.items() if k != "psf_type"}
    return f"{name} ({', '.join(f'{k}={v}' for k, v in shown.items())})"


def to_png_bytes(img):
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes() if ok else b""


# ----------------------------------------------------------------------
# Sidebar: inputs
# ----------------------------------------------------------------------
st.title("Image Enhancement Lab")
st.caption("Apply the notebook's classical filters to a blurred image and compare the result.")

with st.sidebar:
    st.header("1. Images")
    blur_file = st.file_uploader("Blurred image (required)", type=["png", "jpg", "jpeg"], key="blur")
    # sharp_file = st.file_uploader("Sharp reference (optional, enables metrics)",
                                #   type=["png", "jpg", "jpeg"], key="sharp")
    sharp_file = None

    st.header("2. Filter")
    name = st.selectbox("Filter", list(FILTERS))
    with st.container(border=True):
        params = FILTERS[name][0](f"filter_{name}")

    apply_clicked = st.button("Apply filter", type="primary", width="stretch",
                              disabled=blur_file is None)

# ----------------------------------------------------------------------
# Load images
# ----------------------------------------------------------------------
if blur_file is None:
    st.info("Upload a blurred image from the sidebar to get started.")
    st.stop()

try:
    blurred = load_uploaded_image(blur_file.getvalue())
except Exception as e:
    st.error(f"Could not read the blurred image: {e}")
    st.stop()

sharp = None
if sharp_file is not None:
    try:
        sharp = load_uploaded_image(sharp_file.getvalue())
    except Exception as e:
        st.error(f"Could not read the sharp image: {e}")

metrics_ok = sharp is not None and sharp.shape == blurred.shape
if sharp is not None and not metrics_ok:
    st.warning(f"Sharp image size {sharp.shape[::-1]} differs from blurred image size "
               f"{blurred.shape[::-1]}, so metrics are disabled.")

# Warn when pure-Python filters will be slow
h, w = blurred.shape
if name in SLOW_FILTERS and h * w > SLOW_PIXEL_LIMIT:
    st.warning(f"The image is {w}x{h}. The manual Gaussian/Median filters use pure Python loops, "
               "so they can take a while on large images.")

# ----------------------------------------------------------------------
# Apply
# ----------------------------------------------------------------------
image_id = (blur_file.name, blur_file.size)
if st.session_state.get("image_id") != image_id:
    st.session_state["image_id"] = image_id
    st.session_state.pop("result", None)

if apply_clicked:
    start = time.time()
    with st.spinner("Applying filter..."):
        out = FILTERS[name][1](blurred.copy(), **params)
    st.session_state["result"] = {
        "image": out,
        "label": describe(name, params),
        "seconds": time.time() - start,
    }

result = st.session_state.get("result")

# ----------------------------------------------------------------------
# Display
# ----------------------------------------------------------------------
if result is None:
    st.subheader("Original")
    st.image(blurred, clamp=True, width="stretch")
    st.info("Choose a filter in the sidebar and press **Apply filter**.")
    st.stop()

enhanced = result["image"]
st.success(f"{result['label']} — done in {result['seconds']:.2f}s")

cols = st.columns(3 if sharp is not None else 2)
cols[0].subheader("Original (blurred)")
cols[0].image(blurred, clamp=True, width="stretch")
cols[1].subheader("After filter")
cols[1].image(enhanced, clamp=True, width="stretch")
if sharp is not None:
    cols[2].subheader("Sharp reference")
    cols[2].image(sharp, clamp=True, width="stretch")

st.download_button("Download result (PNG)", to_png_bytes(enhanced),
                   file_name="enhanced.png", mime="image/png")

if metrics_ok:
    st.subheader("Metrics vs. sharp reference")
    base = evaluate(blurred, sharp)
    after = evaluate(enhanced, sharp)
    df = pd.DataFrame(
        {
            "MSE": [round(base[0], 2), round(after[0], 2)],
            "PSNR (dB)": [round(base[1], 2), round(after[1], 2)],
            "SSIM": [round(base[2], 4), round(after[2], 4)],
        },
        index=["Blurred (baseline)", "After filter"],
    )
    st.dataframe(df, width="stretch")
    st.caption("Lower MSE, higher PSNR and higher SSIM mean closer to the sharp reference.")

# ----------------------------------------------------------------------
# OCR (PaddleOCR) - reads the plate text from each image
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading PaddleOCR models (first run downloads them, please wait)...")
def get_reader():
    return ocr.load_reader()


st.subheader("Read the text (OCR)")
if st.button("Read text"):
    try:
        reader = get_reader()
    except ImportError:
        st.error("PaddleOCR is not installed. Run:  pip install paddlepaddle paddleocr")
    else:
        with st.spinner("Reading text..."):
            items = [("Blurred", blurred), ("After filter", enhanced)]
            if sharp is not None:
                items.append(("Sharp reference", sharp))
            result["ocr"] = [(label,) + ocr.perform_ocr(reader, img) for label, img in items]

if "ocr" in result:
    truth = st.text_input("Actual plate text (optional, to compute the error rate)")
    rows = []
    for label, text, conf in result["ocr"]:
        row = {"Image": label, "Text read": text, "Confidence": round(float(conf), 3)}
        if truth:
            row["CER"] = round(float(ocr.calculate_cer(truth, text)), 3)
            row["Exact match"] = text == truth
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    if truth:
        st.caption("CER = share of wrong characters (0 is perfect, lower is better).")

if st.checkbox("Show histograms"):
    images = [("Blurred", blurred), ("After filter", enhanced)]
    if sharp is not None:
        images.append(("Sharp", sharp))
    fig, axes = plt.subplots(1, len(images), figsize=(5 * len(images), 3.5))
    for ax, (title, img) in zip(np.atleast_1d(axes), images):
        ax.hist(img.ravel(), bins=256, range=(0, 256))
        ax.set_title(title)
        ax.set_xlabel("Intensity")
        ax.set_ylabel("Frequency")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
