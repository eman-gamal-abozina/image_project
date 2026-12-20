"""
filters.py
All image-processing logic, copied from the project notebook (img project.ipynb).
The filter functions are intentionally identical to the notebook versions.
"""
import math
import numpy as np
import cv2
from skimage.metrics import peak_signal_noise_ratio, structural_similarity, mean_squared_error


# ----------------------------------------------------------------------
# Preprocessing (grayscale)
# ----------------------------------------------------------------------
def img_to_grayscale(img, kind: str = "Average"):
    """Same logic as the notebook, but takes an already-decoded BGR image
    (the notebook reads it from a path with cv2.imread)."""
    if kind not in ("Average", "Weighted_luminance"):
        raise ValueError(f"kind must be 'Average' or 'Weighted_luminance', got {kind!r}")
    if img is None:
        raise FileNotFoundError("Could not read image")
    if img.ndim == 2:  # already grayscale
        return img.astype(np.uint8)
    img = img[:, :, :3]  # drop alpha channel if present
    if kind == "Average":
        gray = img.mean(axis=2)
    else:
        b, g, r = img[:, :, 0], img[:, :, 1], img[:, :, 2]
        gray = 0.299 * r + 0.587 * g + 0.114 * b
    return np.round(gray).astype(np.uint8)


def load_uploaded_image(file_bytes):
    """Decode uploaded bytes and convert with Weighted_luminance (as in the notebook)."""
    arr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Could not decode the uploaded image")
    return img_to_grayscale(img, "Weighted_luminance")


# ----------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------
def evaluate(pred, target):
    pred = pred.astype(np.uint8)
    target = target.astype(np.uint8)
    mse = mean_squared_error(target, pred)
    psnr = peak_signal_noise_ratio(target, pred, data_range=255)
    ssim = structural_similarity(target, pred, data_range=255)
    return mse, psnr, ssim


# ----------------------------------------------------------------------
# Histogram Equalization
# ----------------------------------------------------------------------
def histogram_equalization(img):
    hist = np.bincount(img.ravel(), minlength=256)  # n(r)
    hist = hist / hist.sum()  # P(r)
    cdf = np.cumsum(hist)
    res = np.round(255 * cdf)
    return res.astype(np.uint8)[img]


# ----------------------------------------------------------------------
# CLAHE
# ----------------------------------------------------------------------
def CLAHE_cv(img, clip_limit=2.0, tile_grid=(8, 8)):
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    return clahe.apply(img)


# ----------------------------------------------------------------------
# Gamma Correction
# ----------------------------------------------------------------------
def GammaCorrection(img, gamma):
    lut = np.round(255 * (np.arange(256) / 255) ** gamma).astype(np.uint8)
    return lut[img]


# ----------------------------------------------------------------------
# Unsharp Masking
# ----------------------------------------------------------------------
def UnsharpMasking(img, sigma=1.0, amount=1.0):
    img_f = img.astype(np.float32)
    smooth = cv2.GaussianBlur(img_f, (0, 0), sigma)
    mask = img_f - smooth
    out = img_f + amount * mask
    return np.clip(out, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------
# Wiener Filtering
# ----------------------------------------------------------------------
def GaussianPSF(sigma):
    size = int(6 * sigma + 1) | 1
    c = size // 2
    psf = np.zeros((size, size))
    for x in range(size):
        for y in range(size):
            psf[x, y] = math.exp(-((x - c)**2 + (y - c)**2) / (2 * sigma**2))
    return psf / psf.sum()


def MotionPSF(length, angle):
    size = int(length) | 1
    psf = np.zeros((size, size), np.float32)
    psf[size // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((size // 2, size // 2), angle, 1.0)
    psf = cv2.warpAffine(psf, M, (size, size))
    return psf / psf.sum()


def WienerFilter(img, sigma=1.0, K=0.01, pad=20, motion_length=15,
                 motion_angle=30, psf_type='gussian'):
    h, w = img.shape
    padded = np.pad(img.astype(np.float64), pad, mode='reflect')
    hp, wp = padded.shape
    if psf_type == 'motion':
        psf = MotionPSF(motion_length, motion_angle)
    else:
        psf = GaussianPSF(sigma)
    kh, kw = psf.shape
    psf_full = np.zeros((hp, wp))
    psf_full[:kh, :kw] = psf
    psf_full = np.roll(psf_full, (-(kh // 2), -(kw // 2)), axis=(0, 1))

    G = np.fft.fft2(padded)
    H = np.fft.fft2(psf_full)
    F_hat = np.conj(H) / (np.abs(H) ** 2 + K) * G
    restored = np.real(np.fft.ifft2(F_hat))[pad:pad + h, pad:pad + w]

    return np.clip(np.round(restored), 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------
# Gaussian Filtering (manual)
# ----------------------------------------------------------------------
def GaussianKernel(sigma):
    size = int(6 * sigma + 1) | 1
    c = size // 2
    k = [math.exp(-((x - c)**2) / (2 * sigma**2)) for x in range(size)]
    s = sum(k)
    return [v / s for v in k]


def GaussianFilter_manual(img, sigma):
    k = GaussianKernel(sigma)
    r = len(k) // 2
    h, w = img.shape

    # pass 1: horizontal
    tmp = np.zeros((h, w))
    for i in range(h):
        for j in range(w):
            total = 0.0
            for t in range(len(k)):
                jj = min(max(j + t - r, 0), w - 1)
                total += img[i, jj] * k[t]
            tmp[i, j] = total

    # pass 2: vertical
    out = np.zeros((h, w), dtype=np.uint8)
    for i in range(h):
        for j in range(w):
            total = 0.0
            for t in range(len(k)):
                ii = min(max(i + t - r, 0), h - 1)
                total += tmp[ii, j] * k[t]
            out[i, j] = min(max(int(round(total)), 0), 255)
    return out


# ----------------------------------------------------------------------
# Median Filtering (manual)
# ----------------------------------------------------------------------
def MedianFilter_manual(img, ksize):
    r = ksize // 2
    h, w = img.shape
    out = np.zeros((h, w), dtype=np.uint8)
    for i in range(h):
        for j in range(w):
            values = []
            for x in range(-r, r + 1):
                for y in range(-r, r + 1):
                    ii = min(max(i + x, 0), h - 1)  # clamp = replicate border
                    jj = min(max(j + y, 0), w - 1)
                    values.append(img[ii, jj])
            values.sort()
            out[i, j] = values[len(values) // 2]  # middle value
    return out


# ----------------------------------------------------------------------
# Combination of filters
# ----------------------------------------------------------------------
def apply_combination(img, steps):

    out = img.copy()

    for method, params in steps:

        if method == "median":
            out = MedianFilter_manual(out, params)

        elif method == "gaussian":
            out = GaussianFilter_manual(out, params)

        elif method == "unsharp":
            out = UnsharpMasking(out, *params)

        elif method == "gamma":
            out = GammaCorrection(out, params)

        elif method == "clahe":
            clip, grid = params
            out = CLAHE_cv(
                out,
                clip_limit=clip,
                tile_grid=(grid, grid)
            )

    return out
