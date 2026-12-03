"""Stage 1.1: synthetic Bayer mosaic + hand-written bilinear demosaic vs OpenCV.

Usage:
    python 01_numpy_debayer.py [image_or_video]     # no arg -> synthetic test image

Writes out_*.png next to this script and prints PSNR + timing.
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).parent


def load_rgb(src: str | None) -> np.ndarray:
    """Return an HxWx3 uint8 BGR frame (OpenCV order)."""
    if src is None:
        h, w = 480, 640
        y, x = np.mgrid[0:h, 0:w]
        img = np.zeros((h, w, 3), np.uint8)
        img[..., 0] = (x * 255 / w).astype(np.uint8)
        img[..., 1] = (y * 255 / h).astype(np.uint8)
        img[..., 2] = ((np.sin(x / 7.0) * np.cos(y / 11.0) + 1) * 127).astype(np.uint8)
        cv2.circle(img, (w // 2, h // 2), 100, (255, 255, 255), 3)
        return img
    cap = cv2.VideoCapture(src)
    ok, frame = cap.read()
    if not ok:
        frame = cv2.imread(src)
    if frame is None:
        sys.exit(f"cannot read {src}")
    return frame


def mosaic_rggb(bgr: np.ndarray) -> np.ndarray:
    """Simulate an RGGB sensor: keep one channel per pixel."""
    h, w, _ = bgr.shape
    raw = np.zeros((h, w), bgr.dtype)
    raw[0::2, 0::2] = bgr[0::2, 0::2, 2]  # R
    raw[0::2, 1::2] = bgr[0::2, 1::2, 1]  # G (on R rows)
    raw[1::2, 0::2] = bgr[1::2, 0::2, 1]  # G (on B rows)
    raw[1::2, 1::2] = bgr[1::2, 1::2, 0]  # B
    return raw


def conv3(img: np.ndarray, k: np.ndarray) -> np.ndarray:
    return cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REFLECT_101)


def bilinear_rggb(raw: np.ndarray) -> np.ndarray:
    """Classic bilinear demosaic: split into sparse planes, convolve each."""
    h, w = raw.shape
    f = raw.astype(np.float32)
    r = np.zeros_like(f); g = np.zeros_like(f); b = np.zeros_like(f)
    r[0::2, 0::2] = f[0::2, 0::2]
    g[0::2, 1::2] = f[0::2, 1::2]
    g[1::2, 0::2] = f[1::2, 0::2]
    b[1::2, 1::2] = f[1::2, 1::2]

    k_g = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]], np.float32) / 4
    k_rb = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float32) / 4

    out = np.dstack([conv3(b, k_rb), conv3(g, k_g), conv3(r, k_rb)])
    return np.clip(out, 0, 255).astype(np.uint8)


def psnr(a: np.ndarray, b: np.ndarray, crop: int = 2) -> float:
    a = a[crop:-crop, crop:-crop].astype(np.float64)
    b = b[crop:-crop, crop:-crop].astype(np.float64)
    mse = np.mean((a - b) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255**2 / mse)


def bench(fn, *args, n=20):
    fn(*args)
    t = time.perf_counter()
    for _ in range(n):
        res = fn(*args)
    return res, (time.perf_counter() - t) / n * 1000


def main():
    gt = load_rgb(sys.argv[1] if len(sys.argv) > 1 else None)
    raw = mosaic_rggb(gt)

    mine, t_mine = bench(bilinear_rggb, raw)
    # OpenCV names Bayer patterns by the 2nd row/col; RGGB sensor -> COLOR_BayerBG2BGR
    cv_bl, t_cv = bench(cv2.cvtColor, raw, cv2.COLOR_BayerBG2BGR)
    cv_ea, t_ea = bench(cv2.cvtColor, raw, cv2.COLOR_BayerBG2BGR_EA)

    print(f"frame {gt.shape[1]}x{gt.shape[0]}")
    print(f"{'method':<22}{'PSNR dB':>10}{'ms/frame':>10}")
    for name, img, t in [("numpy bilinear (mine)", mine, t_mine),
                         ("opencv bilinear", cv_bl, t_cv),
                         ("opencv edge-aware", cv_ea, t_ea)]:
        print(f"{name:<22}{psnr(gt, img):>10.2f}{t:>10.2f}")

    cv2.imwrite(str(OUT / "out_raw.png"), raw)
    cv2.imwrite(str(OUT / "out_mine.png"), mine)
    cv2.imwrite(str(OUT / "out_opencv_ea.png"), cv_ea)


if __name__ == "__main__":
    main()
