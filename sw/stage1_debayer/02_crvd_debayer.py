"""Stage 1.2-1.3: real IMX385 raw video (CRVD dataset) -> color video.

CRVD facts (from the dataset README):
    Bayer pattern GBRG, black level 240, white level 4095 (12-bit in 16-bit TIFF).

Pipeline per frame:
    raw uint16 -> black level -> demosaic -> white balance (gray world) -> gamma -> uint8

Usage:
    python 02_crvd_debayer.py <folder_with_tiffs> [out.mp4] [--fps 20]
"""
import argparse
import re
import time
from pathlib import Path

import cv2
import numpy as np

BLACK, WHITE = 240, 4095
# OpenCV's Bayer names are offset by one pixel from the sensor's: sensor GBRG == cv2 "GR".
CV_GBRG = cv2.COLOR_BayerGR2BGR


def natural_key(p: Path):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.name)]


def load_raw(path: Path) -> np.ndarray:
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.ndim != 2:
        raise ValueError(f"{path}: expected single-channel raw, got {None if raw is None else raw.shape}")
    return raw


def normalize(raw: np.ndarray) -> np.ndarray:
    """Black level subtract, scale 12-bit to full 16-bit range."""
    f = (raw.astype(np.float32) - BLACK) / (WHITE - BLACK)
    return (np.clip(f, 0, 1) * 65535).astype(np.uint16)


def bilinear_gbrg(raw16: np.ndarray) -> np.ndarray:
    """Hand-written bilinear demosaic for GBRG (row0: G B, row1: R G). Returns BGR float 0..1."""
    f = raw16.astype(np.float32) / 65535
    r = np.zeros_like(f); g = np.zeros_like(f); b = np.zeros_like(f)
    g[0::2, 0::2] = f[0::2, 0::2]
    b[0::2, 1::2] = f[0::2, 1::2]
    r[1::2, 0::2] = f[1::2, 0::2]
    g[1::2, 1::2] = f[1::2, 1::2]
    k_g = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]], np.float32) / 4
    k_rb = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float32) / 4
    conv = lambda x, k: cv2.filter2D(x, -1, k, borderType=cv2.BORDER_REFLECT_101)
    return np.dstack([conv(b, k_rb), conv(g, k_g), conv(r, k_rb)])


def finish(bgr: np.ndarray, gains: np.ndarray, gamma: float = 2.2) -> np.ndarray:
    """White balance + gamma -> uint8 for display."""
    out = np.clip(bgr * gains, 0, 1) ** (1 / gamma)
    return (out * 255 + 0.5).astype(np.uint8)


def gray_world_gains(bgr: np.ndarray) -> np.ndarray:
    means = bgr.reshape(-1, 3).mean(0)
    return (means[1] / np.maximum(means, 1e-6)).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("out", type=Path, nargs="?", default=Path("crvd_out.mp4"))
    ap.add_argument("--fps", type=float, default=20)
    ap.add_argument("--mine", action="store_true", help="use the hand-written bilinear instead of OpenCV")
    args = ap.parse_args()

    files = sorted(args.folder.rglob("*.tif*"), key=natural_key)
    if not files:
        raise SystemExit(f"no .tif/.tiff under {args.folder}")
    first = load_raw(files[0])
    print(f"{len(files)} frames, {first.shape[1]}x{first.shape[0]}, dtype {first.dtype}, "
          f"min {first.min()} max {first.max()}")

    writer = None
    gains = None
    t_demosaic = 0.0
    for i, path in enumerate(files):
        raw16 = normalize(load_raw(path))
        t = time.perf_counter()
        if args.mine:
            bgr = bilinear_gbrg(raw16)
        else:
            bgr = cv2.cvtColor(raw16, CV_GBRG).astype(np.float32) / 65535
        t_demosaic += time.perf_counter() - t
        if gains is None:  # fix white balance from the first frame so it doesn't flicker
            gains = gray_world_gains(bgr)
            print("white-balance gains (B,G,R):", np.round(gains, 3))
        img = finish(bgr, gains)
        if writer is None:
            h, w = img.shape[:2]
            writer = cv2.VideoWriter(str(args.out), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
            cv2.imwrite(str(args.out.with_suffix(".png")), img)
        writer.write(img)
    writer.release()
    n = len(files)
    print(f"demosaic: {t_demosaic / n * 1000:.2f} ms/frame ({n / t_demosaic:.0f} fps) "
          f"[{'mine' if args.mine else 'opencv'}]")
    print(f"wrote {args.out} and {args.out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
