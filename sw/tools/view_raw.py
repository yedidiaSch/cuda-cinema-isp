"""Preview a CRVD raw TIFF (float32, 12-bit values) as a viewable PNG.

Usage:
    .venv/bin/python tools/view_raw.py <file.tiff> [--zoom X Y] [--open]

Writes into ./previews/: <name>_preview.png (whole frame, gray Bayer)
and, with --zoom, <name>_zoom.png (24x16 pixels at X,Y blown up so you can see the GBRG grid).
"""
import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np

BLACK, WHITE = 240, 4095


def to_8bit(raw: np.ndarray) -> np.ndarray:
    v = np.clip((raw.astype(np.float32) - BLACK) / (WHITE - BLACK), 0, 1)
    return (v ** (1 / 2.2) * 255).astype(np.uint8)  # gamma so the dark linear data is visible


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", type=Path)
    ap.add_argument("--zoom", nargs=2, type=int, metavar=("X", "Y"))
    ap.add_argument("--out", type=Path, default=Path("previews"))
    ap.add_argument("--open", action="store_true", help="open the result in the image viewer")
    a = ap.parse_args()

    raw = cv2.imread(str(a.file), cv2.IMREAD_UNCHANGED)
    print(f"{a.file.name}: {raw.dtype} {raw.shape} min {raw.min():.0f} max {raw.max():.0f}")
    a.out.mkdir(exist_ok=True)
    stem = f"{a.file.parent.parent.name}_{a.file.parent.name}_{a.file.stem.split('_')[0]}"
    outs = [a.out / f"{stem}_preview.png"]
    cv2.imwrite(str(outs[0]), to_8bit(raw))

    if a.zoom:
        x, y = (v - v % 2 for v in a.zoom)  # keep the crop aligned to the 2x2 Bayer cell
        crop = to_8bit(raw[y:y + 16, x:x + 24])
        outs.append(a.out / f"{stem}_zoom_{x}_{y}.png")
        cv2.imwrite(str(outs[1]), cv2.resize(crop, None, fx=30, fy=30, interpolation=cv2.INTER_NEAREST))

    for o in outs:
        print("wrote", o)
    if a.open:
        subprocess.Popen(["eog", *map(str, outs)])


if __name__ == "__main__":
    main()
