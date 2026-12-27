"""Read MNIST, and make slightly bent copies of the digits for training."""
import gzip
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _read(name, header):
    with gzip.open(ROOT / "data" / f"{name}.gz") as f:
        return np.frombuffer(f.read(), np.uint8, offset=header)


def load(part):
    """part is 'train' or 't10k'. Images come back as (n, 784), from 0 to 1."""
    x = _read(f"{part}-images-idx3-ubyte", 16).reshape(-1, 784)
    y = _read(f"{part}-labels-idx1-ubyte", 8).astype(np.int64)
    return x.astype(np.float32) / 255, y


def augment(x, rng):
    """Randomly rotate, resize, slant and shift every digit a little."""
    out = np.empty_like(x)
    angle = np.deg2rad(rng.uniform(-14, 14, len(x)))
    scale = rng.uniform(0.86, 1.12, len(x))
    slant = rng.uniform(-0.18, 0.18, len(x))
    shift = rng.uniform(-1.8, 1.8, (len(x), 2))
    centre = np.array([13.5, 13.5])
    for i, image in enumerate(x.reshape(-1, 28, 28)):
        c, s = np.cos(angle[i]) * scale[i], np.sin(angle[i]) * scale[i]
        a = np.array([[c, -s + slant[i]], [s, c]])
        matrix = np.column_stack([a, centre - a @ centre + shift[i]])
        out[i] = cv2.warpAffine(image, matrix, (28, 28)).ravel()
    return out
