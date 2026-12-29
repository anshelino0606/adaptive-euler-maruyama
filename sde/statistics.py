"""Statistics of finite, independent samples. No silent sample filtering."""

import numpy as np


def observable(x, name):
    x = np.asarray(x)
    if name == "cos":
        return np.cos(x[..., 0])
    if name == "energy":
        return np.sum(x * x, axis=-1)
    if name == "mean":
        return x[..., 0]
    raise ValueError(name)


def summary(x):
    x = np.asarray(x, float)
    if len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Need at least two finite observations.")
    return float(np.mean(x)), float(np.std(x, ddof=1) / np.sqrt(len(x)))


def slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    mask = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    if mask.sum() < 2:
        return float("nan")
    return float(np.polyfit(np.log(x[mask]), np.log(y[mask]), 1)[0])
