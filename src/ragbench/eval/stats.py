"""Bootstrap confidence intervals and paired comparisons (None values are dropped)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def bootstrap_ci(
    values: Sequence[float | None], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float | None, float | None, float | None]:
    x = np.array([v for v in values if v is not None], dtype=float)
    if x.size == 0:
        return None, None, None
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, x.size, size=(n_boot, x.size))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(x.mean()), float(lo), float(hi)


def paired_bootstrap(
    a: Sequence[float | None], b: Sequence[float | None], n_boot: int = 2000, seed: int = 0
) -> dict:
    """Mean of (a - b) over questions with both values, its 95% CI and a two-sided p-value."""
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if not pairs:
        return {"mean_diff": None, "lo": None, "hi": None, "p_value": None, "n": 0}
    d = np.array([x - y for x, y in pairs], dtype=float)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, d.size, size=(n_boot, d.size))].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    p = min(1.0, 2 * min(float((means <= 0).mean()), float((means >= 0).mean())))
    return {"mean_diff": float(d.mean()), "lo": float(lo), "hi": float(hi), "p_value": p,
            "n": int(d.size)}
