import numpy as np


def ade(pred_xy: np.ndarray, gt_xy: np.ndarray, horizon: int | None = None) -> np.ndarray:
    """Mean L2 error over the first `horizon` points. pred_xy [K,T,2], gt_xy [T,2] -> [K]."""
    pred_xy, gt_xy = np.asarray(pred_xy, dtype=np.float64), np.asarray(gt_xy, dtype=np.float64)
    d = np.linalg.norm(pred_xy[:, :horizon] - gt_xy[None, :horizon], axis=-1)
    return d.mean(axis=-1)


def min_ade(pred_xy: np.ndarray, gt_xy: np.ndarray, horizon: int | None = None) -> float:
    return float(ade(pred_xy, gt_xy, horizon).min())


def bootstrap_ci(
    values: np.ndarray, n_boot: int = 10000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float, float]:
    """(mean, lo, hi) percentile bootstrap over samples. Paired difference: bootstrap_ci(a - b)."""
    v = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.fromiter(
        (v[rng.integers(0, len(v), len(v))].mean() for _ in range(n_boot)), np.float64, n_boot
    )
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(v.mean()), float(lo), float(hi)
