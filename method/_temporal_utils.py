from __future__ import annotations

import numpy as np


def temporal_id_score(
    features: np.ndarray,
    metric: str = "second_order_l2",
    lookback: int = 3,
    reduce: str = "mean",
    cov_reg: float = 1e-3,
) -> np.ndarray:
    """Causal temporal consistency score from feature distances.

    Returns negative distances (higher is more temporally consistent).
    """
    n = int(features.shape[0])
    if n <= 1:
        return np.zeros(n, dtype=np.float32)

    metric = str(metric).lower()
    reduce = str(reduce).lower()
    lookback = max(int(lookback), 1)

    out = np.zeros(n, dtype=np.float32)
    out[0] = 0.0

    if metric == "second_order_l2":
        out[1] = -float(np.linalg.norm(features[1] - features[0]))
        if n >= 3:
            sec_back = features[2:] - 2.0 * features[1:-1] + features[:-2]
            out[2:] = -np.linalg.norm(sec_back, axis=1).astype(np.float32)
        return out

    for t in range(1, n):
        hist = features[max(0, t - lookback) : t]
        if hist.shape[0] == 0:
            continue

        dist = _distance_to_history(
            current=features[t],
            history=hist,
            metric=metric,
            reduce=reduce,
            cov_reg=cov_reg,
        )
        out[t] = -float(dist)

    return out


def _reduce_distances(dists: np.ndarray, reduce: str) -> float:
    if reduce == "mean":
        return float(np.mean(dists))
    if reduce == "min":
        return float(np.min(dists))
    if reduce == "max":
        return float(np.max(dists))
    if reduce == "median":
        return float(np.median(dists))
    raise ValueError(f"Unknown temporal distance reducer: {reduce}")


def _distance_to_history(
    current: np.ndarray,
    history: np.ndarray,
    metric: str,
    reduce: str,
    cov_reg: float,
) -> float:
    eps = 1e-8

    if metric == "mahalanobis":
        if history.shape[0] <= 1:
            return float(np.linalg.norm(current - history[-1]))
        mu = history.mean(axis=0)
        centered = history - mu
        cov = np.cov(centered, rowvar=False).astype(np.float32)
        cov = cov + float(cov_reg) * np.eye(cov.shape[0], dtype=np.float32)
        inv_cov = np.linalg.pinv(cov).astype(np.float32)
        delta = (current - mu).astype(np.float32)
        d2 = float(delta @ inv_cov @ delta)
        return float(np.sqrt(max(d2, 0.0)))

    cur = current[None, :]
    h = history
    diff = h - cur

    if metric == "euclidean":
        dists = np.linalg.norm(diff, axis=1)
    elif metric == "manhattan":
        dists = np.sum(np.abs(diff), axis=1)
    elif metric == "cosine":
        h_norm = np.linalg.norm(h, axis=1)
        c_norm = float(np.linalg.norm(current))
        denom = np.maximum(h_norm * c_norm, eps)
        cos_sim = np.sum(h * current[None, :], axis=1) / denom
        dists = 1.0 - np.clip(cos_sim, -1.0, 1.0)
    elif metric == "correlation":
        h_center = h - h.mean(axis=1, keepdims=True)
        c_center = current - current.mean()
        h_norm = np.linalg.norm(h_center, axis=1)
        c_norm = float(np.linalg.norm(c_center))
        denom = np.maximum(h_norm * c_norm, eps)
        corr = np.sum(h_center * c_center[None, :], axis=1) / denom
        dists = 1.0 - np.clip(corr, -1.0, 1.0)
    elif metric == "canberra":
        denom = np.abs(h) + np.abs(cur)
        dists = np.sum(np.abs(diff) / np.maximum(denom, eps), axis=1)
    elif metric == "braycurtis":
        num = np.sum(np.abs(diff), axis=1)
        den = np.sum(np.abs(h) + np.abs(cur), axis=1)
        dists = num / np.maximum(den, eps)
    else:
        raise ValueError(f"Unknown temporal distance metric: {metric}")

    return _reduce_distances(dists.astype(np.float32), reduce=reduce)
