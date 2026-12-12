"""Experimental interaction ranking for information-screened oCSE."""

import numpy as np
from scipy.linalg import qr


def _residualize(values, conditioning):
    values = np.asarray(values, dtype=float)
    centered = values - values.mean(axis=0)
    if conditioning.size:
        z = conditioning - conditioning.mean(axis=0)
        q, r, _ = qr(z, mode="economic", pivoting=True)
        diag = np.abs(np.diag(r))
        if diag.size:
            rank = np.sum(diag > max(z.shape) * np.finfo(float).eps * diag[0])
            q = q[:, :rank]
            centered -= q @ (q.T @ centered)
    return centered


def _pair_max(values, residual):
    n, p = values.shape
    values = values - values.mean(axis=0)
    cross = values.T @ (values * residual[:, None])
    squared = values ** 2
    variance = squared.T @ squared - (values.T @ values) ** 2 / n
    denominator = np.sqrt(np.maximum(variance, 0.0) * (residual @ residual))
    scores = np.divide(
        np.abs(cross), denominator, out=np.zeros_like(cross), where=denominator > 0
    )
    np.fill_diagonal(scores, 0.0)
    return np.clip(scores.max(axis=0), 0.0, 1.0)


def joint_rescue_priority(X, Y, Z_init, endpoint):
    """Rank candidates by raw/sign pair products and marginal square features.

    This is a screening heuristic, NOT a calibrated conditional independence
    test. It assumes a scalar target and uses O(n*p**2) time and O(p**2)
    memory. Downstream single-variable oCSE may still miss pure synergy.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(Y, dtype=float).reshape(-1)
    n, p = X.shape
    if p == 0:
        return np.empty(0), np.inf
    history = np.asarray(Z_init, dtype=float).reshape(n, -1)
    z = np.column_stack((history, X[:, endpoint]))
    residual = _residualize(y, z)
    a = _residualize(X, history)
    raw = _pair_max(a, residual)
    sign = _pair_max(np.sign(a), residual)
    squares = a ** 2
    squares -= squares.mean(axis=0)
    denominator = np.linalg.norm(squares, axis=0) * np.linalg.norm(residual)
    square = np.divide(
        np.abs(squares.T @ residual),
        denominator,
        out=np.zeros(p),
        where=denominator > 0,
    )
    cutoff = np.sqrt(
        2 * np.log(max(2, 2 * p * p + p) / 0.05) / max(1, n - z.shape[1] - 2)
    )
    return np.maximum(np.maximum(raw, sign), square), float(cutoff)
