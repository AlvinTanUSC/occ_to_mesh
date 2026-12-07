"""Legendre polynomial tables on [-1, 1]."""

import numpy as np


def legendre_table(x: np.ndarray, n_max: int) -> np.ndarray:
    """P_0..P_{n_max} evaluated at x."""
    x = np.asarray(x, dtype=np.float64)
    out = np.empty(x.shape + (n_max + 1,), dtype=np.float64)
    out[..., 0] = 1.0
    if n_max >= 1:
        out[..., 1] = x
    for k in range(1, n_max):
        out[..., k + 1] = ((2 * k + 1) * x * out[..., k] - k * out[..., k - 1]) / (k + 1)
    return out


def legendre_antiderivative_table(x: np.ndarray, n_max: int) -> np.ndarray:
    """Q_0..Q_{n_max} evaluated at x, with Q_k(-1) = 0. Shape x.shape + (n_max + 1,)."""
    P = legendre_table(x, n_max + 1)
    out = np.empty(P.shape[:-1] + (n_max + 1,), dtype=np.float64)
    out[..., 0] = np.asarray(x, dtype=np.float64) + 1.0
    k = np.arange(1, n_max + 1)
    out[..., 1:] = (P[..., 2:] - P[..., :-2]) / (2 * k + 1)
    return out


def legendre_norm_factors(n_max: int) -> np.ndarray:
    """c_k = (2k + 1) / 2 for k = 0..n_max."""
    return (2.0 * np.arange(n_max + 1) + 1.0) / 2.0
