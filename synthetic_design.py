"""Shared functional design and fixed evaluation bank."""

import numpy as np


def expit(v):
    return 1.0 / (1.0 + np.exp(-np.clip(v, -35.0, 35.0)))


# ----------------------------------------------------------------------
# Functional design
# ----------------------------------------------------------------------
T = 100
grid = np.linspace(0.0, 1.0, T)
trap_w = np.ones(T) / (T - 1)
trap_w[0] *= 0.5
trap_w[-1] *= 0.5

K_BASIS = 25
_j = np.arange(1, K_BASIS + 1)
_basis_scale = np.sqrt(2.0) / ((_j - 0.5) * np.pi)
_basis_phi = np.sqrt(2.0) * np.sin(np.outer((_j - 0.5) * np.pi, grid))


def make_curves(n, rng):
    """Generate n Brownian-type curves from a truncated sine expansion."""
    xi = rng.standard_normal((n, K_BASIS)) * _basis_scale
    return xi @ _basis_phi


def distance_bank(X, E):
    """All pairwise L2 distances from rows of X to rows of E."""
    qx = (X ** 2) @ trap_w
    qe = (E ** 2) @ trap_w
    cross = (X * trap_w[None, :]) @ E.T
    d2 = qx[:, None] + qe[None, :] - 2.0 * cross
    return np.sqrt(np.maximum(d2, 0.0))


def score_s(X):
    return np.trapezoid(X * np.sin(2.0 * np.pi * grid)[None, :], grid, axis=1)


def score_z(X):
    return np.trapezoid(X * grid[None, :], grid, axis=1)


def m_operator(X):
    s = score_s(X)
    return np.sin(2.0 * s) + 0.5 * s


def pi_from_z(z):
    # Exactly 0.01 + 0.94 * expit(0.45 - 9 z).
    return 0.01 + 0.94 * expit(0.45 - 9.0 * z)


def pi_operator(X):
    return pi_from_z(score_z(X))


# ----------------------------------------------------------------------
# Kernel and local linear estimator
# ----------------------------------------------------------------------
def kernel(u):
    return np.maximum(np.where((u >= 0.0) & (u <= 1.0), 1.0 - u, 0.0), 0.0)


# ----------------------------------------------------------------------
# Fixed evaluation bank
# ----------------------------------------------------------------------
def make_eval_bank(n_eval=40):
    r = np.random.default_rng(2024)
    xi = r.standard_normal((n_eval, K_BASIS)) * _basis_scale
    return xi @ _basis_phi


EVAL = make_eval_bank(40)
EVAL_M = m_operator(EVAL)


