"""Shared conditioning rule for the local-linear intercept."""

import numpy as np

CONDITION_LIMIT = 1e12


def equivalent_weights(radius, weight, min_positive, axis=0):
    """Return intercept weights and fit status along the observation axis.

    Status is 0 for a local-linear fit, 1 for insufficient positive weights,
    and 2 for a singular or poorly conditioned normal matrix.
    """
    mass = weight.sum(axis=axis, keepdims=True)
    normalized = weight / np.where(mass > 0, mass, 1.0)
    mean = (normalized * radius).sum(axis=axis, keepdims=True)
    centered = radius - mean
    variance = (normalized * centered**2).sum(axis=axis, keepdims=True)
    trace = 1.0 + mean**2 + variance
    # The normalized 2x2 Gram matrix has determinant equal to this variance.
    lambda_max = (trace + np.hypot(1.0 - mean**2 - variance, 2.0 * mean)) / 2.0
    conditioned = variance > lambda_max**2 / CONDITION_LIMIT
    enough = (weight > 0).sum(axis=axis, keepdims=True) >= min_positive
    ok = enough & conditioned
    inverse = 1.0 / np.where(ok, variance, 1.0)
    coefficients = normalized * (1.0 - mean * centered * inverse)
    coefficients = np.where(ok, coefficients, 0.0)
    status = np.where(enough, np.where(conditioned, 0, 2), 1)
    return coefficients, status.squeeze(axis=axis)
