"""Convex losses on a signed margin. The additive constant sets loss(0) = 0."""

import numpy as np
from scipy.special import expit, ndtr

ROOT2PI = np.sqrt(2 * np.pi)


def logistic(margin):
    return np.logaddexp(0.0, -margin) - np.log(2.0)


def pdf(z):
    return np.exp(-0.5 * z * z) / ROOT2PI


def smooth_hinge(x, width):
    return width * pdf(x / width) - x * ndtr(-x / width)


def logistic_derivatives(score, width=1.0, shift=0.0):
    """Negative derivative and second derivative of scaled logistic loss."""
    p = expit((shift - score) / width)
    return p, p * expit((score - shift) / width) / width


def inverse(score, width, k):
    """Invert w = u + k Phi(-u/b). Return u, -loss'(w), loss''(w)."""
    if width <= 0 or not 0 <= k < ROOT2PI * width:
        raise ValueError("non-invertible matched loss")
    score = np.asarray(score, dtype=float)
    u = score - k * ndtr((0.5 * k - score) / width)
    lo, hi = score - k, score
    for _ in range(45):
        p = ndtr(-u / width)
        h = pdf(u / width) / width
        delta = u + k * p - score
        if np.abs(delta).max() < 2.0e-12:
            return u, p, h / (1 - k * h)
        lo = np.where(delta < 0, u, lo)
        hi = np.where(delta >= 0, u, hi)
        candidate = u - delta / (1 - k * h)
        u = np.where(
            (candidate < lo - 1.0e-14) | (candidate > hi + 1.0e-14),
            (lo + hi) / 2,
            candidate,
        )
    raise ArithmeticError("loss inversion did not converge")


def matched_cost(score, width, k):
    """Uncentered objective for line search."""
    u, p, _ = inverse(score, width, k)
    return smooth_hinge(u, width) - 0.5 * k * p * p


def matched_loss(score, width, k):
    return matched_cost(score, width, k) - matched_cost(0.0, width, k)
