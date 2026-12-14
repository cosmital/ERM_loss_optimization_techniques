"""Scalar matching and held-out risk correction for binary ridge ERM."""

from functools import lru_cache

import numpy as np
from scipy.optimize import brentq, root
from scipy.special import expit, ndtr, owens_t, roots_legendre

from .losses import ROOT2PI, logistic, pdf


@lru_cache(None)
def rule(nodes):
    x, w = roots_legendre(nodes)
    return (x + 1) / 2, w / 2


def logistic_transfer(margins, d):
    """Shifted logistic risk from calibration margins and a variance gap."""
    if not np.isfinite(d) or d < 0:
        raise ValueError("invalid variance gap")
    if d < 1.0e-9:
        return logistic(margins).mean()
    # Cap the largest Fourier amplification at sqrt(number of held-out scores).
    limit = min(12.0, np.sqrt(np.log(len(margins)) / d))
    x, w = rule(96)
    omega = x * limit
    cosine = np.cos(omega[:, None] * margins).mean(axis=1)
    values = (1 - cosine * np.exp(0.5 * d * omega**2)) / (
        omega * np.sinh(np.pi * omega)
    )
    return -0.5 * margins.mean() + np.sum(w * limit * values)


def moreau_logistic(v, b, k, c):
    """Negative derivative p and curvature of the logistic Moreau envelope."""
    lo = v.copy()
    hi = v + k
    for _ in range(44):
        u = (lo + hi) * 0.5
        p = expit((c - u) / b)
        left = u - v < k * p
        lo = np.where(left, u, lo)
        hi = np.where(left, hi, u)
    h = p * (1 - p)
    return p, h / (b + k * h)


def fixed_target(sample, n, lam, initial):
    """Approximate the prescribed logistic target by two-moment matching."""
    t = sample.m / n
    if t == 1:
        # No extrapolation. Cross-validation works even if the trace initialization fails.
        margins, _ = sample.margins(lam, 1.0)
        raw = logistic(margins).mean()
        return {"forecast": raw, "raw": raw, "d": 0.0, "b": 1.0, "shift": 0.0}, None

    warm = None

    def equations(par, full=False):
        nonlocal warm
        r, b = par
        if not np.isfinite(par).all() or r <= 0 or b < 0.005:
            raise ValueError("outside moment domain")
        k, nu, q = sample.scalars(r, lam)
        c = (1 - t) * k / 2
        margins, warm = sample.margins(lam, b, shift=c, warm=warm)
        p, curvature = moreau_logistic(margins, b, k, c)
        D = q / (1 + q) / nu**2
        A = D * np.mean(p * p)
        # Plug-in midpoint of the forward variance bounds, used as an approximation.
        lo = (1 - t) * A / (1 - t * D * nu**2)
        if t * D * np.mean(curvature**2) >= 1:
            raise ValueError("unstable variance equation")
        hi = (1 - t) * A / (1 - t * D * np.mean(curvature**2))
        d = (hi + lo) / 2
        required = np.pi**2 / 3 + t * k + (t * k) ** 2 / 12
        actual = np.pi**2 / 3 * b * b + k * b + k * k / 12 + d
        residual = np.log([nu / curvature.mean(), actual / required])
        if not full:
            return residual
        if not np.isfinite(residual).all() or abs(residual).max() > 1.0e-5:
            raise ValueError("no accurate moment root")
        if not 0 <= d <= A + 1e-10:
            raise ValueError("gap outside variance range")
        return {
            "forecast": logistic_transfer(margins, d),
            "raw": logistic(margins).mean(),
            "nu": nu,
            "km": k,
            "kn": t * k,
            "b": b,
            "shift": c,
            "alpha_m2": A,
            "d": d,
            "q": q,
            "r": r,
            "residual": abs(residual).max(),
        }

    if initial is None:
        r = sample.r_of_nu(0.13, lam)
        k, _, _ = sample.scalars(r, lam)
        initial = [r, 0.55 if (1 - t) * k >= 4 and lam < 0.01 else 0.75]
    solution = root(equations, initial, options={"eps": 2.0e-7, "xtol": 1.0e-6})
    return equations(solution.x, True), solution.x


def matched_calibration(sample, lam, b):
    """One curvature solve for the entire curve of constructed targets."""
    warm = None

    def equation(r, full=False):
        nonlocal warm
        k, nu, q = sample.scalars(r, lam)
        margins, warm = sample.margins(lam, b, k=k, warm=warm)
        residual = nu - pdf(margins / b).mean() / b
        return (margins, k, nu, q, residual) if full else residual

    top = 1 / (b * ROOT2PI)
    limit = ROOT2PI * b * (1 - 1e-4)
    lo = sample.r_of_nu(top, lam)
    if sample.scalars(lo, lam)[0] >= limit:
        raise ValueError("infeasible slope at calibration width")
    for frac in (0.8, 0.60, 0.45, 0.33, 0.2, 0.10, 0.05, 0.01):
        hi = sample.r_of_nu(top * frac, lam)
        boundary = sample.scalars(hi, lam)[0] > limit
        if boundary:
            hi = brentq(lambda r: sample.scalars(r, lam)[0] - limit, lo, hi)
        if equation(hi) < 0:
            break
        if boundary:
            raise ValueError("infeasible slope at curvature root")
        lo = hi
    else:
        raise ValueError("no bracket for curvature")
    r = brentq(equation, lo, hi, xtol=2.0e-10)
    v, k, nu, q, residual = equation(r, True)
    if abs(residual) > 1.0e-7:
        raise ArithmeticError("curvature residual too large")
    return v, k, nu, q, r


def joint_probability(z, b, d):
    """Bivariate Gaussian CDF at (z,z) with correlation -d/b²."""
    if not 0 <= d <= b * b:
        raise ValueError("variance gap exceeds the smoothing domain")
    if d == b * b:
        return np.maximum(0.0, 2 * ndtr(z) - 1)
    return ndtr(z) - 2 * owens_t(z, np.sqrt((b * b + d) / (b * b - d)))


def matched_target(params, b, t):
    """Estimate d by a scalar root, then construct the large-sample loss."""
    v, k, nu, q, r = params
    z = -v / b
    D = q / (1 + q) / nu**2
    A = D * np.mean(ndtr(z) ** 2)

    def equation(d):
        return d - A + t * D * np.mean(joint_probability(z, b, d))

    if t == 1 or A == 0:
        d = 0.0
    else:
        hi = min(A, b * b)
        if equation(hi) < 0:
            raise ValueError("no root in the bivariate Gaussian domain")
        d = brentq(equation, 0.0, hi)
    return {
        "forecast": logistic_transfer(v, d),
        "raw": logistic(v).mean(),
        "b": b,
        "km": k,
        "kn": t * k,
        "bn": np.sqrt(b * b + d),
        "nu": nu,
        "q": q,
        "r": r,
        "d": d,
        "alpha_m2": A,
        "residual": abs(equation(d)),
    }
