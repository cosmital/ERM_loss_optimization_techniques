"""Five-fold ridge diagnostics and convex fits using only signed kernel matrices."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh
from scipy.optimize import brentq

from .losses import inverse, logistic_derivatives


@dataclass
class Fold:
    gram: np.ndarray
    cross: np.ndarray
    eigenvalues: np.ndarray
    energy: np.ndarray
    projected: np.ndarray
    response: np.ndarray

    @classmethod
    def build(cls, fitting, validation):
        m = len(fitting)
        gram = fitting @ fitting.T / m
        cross = validation @ fitting.T / m
        eigenvalues, vectors = eigh(gram)
        projected = cross @ vectors
        # All directions enter the traces. These are feature-only functionals,
        # invariant to the row signs. No principal subspace is selected.
        energy = (projected**2).mean(axis=0)
        return cls(
            gram, cross, eigenvalues.clip(min=0), energy, projected, vectors.sum(axis=0)
        )

    def square(self, t, lam):
        """Scaled squared loss. The signed response vector consists of ones."""

        def equation(r):
            return 2 * (1 - t) / np.mean(1 / (self.eigenvalues + r)) + 2 * t * r - lam

        if equation(1e-13) >= 0:
            raise ValueError("no positive square-loss scale")
        r = brentq(equation, 1e-13, lam, xtol=1e-15)
        z = 1 / (self.eigenvalues + r)
        q = self.energy @ (z * z)
        margins = self.projected @ (self.response * z)
        return np.mean((margins - 1) ** 2) / (1 + (1 - t) * q)

    def fit(self, lam, width, shift=0.0, k=None, start=None):
        """Newton solve for training margins. Return held-out and training margins."""
        if width <= 0:
            raise ValueError("positive width required")

        def derivatives(score):
            if k is None:
                return logistic_derivatives(score, width, shift)
            return inverse(score, width, k)[1:]

        n = len(self.gram)
        score = np.zeros(n) if start is None else start.copy()
        for _ in range(55):
            prob, h = derivatives(score)
            residual = score - self.gram @ prob / lam
            norm = np.linalg.norm(residual)
            if norm < (2.0e-8 if k is None else 2.0e-9):
                return self.cross @ prob / lam, score
            diag = np.sqrt(h / lam)
            mat = (self.gram * diag) * diag[:, None]
            mat[np.diag_indices(n)] += 1
            solved = cho_solve(
                cho_factor(mat, check_finite=False), diag * residual, check_finite=False
            )
            step = residual - self.gram @ (diag * solved)
            scale = 1.0
            for _ in range(35):
                trial = score - scale * step
                p, _ = derivatives(trial)
                if np.linalg.norm(trial - self.gram @ p / lam) < norm * (
                    1 - 1e-4 * scale
                ):
                    score = trial
                    break
                scale *= 0.5
            else:
                raise ArithmeticError("calibration line search failed")
        raise ArithmeticError("calibration fit did not converge")


class Sample:
    """Five equally sized blocks in input order, each used once for validation."""

    def __init__(self, signed):
        if len(signed) < 5 or len(signed) % 5:
            raise ValueError("use a multiple of five calibration examples")
        v = len(signed) // 5
        self.m = len(signed) - v
        self.folds = []
        for j in range(5):
            order = np.roll(np.arange(len(signed)), j * v)
            self.folds.append(Fold.build(signed[order[:-v]], signed[order[-v:]]))
        self.e = np.concatenate([fold.eigenvalues for fold in self.folds])
        self.energy = np.concatenate([fold.energy for fold in self.folds]) / len(
            self.folds
        )

    def scalars(self, r, lam):
        # h = 1 - tr(FK)/m and q = ||VK||_F^2/v, pooled across folds.
        z = 1 / (self.e + r)
        h = r * z.mean()
        nu = lam * z.mean()
        return (1 - h) / nu, nu, self.energy @ (z * z)

    def r_of_nu(self, nu, lam):
        if lam * np.mean(1 / (self.e + 1.0e-14)) <= nu:
            raise ValueError("initial curvature outside trace range")
        return brentq(
            lambda r: lam * np.mean(1 / (self.e + r)) - nu,
            1.0e-14,
            lam / nu + 1.0e-12,
            xtol=1.0e-14,
        )

    def margins(self, lam, width, *, shift=0.0, k=None, warm=None):
        vals = []
        starts = []
        for j, fold in enumerate(self.folds):
            held_out, fit = fold.fit(
                lam, width, shift, k, None if warm is None else warm[j]
            )
            vals.append(held_out)
            starts.append(fit)
        return np.concatenate(vals), starts
