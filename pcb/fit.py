"""Scalability curves (paper Section III-D).

USLCurve (revised method, Eq. 3): Universal Scalability Law with X1 fixed by the n = 1 probe.
Curve (original procedure "v1", kept to reproduce the first E2 run): Amdahl-type
X(n) = X1 n / (1 + f (n - 1)), f in [0, 1], with piecewise-linear fallback when e_max > 0.10 or
the measured throughput falls as n grows. Linear X1 n is used only by the Plumber-style baseline.
"""
import numpy as np


class Curve:
    def __init__(self, points: dict, e_max_limit=0.10, fall_tol=0.02):
        self.n = np.array(sorted(points), dtype=float)
        self.x = np.array([points[k] for k in sorted(points)], dtype=float)
        if 1 not in points:
            raise ValueError("the curve needs a measurement at n = 1")
        self.X1 = float(points[1])
        self.kind, self.f = "amdahl", None
        if len(self.n) >= 2:
            grid = np.linspace(0.0, 1.0, 1001)
            pred = self.X1 * self.n[None, :] / (1.0 + grid[:, None] * (self.n[None, :] - 1.0))
            err = ((np.log(self.x)[None, :] - np.log(pred)) ** 2).sum(axis=1)
            self.f = float(grid[int(err.argmin())])
        else:
            self.f = 0.0
        self.e_max = float(np.max(np.abs(self.x - self._amdahl(self.n)) / self.x))
        falls = bool(np.any(np.diff(self.x) < -fall_tol * self.x[:-1]))
        if self.e_max > e_max_limit or falls:
            self.kind = "interp"
        self.falls = falls

    def _amdahl(self, n):
        n = np.asarray(n, dtype=float)
        return self.X1 * n / (1.0 + self.f * (n - 1.0))

    def __call__(self, n):
        if self.kind == "amdahl":
            return float(self._amdahl(n))
        return float(np.interp(n, self.n, self.x))  # flat beyond the last measured point

    def extrapolated(self, n):
        return n > self.n.max() or n < self.n.min()

    def to_dict(self):
        return {"kind": self.kind, "X1": self.X1, "f": self.f, "e_max": self.e_max, "falls": self.falls,
                "points": dict(zip(self.n.astype(int).tolist(), self.x.tolist()))}


class USLCurve:
    """Revised method (paper Eq. 3): X(n) = X1 n / (1 + s (n - 1) + k n (n - 1)), s, k >= 0.

    X1 is the throughput measured at n = 1; s and k are fitted by least squares on the logarithms
    of the other probe points. If the largest relative residual exceeds 10%, the curve is replaced
    by piecewise-linear interpolation between the measured points. The probe sets reach N - 1 (P)
    and N (T), so no split needs extrapolation."""

    def __init__(self, points: dict, e_max_limit=0.10):
        from scipy.optimize import least_squares

        if 1 not in points:
            raise ValueError("the curve needs a measurement at n = 1")
        self.n = np.array(sorted(points), dtype=float)
        self.x = np.array([points[k] for k in sorted(points)], dtype=float)
        self.X1 = float(points[1])
        self.kind, self.sigma, self.kappa = "usl", 0.0, 0.0
        m = self.n > 1
        if m.sum() >= 1:
            nn, lx = self.n[m], np.log(self.x[m])

            def res(p):
                return lx - np.log(self.X1 * nn / (1.0 + p[0] * (nn - 1.0) + p[1] * nn * (nn - 1.0)))

            best = None
            for s0, k0 in ((0.0, 0.0), (0.1, 0.0), (0.5, 0.01), (0.05, 0.05), (1.0, 0.1)):
                r = least_squares(res, [s0, k0], bounds=([0.0, 0.0], [np.inf, np.inf]))
                if best is None or r.cost < best.cost:
                    best = r
            self.sigma, self.kappa = float(best.x[0]), float(best.x[1])
        self.e_max = float(np.max(np.abs(self.x - self._usl(self.n)) / self.x))
        if self.e_max > e_max_limit:
            self.kind = "interp"

    def _usl(self, n):
        n = np.asarray(n, dtype=float)
        return self.X1 * n / (1.0 + self.sigma * (n - 1.0) + self.kappa * n * (n - 1.0))

    def __call__(self, n):
        if self.kind == "usl":
            return float(self._usl(n))
        return float(np.interp(n, self.n, self.x))

    def extrapolated(self, n):
        return n > self.n.max() or n < self.n.min()

    def to_dict(self):
        return {"kind": self.kind, "X1": self.X1, "sigma": self.sigma, "kappa": self.kappa, "e_max": self.e_max,
                "points": dict(zip(self.n.astype(int).tolist(), self.x.tolist()))}


def linear(X1):
    """Plumber-style assumption: throughput grows linearly with cores."""
    return lambda n: X1 * n
