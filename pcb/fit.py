"""Scalability curves (paper Section III-G).

Default: Amdahl-type X(n) = X1 n / (1 + f (n - 1)), f in [0, 1], fitted on log errors (Eq. 3-4).
Fallback: piecewise-linear interpolation with flat extension when e_max > 0.10 or the
measured throughput falls as n grows. Linear X1 n is used only by the Plumber-style baseline.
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


def linear(X1):
    """Plumber-style assumption: throughput grows linearly with cores."""
    return lambda n: X1 * n
