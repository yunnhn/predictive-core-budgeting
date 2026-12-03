"""Algorithm 1: Predictive Core Budgeting, predict-then-verify (paper Sections III-D and III-E).

protocol="revised" (default, the paper's Algorithm 1):
    P probes at {1, ceil(N/4), ceil(N/2), N-1}, T probes at {1, ceil(N/4), ceil(N/2), N-1} (n_t <= N-1 whenever n_p >= 1; n_p = 0 is measured directly),
    USL fit (Eq. 3), isolated ranking by R_iso = min(P^, T^) (Eq. 4), candidate set
    C = top-3 by R_iso  U  {0, ceil(N/4), ceil(N/2), ceil(3N/4)}, concurrent probes of C,
    then the two neighbours of the best observed split; the highest R_obs is selected.
protocol="v1": the original procedure of the first E2 run (Amdahl fit, P at {1, 2, ceil(N/2)},
    T at {1, ceil(N/2), N}, only the top 3 plus n_p = 0 verified). Kept to reproduce that run.
"""
import functools
import math
import time

import numpy as np
import psutil

from .fit import Curve, USLCurve

PROTOCOLS = {
    "revised": dict(SP=lambda N: [1, math.ceil(N / 4), math.ceil(N / 2), N - 1],
                    ST=lambda N: [1, math.ceil(N / 4), math.ceil(N / 2), N - 1],
                    grid=lambda N: [0, math.ceil(N / 4), math.ceil(N / 2), math.ceil(3 * N / 4)],
                    curve=USLCurve, warm=2.0, window=5.0, reps=1, k=3, neighbours=True),
    "v1": dict(SP=lambda N: [1, 2, math.ceil(N / 2)], ST=lambda N: [1, math.ceil(N / 2), N],
               grid=lambda N: [0], curve=Curve, warm=2.0, window=5.0, reps=1, k=3, neighbours=False),
}
PROTOCOLS["minimal"] = PROTOCOLS["v1"]  # name used in the first E2 log


def _ranked(values: dict, tie=0.01):
    """Sort n_p by value, descending; values within `tie` (relative) prefer the smaller n_p."""

    def cmp(a, b):
        va, vb = values[a], values[b]
        if abs(va - vb) <= tie * max(va, vb):
            return a - b
        return -1 if va > vb else 1

    return sorted(values, key=functools.cmp_to_key(cmp))


def select_best(values: dict, tie=0.01):
    best = max(values.values())
    return min(n for n, v in values.items() if v >= (1 - tie) * best)


def calibrate(sess, protocol="revised", tie=0.01, mem_frac=0.8, k=None):
    p = PROTOCOLS[protocol]
    N = sess.N
    k = k or p["k"]
    sess.snapshot()
    t0 = time.perf_counter()
    log = {"protocol": protocol, "N": N}
    probes = []  # per-probe wall time and worker start-up, to split t_cal into its parts

    def concurrent(n_p):
        rs = [sess.measure(n_p, N - n_p, sess.mode, p["warm"], p["window"], train=True) for _ in range(p["reps"])]
        sess.restore()
        for r in rs:
            probes.append({"phase": "concurrent", "n_p": n_p, "wall_s": r["wall_s"], "startup_s": r["startup_s"]})
        return float(np.mean([r["X"] for r in rs])), rs

    if N <= 4:  # few splits: measure them all directly
        R_obs = {}
        for n_p in range(N):
            R_obs[n_p], _ = concurrent(n_p)
        n_sel = max(R_obs, key=R_obs.get)
        log.update(shortcut=True, R_obs=R_obs)
    else:
        SP = sorted(set(min(max(1, n), N - 1) for n in p["SP"](N)))
        ST = sorted(set(min(max(1, n), N) for n in p["ST"](N)))
        P, T, worker_rss = {}, {}, 0
        for n in SP:
            ta = time.perf_counter()
            rs = [sess.iso_P(n, p["warm"], p["window"]) for _ in range(p["reps"])]
            probes.append({"phase": "P", "n": n, "wall_s": time.perf_counter() - ta,
                           "startup_s": float(np.mean([r["startup_s"] for r in rs]))})
            P[n] = float(np.mean([r["X"] for r in rs]))
            if n == 1:
                worker_rss = max(r["worker_rss"] for r in rs)
        for n in ST:
            ta = time.perf_counter()
            rs = [sess.iso_T(n, p["warm"], p["window"]) for _ in range(p["reps"])]
            probes.append({"phase": "T", "n": n, "wall_s": time.perf_counter() - ta, "startup_s": 0.0})
            T[n] = float(np.mean([r["X"] for r in rs]))
        sess.restore()
        Pc, Tc = p["curve"](P), p["curve"](T)
        avail = psutil.virtual_memory().available
        feasible = [n for n in range(1, N) if n * worker_rss <= mem_frac * avail]
        R_iso = {n: min(Pc(n), Tc(N - n)) for n in feasible}
        ranked = _ranked(R_iso, tie)
        top = ranked[:k]
        grid = [n for n in p["grid"](N) if n == 0 or n in feasible]
        cand = list(dict.fromkeys(top + grid))  # ordered, no duplicates
        R_obs = {}
        for n_p in cand:
            R_obs[n_p], _ = concurrent(n_p)
        neighbours = []
        if p["neighbours"]:
            b = max(R_obs, key=R_obs.get)
            for nb in (b - 1, b + 1):
                if 0 <= nb <= N - 1 and nb not in R_obs and (nb == 0 or nb in feasible):
                    R_obs[nb], _ = concurrent(nb)
                    neighbours.append(nb)
        if protocol == "revised":
            n_sel = max(R_obs, key=R_obs.get)  # highest R_obs (Algorithm 1, line 8)
        else:
            n_sel = select_best(R_obs, tie)  # v1 rule
        eta = {n: R_obs[n] / R_iso[n] for n in R_obs if n >= 1}  # logged unclipped (Eq. 5)
        log.update(shortcut=False, S_P=SP, S_T=ST, P=P, T=T, fit_P=Pc.to_dict(), fit_T=Tc.to_dict(),
                   worker_rss=worker_rss, feasible=feasible, R_iso=R_iso, ranked=ranked, top=top, grid=grid,
                   candidates=cand, neighbours=neighbours, R_obs=R_obs, eta=eta,
                   extrapolated=[n for n in R_obs if n >= 1 and (Pc.extrapolated(n) or Tc.extrapolated(N - n))])
    sess.restore()
    log.update(n_p=n_sel, n_t=N - n_sel, t_cal=time.perf_counter() - t0, probes=probes)
    return log
