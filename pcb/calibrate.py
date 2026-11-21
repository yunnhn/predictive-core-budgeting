"""Algorithm 1: Predictive Core Budgeting, predict-then-verify (paper Sections III-F to III-J)."""
import functools
import math
import time

import numpy as np
import psutil

from .fit import Curve

PROTOCOLS = {
    # S_P, S_T as functions of N; warm-up, window, repetitions, number of verified candidates
    "minimal": dict(SP=lambda N: [1, 2, math.ceil(N / 2)], ST=lambda N: [1, math.ceil(N / 2), N],
                    warm=2.0, window=5.0, reps=1, k=3, p0=False),
    "reliable": dict(SP=lambda N: [1, math.ceil(N / 4), math.ceil(N / 2), N - 1],
                     ST=lambda N: [1, math.ceil(N / 4), math.ceil(N / 2), N],
                     warm=3.0, window=10.0, reps=2, k=5, p0=True),
}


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


def calibrate(sess, protocol="minimal", tie=0.01, mem_frac=0.8, k=None):
    p = PROTOCOLS[protocol]
    N = sess.N
    k = k or p["k"]
    sess.snapshot()
    t0 = time.perf_counter()
    log = {"protocol": protocol, "N": N}

    def concurrent(n_p):
        rs = [sess.measure(n_p, N - n_p, sess.mode, p["warm"], p["window"], train=True) for _ in range(p["reps"])]
        sess.restore()
        return float(np.mean([r["X"] for r in rs])), rs

    if N <= 4:  # few splits: measure them all directly
        R_obs = {}
        for n_p in range(N):
            R_obs[n_p], _ = concurrent(n_p)
        n_sel = select_best(R_obs, tie)
        log.update(shortcut=True, R_obs=R_obs)
    else:
        SP = sorted(set(min(max(1, n), N - 1) for n in p["SP"](N)))
        ST = sorted(set(min(max(1, n), N) for n in p["ST"](N)))
        P, T, worker_rss = {}, {}, 0
        for n in SP:
            rs = [sess.iso_P(n, p["warm"], p["window"]) for _ in range(p["reps"])]
            P[n] = float(np.mean([r["X"] for r in rs]))
            if n == 1:
                worker_rss = max(r["worker_rss"] for r in rs)
        for n in ST:
            rs = [sess.iso_T(n, p["warm"], p["window"]) for _ in range(p["reps"])]
            T[n] = float(np.mean([r["X"] for r in rs]))
        sess.restore()
        Pc, Tc = Curve(P), Curve(T)
        avail = psutil.virtual_memory().available
        feasible = [n for n in range(1, N) if n * worker_rss <= mem_frac * avail]
        R_iso = {n: min(Pc(n), Tc(N - n)) for n in feasible}
        cand = _ranked(R_iso, tie)[:k]
        R_obs = {}
        for n_p in cand + [0]:
            R_obs[n_p], _ = concurrent(n_p)
        eta = {n: R_obs[n] / R_iso[n] for n in cand}  # logged unclipped (Eq. 6)
        n_sel = select_best(R_obs, tie)
        log.update(shortcut=False, S_P=SP, S_T=ST, P=P, T=T, fit_P=Pc.to_dict(), fit_T=Tc.to_dict(),
                   worker_rss=worker_rss, feasible=feasible, R_iso=R_iso, candidates=cand, R_obs=R_obs,
                   eta=eta, eta_bar=float(min(1.0, np.median(list(eta.values())))),
                   extrapolated=[n for n in cand if Pc.extrapolated(n) or Tc.extrapolated(N - n)])
        if p["p0"]:  # sequential model of n_p = 0 (Eq. 7), diagnostic only
            P0 = sess.measure(0, N, sess.mode, p["warm"], p["window"], train=False)["X"]
            log.update(P0=P0, R0_seq=1.0 / (1.0 / P0 + 1.0 / Tc(N)))
    sess.restore()
    log.update(n_p=n_sel, n_t=N - n_sel, t_cal=time.perf_counter() - t0)
    return log
