"""Ablation (b) of reviewer V2 comment [18]: the verification half of Algorithm 1 without the prediction half.

Concurrent probes at the coarse grid n_p in {0, ceil(N/4), ceil(N/2), ceil(3N/4)}, then at the two neighbours
of the best observed split, with the same W = 2 s, M = 5 s as PCB; the highest throughput is kept.
No isolated P/T probes and no fitted curves. If this reaches the same regret as PCB, the isolated
phase adds cost but no value. With N <= 4 every split is probed, as in Algorithm 1.
"""
import time

from pcb.calibrate import PROTOCOLS


def select(sess, ctx):
    p = PROTOCOLS["revised"]
    N = sess.N
    sess.snapshot()
    t0 = time.perf_counter()
    R, probes = {}, []

    def probe(n_p):
        r = sess.measure(n_p, N - n_p, sess.mode, p["warm"], p["window"])
        sess.restore()
        R[n_p] = r["X"]
        probes.append({"phase": "concurrent", "n_p": n_p, "wall_s": r["wall_s"], "startup_s": r["startup_s"]})

    if N <= 4:
        grid = list(range(N))
    else:
        grid = list(dict.fromkeys(min(max(0, n), N - 1) for n in p["grid"](N)))
    for n_p in grid:
        probe(n_p)
    neighbours = []
    if N > 4:
        b = max(R, key=R.get)
        for nb in (b - 1, b + 1):
            if 0 <= nb <= N - 1 and nb not in R:
                probe(nb)
                neighbours.append(nb)
    n_sel = max(R, key=R.get)
    sess.restore()
    t = time.perf_counter() - t0
    return {"n_p": n_sel, "n_t": N - n_sel, "mode": sess.mode, "tuning_s": t,
            "log": {"protocol": "grid_only", "grid": grid, "neighbours": neighbours, "R_obs": R,
                    "probes": probes, "t_cal": t}}
