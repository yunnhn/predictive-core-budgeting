"""The proposed method (Algorithm 1) and the isolated-only ablation."""
import time

from pcb.calibrate import calibrate
from pcb.fit import Curve


def select(sess, ctx, protocol="minimal"):
    log = calibrate(sess, protocol=protocol)
    ctx["t_cal_pcb"] = log["t_cal"]  # the manual baseline gets the same time budget
    return {"n_p": log["n_p"], "n_t": log["n_t"], "mode": sess.mode, "tuning_s": log["t_cal"], "log": log}


def select_reliable(sess, ctx):
    return select(sess, ctx, protocol="reliable")


def select_isolated_only(sess, ctx):
    """Ablation A1: argmax of the isolated prediction, no concurrent probes, no eta.
    Uses only Phases 1-2 of the minimal protocol, so it is cheaper than the full method."""
    import math

    N = sess.N
    t0 = time.perf_counter()
    if N <= 4:
        return select(sess, ctx)
    P = {n: sess.iso_P(n)["X"] for n in sorted({1, 2, math.ceil(N / 2)} & set(range(1, N)))}
    T = {n: sess.iso_T(n)["X"] for n in sorted({1, math.ceil(N / 2), N})}
    sess.restore()
    Pc, Tc = Curve(P), Curve(T)
    R = {n: min(Pc(n), Tc(N - n)) for n in range(1, N)}
    n_p = max(R, key=R.get)
    return {"n_p": n_p, "n_t": N - n_p, "mode": sess.mode, "tuning_s": time.perf_counter() - t0,
            "log": {"P": P, "T": T, "R_iso": R}}
