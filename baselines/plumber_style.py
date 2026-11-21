"""Plumber-style allocation (an adaptation of the principle, NOT the Plumber system).

Plumber assigns cores to pipeline stages with a linear program that assumes linear scaling.
Reduced to two stages (data preparation and training): measure P(1) and T(1), assume
X(n) = X(1) n, and choose the n_p that equalizes the two rates:
    P(1) n_p = T(1) (N - n_p)  ->  n_p = N T(1) / (P(1) + T(1)), rounded, clipped to [1, N-1].
No concurrent verification and no contention factor."""
import time


def select(sess, ctx):
    N = sess.N
    t0 = time.perf_counter()
    P1 = sess.iso_P(1)["X"]
    T1 = sess.iso_T(1)["X"]
    sess.restore()
    n_p = int(round(N * T1 / (P1 + T1)))
    n_p = min(max(1, n_p), N - 1)
    return {"n_p": n_p, "n_t": N - n_p, "mode": sess.mode, "tuning_s": time.perf_counter() - t0,
            "log": {"P1": P1, "T1": T1}}
