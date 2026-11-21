"""AUTOTUNE-style tuning (an adaptation of the principle, NOT tf.data's AUTOTUNE).

Runtime tuning of the data side only: start at n_p = 1 with computation threads left at the
PyTorch default; every 10 s window raise n_p by one while window throughput improves by at
least 2%; stop at the first non-improvement. Count-only mode. Tuning time is counted."""
import time

from pcb import DEFAULT_THREADS

WINDOW_S = 10.0
GAIN = 0.02


def select(sess, ctx):
    N = sess.N
    t0 = time.perf_counter()
    hist = {}
    n_p, best = 1, None
    while n_p <= N - 1:
        X = sess.measure(n_p, DEFAULT_THREADS, "count", 3.0, WINDOW_S)["X"]
        hist[n_p] = X
        if best is not None and X < (1 + GAIN) * hist[best]:
            break
        best = n_p
        n_p += 1
    sess.restore()
    return {"n_p": best, "n_t": DEFAULT_THREADS, "mode": "count", "tuning_s": time.perf_counter() - t0,
            "log": {"windows": hist}}
