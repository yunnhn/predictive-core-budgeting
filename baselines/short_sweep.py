"""Short sweep (paper Table IV): a concurrent probe at every n_p in 0..N-1 with W = 2 s, M = 5 s;
the split with the highest throughput is kept. Tests whether prediction is needed at all (RQ2)."""
import time

WARM_S, WINDOW_S = 2.0, 5.0


def select(sess, ctx):
    N = sess.N
    t0 = time.perf_counter()
    R = {}
    for n_p in range(N):
        R[n_p] = sess.measure(n_p, N - n_p, sess.mode, WARM_S, WINDOW_S)["X"]
        sess.restore()
    n_sel = max(R, key=R.get)
    return {"n_p": n_sel, "n_t": N - n_sel, "mode": sess.mode, "tuning_s": time.perf_counter() - t0,
            "log": {"R_obs": R}}
