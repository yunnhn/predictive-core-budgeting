"""Manual trial-and-error with the same time budget as the proposed method.

Concurrent probes at n_p = 2, 4, 8 (values outside [1, N-1] skipped; paper Table IV);
the budget t_cal of the proposed method on the same machine and cell is shared equally among
as many probes as fit with at least 6 s each (2 s warm-up + 4 s window); the best one is kept."""
import time

ORDER = [2, 4, 8]
MIN_PROBE_S = 6.0


def select(sess, ctx):
    N = sess.N
    budget_s = ctx.get("t_cal_pcb") or ctx.get("manual_budget_s", 90.0)
    order = [n for n in ORDER if 1 <= n <= N - 1]
    # budget_s is wall-clock; measure() multiplies durations by time_scale, so convert back.
    min_probe_wall = MIN_PROBE_S * sess.time_scale
    k = max(1, min(len(order), int(budget_s // min_probe_wall)))
    per = (budget_s / k) / sess.time_scale
    warm = min(2.0, per / 3)
    t0 = time.perf_counter()
    R, last_wall = {}, 0.0
    for n_p in order[:k]:
        elapsed = time.perf_counter() - t0
        # wall-clock budget is binding (worker start-up included): stop before overrunning it
        if R and elapsed + max(last_wall, per * sess.time_scale) > budget_s:
            break
        t1 = time.perf_counter()
        R[n_p] = sess.measure(n_p, N - n_p, sess.mode, warm, per - warm)["X"]
        last_wall = time.perf_counter() - t1
        sess.restore()
    n_sel = max(R, key=R.get)
    return {"n_p": n_sel, "n_t": N - n_sel, "mode": sess.mode, "tuning_s": time.perf_counter() - t0,
            "log": {"budget_s": budget_s, "tried": R}}
