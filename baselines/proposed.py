"""The proposed method (Algorithm 1) and the original procedure of the first E2 run.

The isolated-only ablation (argmax of R_iso, no concurrent probes) needs no separate run:
analysis/stats.py takes it from the R_iso logged by `select` and reads its throughput from E1
(paper Section III-F)."""
from pcb.calibrate import calibrate


def select(sess, ctx, protocol="revised"):
    log = calibrate(sess, protocol=protocol)
    ctx["t_cal_pcb"] = log["t_cal"]  # the trial-and-error baseline gets the same time budget
    return {"n_p": log["n_p"], "n_t": log["n_t"], "mode": sess.mode, "tuning_s": log["t_cal"], "log": log}


def select_v1(sess, ctx):
    return select(sess, ctx, protocol="v1")
