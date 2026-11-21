"""Run one experiment from a YAML config (paper Table VI).

    python scripts/run_experiment.py --config configs/p0_pilot.yaml --machine laptop-nandana
    python scripts/run_experiment.py --config configs/smoke.yaml --quick

Experiment kinds
  sweep        P0 / E1: every split n_p = 0..N-1 (affinity mode from config, default count-only) + PyTorch default
  methods      E2 / E3c: allocation methods, each followed by an evaluation window
  online       E3b: static calibrated split vs online adaptation under a workload shift
  correctness  E4: full training with validation accuracy for given configurations
Results are appended to results/raw/<experiment>_<machine>.jsonl
"""
import argparse
import os
import platform
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from pcb import DEFAULT_THREADS  # noqa: E402  (records the default before anything changes it)

try:
    torch.set_num_interop_threads(1)  # training loop does not use inter-op parallelism (III-D)
except RuntimeError:
    pass

from baselines import METHODS  # noqa: E402
from pcb.adapt import OnlineAdapter  # noqa: E402
from pcb.calibrate import calibrate  # noqa: E402
from pcb.data import build_dataset  # noqa: E402
from pcb.envinfo import record as env_record  # noqa: E402
from pcb.session import Session  # noqa: E402
from pcb.topology import core_budget  # noqa: E402
from pcb.train import run_epochs  # noqa: E402
from pcb.utils import JsonlWriter, load_config, set_seed  # noqa: E402


def cells(cfg):
    for ds in cfg.get("datasets", ["organamnist"]):
        for w in cfg.get("workloads", ["L", "H"]):
            for m in cfg.get("models", ["resnet18"]):
                yield ds, w, m


def make_session(cfg, ds, w, m, budget, seed, args):
    return Session(ds, w, m, cfg.get("batch", {"L": 128, "H": 64})[w], budget,
                   root=cfg.get("data_root", "datasets"), n_sub=cfg.get("subset", 12800), seed=seed,
                   log_dir=cfg.get("out", "results/raw"), time_scale=0.1 if args.quick else cfg.get("time_scale", 1.0),
                   mode=cfg.get("affinity", "count"))


def run_sweep(cfg, budget, out, args):
    warm, window = cfg.get("warm", 10), cfg.get("window", 30)
    for ds, w, m in cells(cfg):
        sess = make_session(cfg, ds, w, m, budget, 0, args)
        cell = dict(dataset=ds, workload=w, model=m, N=sess.N)
        for rep in range(cfg.get("reps", 3)):
            order = list(range(sess.N))
            random.Random(rep).shuffle(order)  # randomized order (III-B)
            configs = [("default", 0, DEFAULT_THREADS, "none")] + [("split", n, sess.N - n, sess.mode) for n in order]
            for kind, n_p, n_t, mode in configs:
                sess.restore()
                # paper III-G: a run whose batch-time CV exceeds 0.25 is repeated once and both runs are kept
                for attempt in range(2):
                    r = sess.measure(n_p, n_t, mode, warm, window, seed=rep)
                    out.write({"type": "sweep", **cell, "rep": rep, "cfg": kind, "attempt": attempt, **r})
                    print(f"[sweep] {ds}/{w}/{m} rep{rep} {kind} n_p={n_p} X={r['X']:.1f} omega={r['omega']:.3f} "
                          f"cv={r['cv']:.2f}", flush=True)
                    if r["cv"] <= sess.cv_limit:
                        break
                    sess.restore()
            if cfg.get("iso_probes", False):
                for n in range(1, sess.N + 1):
                    if n < sess.N:
                        out.write({"type": "iso", **cell, "rep": rep, "probe": "P", **sess.iso_P(n, warm, window)})
                    out.write({"type": "iso", **cell, "rep": rep, "probe": "T", **sess.iso_T(n, warm, window)})
                sess.restore()
        sess.close()


def run_methods(cfg, budget, out, args):
    methods = cfg.get("methods", list(METHODS))
    for ds, w, m in cells(cfg):
        for seed in cfg.get("seeds", [0, 1, 2]):
            sess = make_session(cfg, ds, w, m, budget, seed, args)
            ctx = {"manual_budget_s": cfg.get("manual_budget_s", 90.0)}
            # pcb runs first so the manual baseline gets the same time budget; the rest in random order
            rest = [x for x in methods if x != "pcb"]
            random.Random(seed).shuffle(rest)
            for name in (["pcb"] if "pcb" in methods else []) + rest:
                set_seed(seed)
                sess.new_model(seed)
                choice = METHODS[name](sess, ctx)
                sess.restore()
                # paper III-F: the throughput of a split that E1 measured is read from the E1 table in
                # analysis/stats.py; only configurations E1 does not contain (e.g. AUTOTUNE-style with
                # default threads) are measured here.
                in_e1 = (choice["mode"] == "none" and choice["n_p"] == 0) or                         (choice["mode"] == sess.mode and choice["n_t"] == sess.N - choice["n_p"])
                ev = None
                if not (cfg.get("eval", "e1_lookup") == "e1_lookup" and in_e1):
                    ev = sess.measure(choice["n_p"], choice["n_t"], choice["mode"], cfg.get("eval_warm", 5),
                                      cfg.get("eval_window", 20), seed=seed)
                out.write({"type": "method", "dataset": ds, "workload": w, "model": m, "N": sess.N, "seed": seed,
                           "method": name, "tuning_s": choice["tuning_s"], "choice": {k: choice[k] for k in ("n_p", "n_t", "mode")},
                           "calib_log": choice["log"], "eval": ev})
                xs = "from E1" if ev is None else f"{ev['X']:.1f}"
                print(f"[methods] {ds}/{w}/{m} seed{seed} {name}: n_p={choice['n_p']} mode={choice['mode']} "
                      f"tuning={choice['tuning_s']:.1f}s X={xs}", flush=True)
            sess.close()


def run_online(cfg, budget, out, args):
    oc = cfg.get("online", {})
    for ds, w, m in cells(cfg):
        for seed in cfg.get("seeds", [0, 1, 2]):
            for adaptive in oc.get("adapt", [False, True]):
                sess = make_session(cfg, ds, w, m, budget, seed, args)
                set_seed(seed)
                cal = calibrate(sess, "minimal")
                out.write({"type": "online_calib", "dataset": ds, "workload": w, "model": m, "seed": seed,
                           "adaptive": adaptive, "calib_log": cal})
                ad = OnlineAdapter(sess.N, oc.get("omega_hi", 0.10), oc.get("omega_lo", 0.02),
                                   oc.get("gain", 0.02), oc.get("max_changes", 3)) if adaptive else None

                def log(rec, _a=adaptive, _s=seed):
                    out.write({"type": "online_epoch", "dataset": ds, "workload": w, "model": m, "seed": _s,
                               "adaptive": _a, **rec})
                    print(f"[online] adaptive={_a} seed{_s} epoch {rec['epoch']} n_p={rec['n_p']} "
                          f"X={rec['X_e']:.1f} omega={rec['omega']:.3f}", flush=True)

                run_epochs(sess, cal["n_p"], sess.mode, oc.get("epochs", 8), oc.get("epoch_subset", 3200),
                           adapter=ad, shift_epoch=oc.get("shift_epoch", 4), seed=seed, log=log)
                sess.close()


def run_correctness(cfg, budget, out, args):
    cc = cfg.get("correctness", {})
    for ds, w, m in cells(cfg):
        val = build_dataset(ds, w, "val", cfg.get("data_root", "datasets"))
        for seed in cfg.get("seeds", [0, 1, 2]):
            for conf in cc.get("configs", [{"name": "default"}, {"name": "pcb"}]):
                sess = make_session(cfg, ds, w, m, budget, seed, args)
                set_seed(seed)
                if conf["name"] == "default":
                    n_p, mode = 0, "none"
                elif conf["name"] == "pcb":
                    n_p, mode = calibrate(sess, "minimal")["n_p"], sess.mode
                else:  # fixed split, e.g. the worst split from E1: {name: worst, n_p: 1}
                    n_p, mode = int(conf["n_p"]), conf.get("mode", sess.mode)

                def log(rec, _c=conf["name"], _s=seed):
                    out.write({"type": "correctness", "dataset": ds, "workload": w, "model": m, "seed": _s,
                               "config": _c, **rec})
                    print(f"[correctness] {_c} seed{_s} epoch {rec['epoch']} acc={rec.get('val_acc', 0):.4f}", flush=True)

                run_epochs(sess, n_p, mode, cc.get("epochs", {"L": 10, "H": 3})[w], cfg.get("subset"),
                           val_ds=val, seed=seed, log=log)
                sess.close()


RUNNERS = {"sweep": run_sweep, "methods": run_methods, "online": run_online, "correctness": run_correctness}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--machine", default=platform.node())
    ap.add_argument("--quick", action="store_true", help="10x shorter durations (smoke test only)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    budget, source = core_budget(cfg.get("budget", {}).get("cpus", "auto"))
    out_dir = cfg.get("out", "results/raw")
    path = os.path.join(out_dir, f"{cfg['name']}_{args.machine}.jsonl")
    out = JsonlWriter(path)
    env = env_record(cfg.get("budget", {}).get("cpus", "auto"), args.machine)
    out.write({**env, "experiment": cfg["name"], "config": cfg, "quick": args.quick})
    print(f"machine={args.machine} N={len(budget)} budget={budget} ({source}) default_threads={DEFAULT_THREADS}")
    t0 = time.time()
    RUNNERS[cfg["experiment"]](cfg, budget, out, args)
    out.write({"type": "done", "elapsed_s": time.time() - t0})
    out.close()
    print(f"done in {time.time() - t0:.0f} s -> {path}")


if __name__ == "__main__":
    main()
