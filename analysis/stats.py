"""Analysis for RQ1-RQ3 (paper Sections III-F and III-G).

    python analysis/stats.py --raw results/raw --out results/processed \
        --v1 results/raw_v2/e2_methods_laptop-nandana.jsonl   (first E2 run, original procedure)

Writes CSV tables and prints a summary. Nothing here produces numbers that were not measured:
every value comes from the JSONL logs written by scripts/run_experiment.py.
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

CELL = ("machine", "dataset", "workload", "model")


def load(raw, v1=None):
    """All JSONL logs in `raw`. `v1` optionally adds the first E2 run (original procedure): only its
    proposed-method records are kept, relabelled "pcb_v1", because the baselines were rerun."""
    recs = []
    paths = sorted(glob.glob(os.path.join(raw, "*.jsonl")))
    for path in paths + ([v1] if v1 else []):
        if os.path.basename(path) == "workers.jsonl":  # worker thread/affinity log, not results
            continue
        machine = None
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("type") == "env":
                    machine = r.get("machine")
                    continue
                r["machine"] = machine
                if path == v1:
                    if r.get("type") != "method" or r.get("method") != "pcb":
                        continue
                    r["method"] = "pcb_v1"
                # records of the original procedure (first E2 run) are reported as pcb_v1
                if r.get("type") == "method" and r.get("method") == "pcb" and                         (r.get("calib_log") or {}).get("protocol") in ("minimal", "v1"):
                    r["method"] = "pcb_v1"
                recs.append(r)
    return recs


def key(r):
    return tuple(r.get(k) for k in CELL)


def write_csv(path, rows):
    if not rows:
        return
    cols = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join("" if r[c] is None else str(r[c]) for c in cols) + "\n")


# ---------------- statistics helpers ----------------
def wilcoxon(diffs):
    from scipy.stats import wilcoxon as w

    d = np.asarray(diffs, float)
    d = d[d != 0]
    if len(d) < 2:
        return None
    return float(w(d).pvalue)


def rank_biserial(diffs):
    from scipy.stats import rankdata

    d = np.asarray(diffs, float)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = rankdata(np.abs(d))
    wp, wm = r[d > 0].sum(), r[d < 0].sum()
    return float((wp - wm) / (wp + wm))


def bootstrap_median_ci(diffs, n=10000, seed=0):
    d = np.asarray(diffs, float)
    rs = np.random.RandomState(seed)
    meds = np.median(d[rs.randint(0, len(d), (n, len(d)))], axis=1)
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def holm(pvals):
    items = sorted((p, k) for k, p in pvals.items() if p is not None)
    m, out, running = len(items), {}, 0.0
    for i, (p, k) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def kendall(a, b):
    from scipy.stats import kendalltau

    return float(kendalltau(a, b).statistic)


def outlier(r):
    mon = r.get("monitor", {}) or {}
    return bool(r.get("cv", 0) > 0.25 or mon.get("throttle_flag"))


# ---------------- RQ1 / oracle ----------------
def sweep_tables(recs):
    """E1 means per split. Both runs of a repeated high-CV measurement are kept (paper III-G)."""
    by = defaultdict(list)
    default = defaultdict(list)
    for r in recs:
        if r.get("type") != "sweep":
            continue
        (default if r["cfg"] == "default" else by)[(key(r), r["n_p"]) if r["cfg"] != "default" else key(r)].append(r)
    split_rows, cell = [], {}
    for (k, n_p), rs in sorted(by.items(), key=lambda x: (str(x[0][0]), x[0][1])):
        X = np.array([r["X"] for r in rs])
        split_rows.append(dict(zip(CELL, k), n_p=n_p, n_t=rs[0]["n_t"], X_mean=X.mean(), X_sd=X.std(ddof=1) if len(X) > 1 else 0.0,
                               cv=X.std(ddof=1) / X.mean() if len(X) > 1 else 0.0, X_min=X.min(), X_max=X.max(),
                               omega=np.mean([r["omega"] for r in rs]), n_flagged=sum(outlier(r) for r in rs)))
        cell.setdefault(k, {})[n_p] = X.mean()
    rq1 = []
    for k, xs in cell.items():
        xstar = max(xs.values())
        best = max(xs, key=xs.get)
        N = max(xs) + 1
        xd = np.mean([r["X"] for r in default.get(k, [])]) if default.get(k) else None
        rq1.append(dict(zip(CELL, k), N=N, best_n_p=best, X_star=xstar, X_default=xd,
                        default_penalty_pct=None if xd is None else 100 * (xstar - xd) / xstar,
                        equal_pinned_penalty_pct=100 * (xstar - xs.get(N // 2, np.nan)) / xstar,
                        spread_pct=100 * (xstar - min(xs.values())) / xstar))
    return split_rows, rq1, cell


def eta_table(recs, cell_means):
    iso = defaultdict(list)
    for r in recs:
        if r.get("type") == "iso":
            iso[(key(r), r["probe"], r["n"])].append(r["X"])
    rows = []
    for k, xs in cell_means.items():
        N = max(xs) + 1
        for n_p, X in xs.items():
            P, T = iso.get((k, "P", n_p)), iso.get((k, "T", N - n_p))
            if n_p >= 1 and P and T:
                b = min(np.mean(P), np.mean(T))
                rows.append(dict(zip(CELL, k), n_p=n_p, X=X, P=np.mean(P), T=np.mean(T), eta=X / b))
    return rows


# ---------------- RQ2 / RQ3 ----------------
def _ranked(values, tie=0.01):
    """Same ranking rule as pcb.calibrate: descending, ties within 1% go to the smaller n_p."""
    import functools

    def cmp(a, b):
        va, vb = values[a], values[b]
        if abs(va - vb) <= tie * max(va, vb):
            return a - b
        return -1 if va > vb else 1

    return sorted(values, key=functools.cmp_to_key(cmp))


def t_break_even(t_cal, x_def, x_m):
    """Paper III-G: t_be = t_cal / (1 - X_default / X_m); infinite when X_m <= X_default."""
    if x_def is None or x_m is None or not np.isfinite(x_m):
        return None
    if x_m <= x_def:
        return float("inf")
    return t_cal / (1.0 - x_def / x_m)


def method_tables(recs, cell_means, default_means=None):
    default_means = default_means or {}
    per = defaultdict(list)
    calib = defaultdict(list)
    for r in recs:
        if r.get("type") != "method":
            continue
        per[(key(r), r["method"])].append(r)
        if r["method"] in ("pcb", "pcb_v1") and r["calib_log"].get("R_iso"):
            calib[(key(r), r["method"])].append(r)
    rows, regret = [], defaultdict(dict)
    for (k, meth), rs in sorted(per.items(), key=lambda x: (str(x[0][0]), x[0][1])):
        xstar = max(cell_means[k].values()) if k in cell_means else None
        X = np.array([e1_lookup(r, cell_means.get(k, {}), default_means.get(k)) for r in rs], float)
        reg = None if xstar is None else 100 * (xstar - X.mean()) / xstar
        regret[meth][k] = reg
        t_cal = float(np.mean([r["tuning_s"] for r in rs]))
        rows.append(dict(zip(CELL, k), method=meth, n_seeds=len(rs), X_mean=X.mean(),
                         X_sd=X.std(ddof=1) if len(X) > 1 else 0.0, regret_pct=reg,
                         regret_seeds=";".join(f"{100 * (xstar - x) / xstar:.1f}" for x in X) if xstar else "",
                         tuning_s_mean=t_cal, tuning_s_min=min(r["tuning_s"] for r in rs),
                         tuning_s_max=max(r["tuning_s"] for r in rs),
                         t_be_s=t_break_even(t_cal, default_means.get(k), X.mean()),
                         n_p_chosen=";".join(str(r["choice"]["n_p"]) for r in rs)))
    # ablation (isolated-only), prediction quality, eta and candidate coverage, scored with E1 throughput
    abl, pred, etas = [], [], []
    for (k, meth), rs in calib.items():
        if k not in cell_means:
            continue
        xs, xstar = cell_means[k], max(cell_means[k].values())
        nstar = max(xs, key=xs.get)
        tag = "" if meth == "pcb" else "_v1"
        for r in rs:
            lg = r["calib_log"]
            R = {int(n): v for n, v in lg["R_iso"].items()}
            pick = _ranked(R)[0]
            probed = sorted(int(n) for n in lg["R_obs"])
            abl.append(dict(zip(CELL, k), variant="isolated_only" + tag, seed=r["seed"], n_p=pick,
                            regret_pct=100 * (xstar - xs.get(pick, np.nan)) / xstar))
            abl.append(dict(zip(CELL, k), variant="full" + tag, seed=r["seed"], n_p=r["choice"]["n_p"],
                            regret_pct=100 * (xstar - xs.get(r["choice"]["n_p"], np.nan)) / xstar))
            common = [n for n in R if n in xs]
            if len(common) >= 2:
                p, m = np.array([R[n] for n in common]), np.array([xs[n] for n in common])
                pred.append(dict(zip(CELL, k), variant="pcb" + tag, seed=r["seed"],
                                 mape_pct=100 * np.mean(np.abs(p - m) / m), kendall_tau=kendall(p, m),
                                 fit_P=lg["fit_P"]["kind"], fit_T=lg["fit_T"]["kind"],
                                 sigma_P=lg["fit_P"].get("sigma", lg["fit_P"].get("f")),
                                 kappa_P=lg["fit_P"].get("kappa"),
                                 sigma_T=lg["fit_T"].get("sigma", lg["fit_T"].get("f")),
                                 kappa_T=lg["fit_T"].get("kappa"),
                                 n_probed=len(probed), oracle_probed=nstar in probed,
                                 probed=";".join(map(str, probed)), top3=";".join(str(n) for n in _ranked(R)[:3]),
                                 t_cal_s=r["tuning_s"],
                                 t_startup_s=sum(pr.get("startup_s", 0.0) for pr in lg.get("probes", []))))
            for n, e in (lg.get("eta") or {}).items():
                etas.append(dict(zip(CELL, k), variant="pcb" + tag, seed=r["seed"], n_p=int(n), eta=e))
    return rows, regret, abl, pred, etas


def e1_lookup(r, xs, x_default):
    """Throughput of a method's choice: read from the E1 table when E1 measured that configuration
    (paper III-F), otherwise the evaluation run recorded with the method."""
    c = r["choice"]
    if r.get("eval"):
        return r["eval"]["X"]
    if c["mode"] == "none" and c["n_p"] == 0:
        return np.nan if x_default is None else x_default
    return xs.get(c["n_p"], np.nan)


def compare(regret, ref="pcb"):
    out, pvals = [], {}
    if ref not in regret:
        return out
    for meth, cells in regret.items():
        if meth == ref or meth.startswith("pcb"):  # deployable baselines only
            continue
        common = [k for k in cells if k in regret[ref] and cells[k] is not None and regret[ref][k] is not None]
        if len(common) < 2:
            continue
        d = np.array([cells[k] - regret[ref][k] for k in common])  # > 0: baseline has higher regret
        pvals[meth] = wilcoxon(d)
        lo, hi = bootstrap_median_ci(d)
        out.append(dict(baseline=meth, n_cells=len(common), median_diff_pp=float(np.median(d)), ci_low=lo,
                        ci_high=hi, rank_biserial=rank_biserial(d), p_raw=pvals[meth]))
    adj = holm(pvals)
    for r in out:
        r["p_holm"] = adj.get(r["baseline"])
    return out


def online_table(recs):
    rows = defaultdict(list)
    for r in recs:
        if r.get("type") == "online_epoch":
            rows[(key(r), r["adaptive"], r["seed"])].append(r)
    out = []
    for (k, ad, s), rs in rows.items():
        after = [r for r in rs if r["shifted"]]
        out.append(dict(zip(CELL, k), adaptive=ad, seed=s, X_after_shift=np.mean([r["X_e"] for r in after]) if after else None,
                        X_all=np.mean([r["X_e"] for r in rs]), final_n_p=rs[-1].get("next_n_p", rs[-1]["n_p"])))
    return out


def correctness_table(recs):
    last = {}
    for r in recs:
        if r.get("type") == "correctness":
            last[(key(r), r["config"], r["seed"])] = r
    agg = defaultdict(list)
    for (k, c, s), r in last.items():
        agg[(k, c)].append(r["val_acc"])
    rows = []
    for (k, c), accs in agg.items():
        d = agg.get((k, "default"), [])
        lo = np.mean(d) - 2 * np.std(d, ddof=1) if len(d) > 1 else None
        hi = np.mean(d) + 2 * np.std(d, ddof=1) if len(d) > 1 else None
        m = float(np.mean(accs))
        rows.append(dict(zip(CELL, k), config=c, n_seeds=len(accs), val_acc_mean=m,
                         val_acc_sd=float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
                         accepted=None if lo is None else bool(lo <= m <= hi)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="results/raw")
    ap.add_argument("--out", default="results/processed")
    ap.add_argument("--v1", default=None, help="E2 log of the original procedure, reported as pcb_v1")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    recs = load(a.raw, a.v1)
    split_rows, rq1, cell_means = sweep_tables(recs)
    default_means = {(r["machine"], r["dataset"], r["workload"], r["model"]): r["X_default"] for r in rq1}
    write_csv(os.path.join(a.out, "e1_splits.csv"), split_rows)
    write_csv(os.path.join(a.out, "rq1_summary.csv"), rq1)
    write_csv(os.path.join(a.out, "eta_e1.csv"), eta_table(recs, cell_means))
    rows, regret, abl, pred, etas = method_tables(recs, cell_means, default_means)
    write_csv(os.path.join(a.out, "e2_methods.csv"), rows)
    write_csv(os.path.join(a.out, "e3a_ablation.csv"), abl)
    write_csv(os.path.join(a.out, "prediction_quality.csv"), pred)
    write_csv(os.path.join(a.out, "eta_calibration.csv"), etas)
    ref = "pcb" if "pcb" in regret else "pcb_v1"
    # Holm family = the two baselines of the paper (Sec. IV-D); other logged rules and ablations are
    # tested separately and reported as secondary, without entering the family.
    main = {m: v for m, v in regret.items() if m in (ref, "default", "short_sweep")}
    cmp_rows = compare(main, ref=ref)
    write_csv(os.path.join(a.out, "rq2_tests.csv"), cmp_rows)
    write_csv(os.path.join(a.out, "rq2_tests_secondary.csv"), compare(regret, ref=ref))
    write_csv(os.path.join(a.out, "e3b_online.csv"), online_table(recs))
    write_csv(os.path.join(a.out, "e4_correctness.csv"), correctness_table(recs))

    print("RQ1 per cell:")
    for r in rq1:
        print(f"  {r['machine']}/{r['dataset']}/{r['workload']}/{r['model']}: best n_p={r['best_n_p']} "
              f"spread={r['spread_pct']:.1f}% default penalty={r['default_penalty_pct'] if r['default_penalty_pct'] is None else round(r['default_penalty_pct'], 1)}%")
    if cmp_rows:
        print("RQ2 (proposed vs baselines; positive = baseline worse, percentage points of regret):")
        for r in cmp_rows:
            print(f"  {r['baseline']}: median diff {r['median_diff_pp']:.2f} pp [{r['ci_low']:.2f}, {r['ci_high']:.2f}], "
                  f"r={r['rank_biserial']:.2f}, p_holm={r['p_holm']}")
    print(f"tables written to {a.out}")


if __name__ == "__main__":
    main()
