"""Extra analyses requested in the V3 review (all from existing logs, no new runs).

    python analysis/revision.py --raw results/raw --processed results/processed --out results/processed/revision

Writes:
  cells.csv        per cell: Kruskal-Wallis over splits, splits within noise of the best, data wait of the
                   default, in-budget default, fixed rules (n_p = 2, N/2, 4), repeated E1 runs
  methods_sd.csv   per cell and method: regret mean and SD over seeds, t_be
  probed.csv       per laptop: fraction of splits PCB probed on the real job, USL fit residuals and fallbacks
  startup.csv      per laptop: DataLoader start-up model s(n) = s0 + s1 * n and the calibration cost model
  equivalence.txt  laptop-level and mixed-model tests, TOST for PCB vs sweep (margin 2 points)
  bimodal.csv      pilot light cells: throughput of each repetition with clock frequency and CPU load
"""
import argparse
import ast
import glob
import json
import math
import os
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import stats

W_PROBE, M_PROBE = 2.0, 5.0  # probe warm-up and measurement windows (s), Table VI


def load_jsonl(pattern):
    out = []
    for path in sorted(glob.glob(pattern)):
        machine = None
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("type") == "env":
                machine = r.get("machine")
                continue
            r["machine"] = machine
            out.append(r)
    return out


def cell_tables(raw, proc, out):
    e1 = [r for r in load_jsonl(os.path.join(raw, "e1_v3*.jsonl")) if r.get("type") == "sweep"]
    rq1 = pd.read_csv(os.path.join(proc, "rq1_summary.csv"))
    sp = pd.read_csv(os.path.join(proc, "e1_splits.csv"))
    rows, bim = [], []
    for _, c in rq1.iterrows():
        m, w, mo, N = c.machine, c.workload, c.model, int(c.N)
        rs = [r for r in e1 if r["machine"] == m and r["workload"] == w and r["model"] == mo]
        splits = defaultdict(list)
        default = []
        for r in rs:
            if r["cfg"] == "split":
                splits[r["n_p"]].append(r["X"])
            else:
                default.append(r)
        best = int(c.best_n_p)
        kw = stats.kruskal(*[v for v in splits.values()]).pvalue
        near = [n for n, v in splits.items() if n == best or stats.mannwhitneyu(splits[best], v, alternative="greater").pvalue > 0.05]
        xs = sp[(sp.machine == m) & (sp.workload == w) & (sp.model == mo)].set_index("n_p").X_mean
        xstar = c.X_star
        reg = lambda n: 100 * (xstar - xs.get(n, np.nan)) / xstar
        rows.append(dict(machine=m, workload=w, model=mo, N=N, best=best, kruskal_p=kw,
                         near_best=";".join(str(n) for n in sorted(near)), n_near=len(near),
                         wait_default=np.mean([r["omega"] for r in default]) if default else np.nan,
                         regret_default=100 * (xstar - c.X_default) / xstar, regret_np0=reg(0),
                         regret_np2=reg(2), regret_half=reg(N // 2), regret_np4=reg(4),
                         repeats=sum(1 for r in rs if r.get("attempt", 0) > 0),
                         records=len(rs)))
        if m == "laptop-nandana" and w == "L":
            for r in rs:
                mon = r.get("monitor")
                mon = ast.literal_eval(mon) if isinstance(mon, str) else (mon or {})
                bim.append(dict(model=mo, cfg=r["cfg"], n_p=r.get("n_p"), rep=r["rep"], X=r["X"],
                                freq=mon.get("freq_median"), freq_min=mon.get("freq_min"),
                                cpu=mon.get("cpu_percent_mean"), throttle=mon.get("throttle_flag"),
                                threads=mon.get("threads_max")))
    pd.DataFrame(rows).to_csv(os.path.join(out, "cells.csv"), index=False)
    b = pd.DataFrame(bim)
    if len(b):
        b["rel"] = b.X / b.groupby(["model", "cfg", "n_p"]).X.transform("median")
        b["slow"] = b.rel < 0.85
        b.to_csv(os.path.join(out, "bimodal.csv"), index=False)
    return pd.DataFrame(rows), b


def method_tables(raw, proc, out):
    e2 = pd.read_csv(os.path.join(proc, "e2_methods.csv"))
    e2["regret_sd"] = e2.regret_seeds.apply(lambda s: np.std([float(x) for x in str(s).split(";")], ddof=1)
                                            if isinstance(s, str) and ";" in s else np.nan)
    e2[["machine", "workload", "model", "method", "regret_pct", "regret_sd", "tuning_s_mean", "t_be_s"]].to_csv(
        os.path.join(out, "methods_sd.csv"), index=False)
    recs = [r for r in load_jsonl(os.path.join(raw, "e2_v3*.jsonl")) if r.get("type") == "method"]
    frac, fits, starts = [], [], []
    for r in recs:
        if r["method"] != "pcb":
            continue
        cl = r["calib_log"]
        N = cl["N"]
        frac.append(dict(machine=r["machine"], N=N, probed=len(cl.get("candidates", [])), frac=len(cl.get("candidates", [])) / N))
        for ph in ("fit_P", "fit_T"):
            f = cl.get(ph) or {}
            fits.append(dict(machine=r["machine"], curve=ph[-1], kind=f.get("kind"), e_max=f.get("e_max")))
        for p in cl.get("probes", []):
            if p.get("startup_s", 0) > 0:
                starts.append(dict(machine=r["machine"], phase=p["phase"], n=p.get("n") or p.get("n_p"),
                                   startup=p["startup_s"], wall=p["wall_s"]))
    fr = pd.DataFrame(frac).groupby("machine").agg(N=("N", "first"), probed_mean=("probed", "mean"),
                                                   frac_mean=("frac", "mean"), frac_min=("frac", "min"),
                                                   frac_max=("frac", "max"))
    fi = pd.DataFrame(fits)
    fs = fi.groupby("machine").agg(curves=("kind", "size"), fallback=("kind", lambda k: int((k != "usl").sum())),
                                   e_max_max=("e_max", "max"),
                                   over5=("e_max", lambda e: int((e > 0.05).sum())),
                                   over10=("e_max", lambda e: int((e > 0.10).sum())),
                                   over20=("e_max", lambda e: int((e > 0.20).sum())))
    pd.concat([fr, fs], axis=1).to_csv(os.path.join(out, "probed.csv"))
    st = pd.DataFrame(starts)
    rows = []
    for m, g in st.groupby("machine"):
        s1, s0 = np.polyfit(g.n.astype(float), g.startup, 1)
        over = (g.wall - g.startup).median()  # window + model set-up per probe
        rows.append(dict(machine=m, s0=s0, s1=s1, probe_other_s=over, n_probes=len(g)))
    sm = pd.DataFrame(rows).set_index("machine")
    # cost model: sweep probes n = 0..N-1; PCB probes 4 data + 4 compute + |C| concurrent (worst case 9)
    meas = e2.pivot_table(index=["machine", "workload", "model"], columns="method", values="tuning_s_mean")
    pred_rows = []
    for m, p in sm.iterrows():
        s = lambda n: 0.0 if n == 0 else p.s0 + p.s1 * n
        probe = lambda n: p.probe_other_s + s(n)
        Nm = int(pd.DataFrame(frac).query("machine == @m").N.iloc[0])

        def costs(N, c_size):
            sweep = sum(probe(n) for n in range(N))
            pts = sorted({1, math.ceil(N / 4), math.ceil(N / 2), N - 1})
            pcb = sum(probe(n) for n in pts) + len(pts) * p.probe_other_s + c_size * probe(N / 2)
            return pcb, sweep

        c_obs = fr.loc[m, "probed_mean"]
        pcb_m, sw_m = costs(Nm, c_obs)
        cross = next((N for N in range(4, 129) if costs(N, 9)[0] < costs(N, 9)[1]), None)
        mm = meas.loc[m]
        pred_rows.append(dict(machine=m, N=Nm, s0=p.s0, s1=p.s1, probe_other=p.probe_other_s,
                              pcb_pred=pcb_m, sweep_pred=sw_m, pcb_meas=mm.pcb.mean(), sweep_meas=mm.short_sweep.mean(),
                              crossover_N_worst=cross))
    pd.DataFrame(pred_rows).to_csv(os.path.join(out, "startup.csv"), index=False)
    return e2, fr, fs, pd.DataFrame(pred_rows)


def equivalence(proc, out, margin=2.0, seed=0):
    e2 = pd.read_csv(os.path.join(proc, "e2_methods.csv"))
    pv = e2.pivot_table(index=["machine", "workload", "model"], columns="method", values="regret_pct")
    lines = []
    rng = np.random.default_rng(seed)
    for base in ("default", "short_sweep"):
        d = (pv[base] - pv.pcb).rename("d").reset_index()  # > 0: baseline worse
        lap = d.groupby("machine").d.mean()
        machines = lap.index.to_numpy()
        boots = []
        for _ in range(10000):  # cluster bootstrap: resample laptops, then cells within each
            ms = rng.choice(machines, len(machines))
            vals = np.concatenate([rng.choice(d[d.machine == m].d.to_numpy(), 4) for m in ms])
            boots.append(vals.mean())
        boots = np.array(boots)
        import statsmodels.formula.api as smf
        mm = smf.mixedlm("d ~ 1", d, groups=d["machine"]).fit(reml=True)
        est, se = mm.params["Intercept"], mm.bse["Intercept"]
        lines.append(f"{base} - pcb: mean {d.d.mean():.2f} pp; laptop means {', '.join(f'{m}={v:.2f}' for m, v in lap.items())}")
        lines.append(f"  cluster bootstrap 95% CI [{np.percentile(boots, 2.5):.2f}, {np.percentile(boots, 97.5):.2f}], "
                     f"90% CI [{np.percentile(boots, 5):.2f}, {np.percentile(boots, 95):.2f}]")
        z = est / se
        lines.append(f"  mixed model (random laptop intercept): {est:.2f} pp, SE {se:.2f}, z {z:.2f}, "
                     f"p {2 * stats.norm.sf(abs(z)):.4f}")
        if base == "short_sweep":
            p_lo = stats.norm.sf((est + margin) / se)
            p_hi = stats.norm.cdf((est - margin) / se)
            lines.append(f"  TOST margin +-{margin} pp: p_lower {p_lo:.4f}, p_upper {p_hi:.4f}, p_TOST {max(p_lo, p_hi):.4f}; "
                         f"equivalent if 90% CI within +-{margin}: "
                         f"{np.percentile(boots, 5) > -margin and np.percentile(boots, 95) < margin}")
            dd = d.d.to_numpy()
            t_lo = stats.ttest_1samp(dd, -margin, alternative="greater").pvalue
            t_hi = stats.ttest_1samp(dd, margin, alternative="less").pvalue
            w_lo = stats.wilcoxon(dd + margin, alternative="greater").pvalue
            w_hi = stats.wilcoxon(dd - margin, alternative="less").pvalue
            lines.append(f"  cell-level TOST (t): {max(t_lo, t_hi):.4f}; (Wilcoxon): {max(w_lo, w_hi):.4f}")
        if base == "default":
            lines.append(f"  laptops where default worse on average: {(lap > 0).sum()} of {len(lap)}; "
                         f"sign over laptops p = {stats.binomtest(int((lap > 0).sum()), len(lap), 0.5, alternative='greater').pvalue:.4f}")
    open(os.path.join(out, "equivalence.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="results/raw")
    ap.add_argument("--processed", default="results/processed")
    ap.add_argument("--out", default="results/processed/revision")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cells, bim = cell_tables(a.raw, a.processed, a.out)
    e2, fr, fs, sm = method_tables(a.raw, a.processed, a.out)
    lines = equivalence(a.processed, a.out)
    pd.set_option("display.width", 200)
    print(cells.round(3).to_string())
    print(fr.join(fs).round(3).to_string())
    print(sm.round(2).to_string())
    print("\n".join(lines))
    if len(bim):
        print(bim.groupby(["model", "slow"])[["freq", "freq_min", "cpu", "threads"]].agg(["mean", "count"]).round(1))
        print("throttle flags:", bim.throttle.sum())


if __name__ == "__main__":
    main()


def threshold_sensitivity(raw, proc, out, limits=(0.05, 0.10, 0.20)):
    """Replay the PCB selection with another USL residual limit. Splits PCB did not probe are read from
    the short sweep of the same session and seed (same probe settings)."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from pcb.calibrate import _ranked, PROTOCOLS
    from pcb.fit import USLCurve
    p = PROTOCOLS["revised"]
    recs = [r for r in load_jsonl(os.path.join(raw, "e2_v3*.jsonl")) if r.get("type") == "method"]
    sweep = {(r["machine"], r["workload"], r["model"], r["seed"]): {int(k): v for k, v in r["calib_log"]["R_obs"].items()}
             for r in recs if r["method"] == "short_sweep"}
    sp = pd.read_csv(os.path.join(proc, "e1_splits.csv"))
    rq1 = pd.read_csv(os.path.join(proc, "rq1_summary.csv")).set_index(["machine", "workload", "model"])
    rows = []
    for r in recs:
        if r["method"] != "pcb":
            continue
        cl = r["calib_log"]; N = cl["N"]; k = (r["machine"], r["workload"], r["model"])
        obs = dict(sweep[k + (r["seed"],)]); obs.update({int(a): b for a, b in cl["R_obs"].items()})
        xs = sp[(sp.machine == k[0]) & (sp.workload == k[1]) & (sp.model == k[2])].set_index("n_p").X_mean
        xstar = rq1.loc[k, "X_star"]
        for lim in limits:
            Pc = USLCurve({int(a): b for a, b in cl["P"].items()}, e_max_limit=lim)
            Tc = USLCurve({int(a): b for a, b in cl["T"].items()}, e_max_limit=lim)
            R_iso = {n: min(Pc(n), Tc(N - n)) for n in cl["feasible"]}
            ranked = _ranked(R_iso, 0.01)
            cand = list(dict.fromkeys(ranked[:3] + [n for n in p["grid"](N) if n == 0 or n in cl["feasible"]]))
            b = max(cand, key=lambda n: obs[n])
            cand += [nb for nb in (b - 1, b + 1) if 0 <= nb <= N - 1 and nb not in cand]
            pick = max(cand, key=lambda n: obs[n])
            rows.append(dict(machine=k[0], workload=k[1], model=k[2], seed=r["seed"], limit=lim,
                             pcb=100 * (xstar - xs[pick]) / xstar, abl_a=100 * (xstar - xs[ranked[0]]) / xstar,
                             logged_pick=cl["n_p"], pick=pick))
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(out, "threshold.csv"), index=False)
    return d


if __name__ == "__main__" and os.environ.get("REV_THRESH"):
    d = threshold_sensitivity("results/raw", "results/processed", "results/processed/revision")
    g = d.groupby(["machine", "workload", "model", "limit"])[["pcb", "abl_a"]].mean().unstack("limit")
    print(d.groupby("limit")[["pcb", "abl_a"]].mean().round(2))
    print("picks equal to logged at 0.10:", (d[d.limit == 0.10].pick == d[d.limit == 0.10].logged_pick).mean())
