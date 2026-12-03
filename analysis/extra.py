"""Tables for the pilot-laptop checks requested in the V2 review.

    python analysis/extra.py --raw results/raw --out results/processed

threads_test.csv   thread-effect test (reviewer [20]): mean +- SD throughput of each (n_p, n_t), its idle cores,
                   and its ratio to the best E1 split of the same cell (E1 = type "sweep" records in --raw).
diag_refs.csv      E2-slowdown check (reviewer [25]): reference splits per phase (A start, C after a PCB
                   calibration, E after reversed probes), the ratio to phase A and to E1, and the machine state.
probe_children.csv leftover worker processes before each probe, over every record that logs it.
"""
import argparse
import collections
import glob
import json
import os
import statistics as st


def load(raw):
    recs = []
    for path in sorted(glob.glob(os.path.join(raw, "*.jsonl"))):
        if os.path.basename(path) == "workers.jsonl":
            continue
        machine = None
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("type") == "env":
                machine = r.get("machine")
                continue
            r["machine"] = machine
            r["file"] = os.path.basename(path)
            recs.append(r)
    return recs


def cell(r):
    return (r["machine"], r["dataset"], r["workload"], r["model"])


def msd(xs):
    return (st.mean(xs), st.stdev(xs) if len(xs) > 1 else 0.0)


def write(path, rows):
    if not rows:
        print(f"(no rows for {os.path.basename(path)})")
        return
    cols = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join("" if r[c] is None else (f"{r[c]:.4g}" if isinstance(r[c], float) else str(r[c]))
                             for c in cols) + "\n")
    print(f"wrote {path} ({len(rows)} rows)")


def e1_table(recs):
    by = collections.defaultdict(list)
    for r in recs:
        if r.get("type") == "sweep" and r.get("cfg") == "split":
            by[(cell(r), r["n_p"])].append(r["X"])
    means = {k: st.mean(v) for k, v in by.items()}
    best = {}
    for (c, n_p), x in means.items():
        if c not in best or x > best[c][1]:
            best[c] = (n_p, x)
    return means, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="results/raw")
    ap.add_argument("--out", default="results/processed")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    recs = load(a.raw)
    e1, best = e1_table(recs)

    th = collections.defaultdict(list)
    for r in recs:
        if r.get("type") == "threads":
            th[(cell(r), r["n_p"], r["n_t"], r["idle_cores"])].append(r)
    rows = []
    for (c, n_p, n_t, idle), rs in sorted(th.items()):
        m, sd = msd([r["X"] for r in rs])
        b = best.get(c)
        rows.append(dict(machine=c[0], dataset=c[1], workload=c[2], model=c[3], n_p=n_p, n_t=n_t, idle_cores=idle,
                         reps=len(rs), X_mean=m, X_sd=sd, omega_mean=st.mean(r["omega"] for r in rs),
                         e1_best_split=None if b is None else f"{b[0]}/{rs[0]['N'] - b[0]}",
                         e1_best_X=None if b is None else b[1], ratio_to_e1_best=None if b is None else m / b[1]))
    write(os.path.join(a.out, "threads_test.csv"), rows)

    dg = collections.defaultdict(list)
    for r in recs:
        if r.get("type") == "diag_ref":
            dg[(cell(r), r["n_p"], r["phase"])].append(r)
    rows = []
    for (c, n_p, phase), rs in sorted(dg.items()):
        x = st.mean(r["X"] for r in rs)
        a_rs = dg.get((c, n_p, "A_start"))
        snap = rs[-1]["snap"]
        rows.append(dict(machine=c[0], dataset=c[1], workload=c[2], model=c[3], n_p=n_p, phase=phase, X=x,
                         ratio_to_A=None if not a_rs else x / st.mean(r["X"] for r in a_rs),
                         ratio_to_e1=None if (c, n_p) not in e1 else x / e1[(c, n_p)],
                         perf_pct=snap.get("perf_pct"), power_scheme=snap.get("power_scheme"),
                         plugged=snap.get("plugged"), load_pct=snap.get("load_pct"),
                         children=snap.get("n_children"), n_python=snap.get("n_python"),
                         startup_s=rs[-1].get("startup_s")))
    write(os.path.join(a.out, "diag_refs.csv"), rows)

    ch = collections.defaultdict(collections.Counter)
    for r in recs:
        if "children_before" in r and r["children_before"] is not None:
            ch[(r["file"], r.get("type"))][r["children_before"]] += 1
        ev = r.get("eval") or {}
        if "children_before" in ev:
            ch[(r["file"], "method_eval")][ev["children_before"]] += 1
    rows = [dict(file=f, record_type=t, children_before=k, probes=n)
            for (f, t), cnt in sorted(ch.items()) for k, n in sorted(cnt.items())]
    write(os.path.join(a.out, "probe_children.csv"), rows)


if __name__ == "__main__":
    main()
