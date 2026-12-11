# Predict-then-Verify Core Budgeting (PCB)

Code, configurations and raw logs for the paper *Predict-then-Verify Core Budgeting: Splitting CPU Cores Between PyTorch Data Workers and Compute Threads on Multicore Laptops* (Kelompok 8, TCC, Institut Teknologi Sepuluh Nopember, 2026).

PCB divides a budget of N physical cores between n_p DataLoader workers and n_t computation threads, with n_p + n_t = N. It works in three steps:

1. A short calibration measures data preparation and computation in isolation.
2. It fits a Universal Scalability Law curve to each and ranks the splits by the slower prediction.
3. It runs the top-ranked splits and a coarse grid on the real training job and keeps the fastest.

## Status

All runs reported in the paper are finished. No further experiments are planned for this version.

| Laptop | `--machine` | CPU | N | Runs |
| --- | --- | --- | --- | --- |
| Pilot (P) | `laptop-nandana` | Intel Core i5-12500H | 12 | E1, E2 with ablation (b), E3 checks |
| Laptop 2 (A) | `laptop-Azra` | Intel Core i5-1235U | 10 | E1, E2 |
| Laptop 3 (F) | `laptop-farras` | AMD Ryzen 7 7840HS | 8 | E1, E2 |
| Laptop 4 (K) | `laptop-kasih` | Intel Core i7-1355U | 10 | E1, E2 |

All four laptops ran Windows 11 with PyTorch CPU builds (MKL, oneDNN). Python and PyTorch versions differ between laptops; the exact versions are in `results/raw/env_*.json`. Laptop 2 ran part of E1 on battery power.

## Reproducing the paper

### Install

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

No GPU is needed. `requirements.txt` pins the exact versions of the pilot laptop (Python 3.10.11), where the analysis and figures were made.

### Software versions

Each laptop used its own Python environment. The versions below are read from `results/raw/env_*.json`.

| Laptop | Python | torch | torchvision | numpy | Pillow | medmnist |
| --- | --- | --- | --- | --- | --- | --- |
| Pilot (P) | 3.10.11 | 2.13.0 | 0.28.0 | 2.2.6 | 12.3.0 | 3.0.2 |
| Laptop 2 (A) | 3.11.9 | 2.11.0 | 0.26.0 | 2.2.6 | 12.3.0 | 3.0.2 |
| Laptop 3 (F) | 3.11.9 | 2.9.0 | 0.24.0 | 1.26.4 | 11.0.0 | 3.0.2 |
| Laptop 4 (K) | 3.12.6 | 2.14.1 | 0.29.2 | 1.26.4 | 10.1.0 | 3.0.2 |

### Data

```bash
python data/prepare.py --dataset organamnist --subset 12800
```

This step:
- downloads OrganAMNIST from MedMNIST (CC BY 4.0);
- takes the first 12,800 images of a seed-0 permutation of the training set;
- exports the 224 × 224 images once as JPEG (quality 95) for the heavy workload.

### Experiments

Use the same `--machine` name for one laptop in every experiment. Run on mains power with other applications closed.

| Experiment | Command | Paper |
| --- | --- | --- |
| Environment record | `python scripts/env_record.py --machine <name>` | Table III |
| E1: every split, 5 repetitions | `python scripts/run_experiment.py --config configs/e1_v3.yaml --machine <name>` | RQ1, oracle |
| E2: PCB, default, short sweep, ablation (a) | `python scripts/run_experiment.py --config configs/e2_v3.yaml --machine <name>` | RQ2, RQ3 |
| E2 on the pilot, with ablation (b) | `python scripts/run_experiment.py --config configs/e2_v3_pilot.yaml --machine laptop-nandana` | V-D |
| E3 thread test (pilot) | `python scripts/run_experiment.py --config configs/e3_threads.yaml --machine laptop-nandana` | V-B |
| E3 session check (pilot) | `python scripts/run_experiment.py --config configs/e3_diag.yaml --machine laptop-nandana` | V-E |

`configs/e2_v3_gridonly.yaml` runs ablation (b) alone on a laptop that already finished `e2_v3.yaml`. It was not run on laptops 2–4.

### Analysis and figures

```bash
python analysis/stats.py --raw results/raw --out results/processed
python analysis/extra.py --raw results/raw --out results/processed
python analysis/revision.py
python analysis/fig_method.py
python analysis/fig_percpu.py
```

| Script | Output | Paper |
| --- | --- | --- |
| `stats.py` | `results/processed/*.csv`: E1 means, regret, Wilcoxon with Holm, Kendall τ, MAPE, η, ablation (a) | Tables V–VII |
| `extra.py` | `threads_test.csv`, `diag_refs.csv` (pilot checks) | V-B, V-E |
| `revision.py` | `results/processed/revision/` (see below) | Tables V–VII, V-B to V-F |
| `fig_method.py` | Figs. 1 and 2 (method illustrations, no measured data) | III |
| `fig_percpu.py` | Fig. 3 (E1 per laptop) and Fig. 4 (per-cell regret) | V |

`revision.py` adds analyses computed from the same logs, with no new runs:
- Kruskal–Wallis per cell and the splits within noise of the best;
- data wait of the default, the in-budget default and fixed rules (n_p = 2, ⌊N/2⌋, 4);
- regret SD over seeds;
- the mixed model, cluster bootstrap and TOST equivalence test (margin 2 regret points);
- USL fallback counts and the probed share of splits;
- the start-up cost model in seconds;
- clock and load of the bimodal pilot repetitions.

`REV_THRESH=1 python analysis/revision.py` also replays the selection with fit limits of 5%, 10% and 20%.

## Repository layout

```
pcb/            method: session.py (probes), fit.py (USL fit and fallback), calibrate.py (Algorithm 1),
                affinity.py (mask and thread limits), topology.py (core budget B), train.py, monitor.py, envinfo.py
baselines/      PyTorch default, short sweep, PCB and the other rules logged during development
configs/        one YAML per experiment; the paper uses e1_v3, e2_v3, e2_v3_pilot, e3_threads and e3_diag
data/           prepare.py (MedMNIST download and JPEG export)
scripts/        run_experiment.py, env_record.py
analysis/       statistics, tables and figures
results/raw/    JSONL logs of the runs in the paper (do not edit)
results/raw_v2/ logs of the earlier paper version, including the discarded first E2 run
results/processed/, results/figures/   generated tables and figures
paper/          final paper (PDF) and its Word source
```

## Technical notes

- **Core budget B.** B holds one logical CPU per physical core, set on the main process; workers inherit it.
  - On Windows, the scripts assume that the hardware threads of one core are adjacent logical CPUs, P-cores first. This was not checked against the processor topology.
  - If the assumption is wrong for a machine, list the CPUs by hand in the config, e.g. `budget: {cpus: [0, 2, 4, 6, 8, 9, 10, 11, 12, 13, 14, 15]}`.
- **No pinning.** The paper uses affinity mode `count`: only the numbers of workers and threads are set, and the operating system places threads inside B.
- **Workers.** Each worker is limited to one thread (torch, plus BLAS/OpenMP through threadpoolctl). The limits are logged in `results/raw/workers*.jsonl`.
- **Start-up.** Workers are spawned on Windows and macOS, so each worker adds several seconds of start-up (about 3.5 s per worker on the pilot).
  - The warm-up starts at the first batch, so start-up is outside the measurement window but inside the calibration time t_cal.
  - On Linux, workers are forked and start much faster.
- **Regret.** In E2 the throughput of the split each method chooses is read from E1 of the same laptop.
- **Repeats.** A run whose batch-time coefficient of variation exceeds 0.25 is repeated once, and both runs enter the mean.
- **η.** η = R_obs / R_iso is logged unclipped and is not used to choose the split.

## Citation and license

If you use this code, cite the paper above. Code is released under the MIT License (see `LICENSE`). OrganAMNIST is distributed by MedMNIST under CC BY 4.0.

Member guides in Indonesian: [PANDUAN_SUPER_MUDAH.md](PANDUAN_SUPER_MUDAH.md), [PANDUAN_ANGGOTA.md](PANDUAN_ANGGOTA.md), [PANDUAN_NANDANA.md](PANDUAN_NANDANA.md).
