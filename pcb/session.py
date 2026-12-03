"""Measurement engine: probes and end-to-end throughput (paper Sections III-F and III-N).

A probe = warm-up W seconds (discarded, includes worker start-up) + window M seconds.
Throughput X = samples whose optimizer step finished inside the window / window length (Eq. 9).
"""
import copy
import gc
import itertools
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import DEFAULT_THREADS
from .affinity import WorkerInit, main_affinity_for, reset_affinity, set_process_affinity, split_budget
from .data import build_dataset
from .diag import n_children
from .models import build_model, build_optimizer
from .monitor import Monitor


class Session:
    """One cell (dataset x workload x model) on one machine."""

    def __init__(self, dataset, workload, model, batch, budget, root="datasets", n_sub=12800,
                 seed=0, log_dir="results/raw", time_scale=1.0, cv_limit=0.25, mode="count"):
        self.dataset_name, self.workload, self.model_name = dataset, workload, model
        self.batch, self.budget, self.N = batch, list(budget), len(budget)
        self.root, self.n_sub, self.seed = root, n_sub, seed
        self.time_scale, self.cv_limit = time_scale, cv_limit
        # affinity mode for every split the methods run; the paper uses count-only (no pinning)
        self.mode = mode
        os.makedirs(log_dir, exist_ok=True)
        self.worker_log = os.path.join(log_dir, "workers.jsonl")
        self.ds = build_dataset(dataset, workload, "train", root, n_sub)
        self._cached = None
        self.new_model(seed)

    # ---- model state ----
    def new_model(self, seed):
        self.model = build_model(self.model_name, seed)
        self.opt = build_optimizer(self.model)
        self.lossf = torch.nn.CrossEntropyLoss()
        self.snapshot()

    def snapshot(self):
        self._state = (copy.deepcopy(self.model.state_dict()), copy.deepcopy(self.opt.state_dict()))

    def restore(self):
        self.model.load_state_dict(self._state[0])
        self.opt.load_state_dict(self._state[1])

    def step(self, x, y):
        self.model.train()
        loss = self.lossf(self.model(x), y)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        return loss.item()

    # ---- configuration ----
    def apply(self, n_p, n_t, mode):
        """Set computation threads and main-process affinity for split (n_p, n_t)."""
        if mode == "none":
            reset_affinity()
            torch.set_num_threads(n_t or DEFAULT_THREADS)
        else:
            set_process_affinity(main_affinity_for(mode, self.budget, n_p))
            torch.set_num_threads(max(1, n_t))

    def loader(self, n_p, mode, dataset=None, shuffle=True, seed=None, persistent=True):
        ds = dataset if dataset is not None else self.ds
        g = torch.Generator()
        g.manual_seed(self.seed if seed is None else seed)
        pin = split_budget(self.budget, n_p)[1] if (mode == "pinned" and n_p > 0) else None
        kw = dict(batch_size=self.batch, shuffle=shuffle, drop_last=shuffle, num_workers=n_p, generator=g)
        if n_p > 0:
            kw.update(worker_init_fn=WorkerInit(pin, self.worker_log), persistent_workers=persistent,
                      prefetch_factor=2)
        return DataLoader(ds, **kw)

    def _d(self, seconds):
        return max(0.5, seconds * self.time_scale)

    # ---- probes ----
    def measure(self, n_p, n_t, mode="pinned", warm=2.0, window=5.0, train=True, seed=None, monitor=True):
        """Run the loop for one split and return throughput, waiting fraction and diagnostics.

        train=False gives the isolated data-preparation probe P(n) (no model)."""
        warm, window = self._d(warm), self._d(window)
        if seed is None:  # probes of the methods (paper Table II: calibration probes use 1000 + seed)
            seed = 1000 + self.seed
        children_before = n_children()  # leftover workers from earlier probes (reviewer V2 [25])
        self.apply(n_p, n_t, mode)
        dl = self.loader(n_p, mode, seed=seed)
        mon = Monitor() if monitor else None
        if mon:
            mon.start()
        t0 = time.perf_counter()
        it = iter(dl)
        ts = t_first = None
        rec, extended = [], False
        while True:
            ta = time.perf_counter()
            try:
                x, y = next(it)
            except StopIteration:
                it = iter(dl)
                continue
            tb = time.perf_counter()
            if train:
                self.step(x, y)
            tc = time.perf_counter()
            if t_first is None:
                t_first = tb - t0
            if ts is None:
                # warm-up counts from the first batch, so slow worker start-up (Windows spawn) stays out of the window
                if tc - (t0 + t_first) >= warm:
                    ts = tc
                continue
            rec.append((tc, x.size(0), tb - ta, tc - tb))
            if tc - ts >= window:
                bt = np.array([r[2] + r[3] for r in rec])
                cv = float(bt.std() / bt.mean()) if len(bt) > 1 else 0.0
                break
        te = rec[-1][0]
        samples = sum(r[1] for r in rec)
        wait = sum(r[2] for r in rec)
        comp = sum(r[3] for r in rec)
        del it, dl
        gc.collect()
        out = {
            "n_p": n_p, "n_t": n_t if mode != "none" else (n_t or DEFAULT_THREADS), "mode": mode,
            "train": train, "X": samples / (te - ts), "omega": wait / (wait + comp) if (wait + comp) else 0.0,
            "cv": cv, "extended": extended, "n_batches": len(rec), "startup_s": t_first,
            "window_s": te - ts, "wall_s": time.perf_counter() - t0, "children_before": children_before,
        }
        if mon:
            out["monitor"] = mon.stop()
        return out

    def iso_T(self, n, warm=2.0, window=5.0):
        """Isolated computation probe T(n): 8 pre-built batches, n threads, no workers; pinned mode: first n CPUs of B, count mode: all of B."""
        warm, window = self._d(warm), self._d(window)
        if self._cached is None:
            self.apply(0, self.N, "count")
            dl = DataLoader(self.ds, batch_size=self.batch, shuffle=False, num_workers=0)
            self._cached = list(itertools.islice(dl, 8))
        if self.mode == "pinned":
            set_process_affinity(self.budget[:n])
        elif self.mode == "count":  # same N-CPU mask as the splits it predicts (V2 review [21])
            set_process_affinity(self.budget)
        else:
            reset_affinity()
        torch.set_num_threads(n)
        t0 = time.perf_counter()
        ts, samples, k = None, 0, 0
        while True:
            x, y = self._cached[k % len(self._cached)]
            k += 1
            self.step(x, y)
            t = time.perf_counter()
            if ts is None:
                if t - t0 >= warm:
                    ts = t
                continue
            samples += x.size(0)
            if t - ts >= window:
                return {"n": n, "X": samples / (t - ts), "window_s": t - ts}

    def iso_P(self, n, warm=2.0, window=5.0):
        """Isolated data-preparation probe P(n): n workers, batches discarded."""
        r = self.measure(n, 1, self.mode, warm, window, train=False)
        return {"n": n, "X": r["X"], "startup_s": r["startup_s"],
                "worker_rss": r.get("monitor", {}).get("max_child_rss", 0)}

    def close(self):
        reset_affinity()
        torch.set_num_threads(DEFAULT_THREADS)
