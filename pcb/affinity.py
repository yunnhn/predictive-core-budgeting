"""CPU affinity and thread limits (paper Sections III-D and III-E).

Modes
  pinned : main process -> B_t (first n_t CPUs of B), worker i -> B_p[i] (last n_p CPUs of B)
  count  : every process may run on all of B; only the thread/process counts are set
  none   : no affinity at all (PyTorch default baseline)
"""
import json
import os
import platform
import random

import numpy as np
import psutil
import torch

_ALL_CPUS = list(range(psutil.cpu_count(logical=True)))


def split_budget(budget, n_p):
    """B_t = first N - n_p CPUs (P-cores first), B_p = remaining n_p CPUs."""
    n_t = len(budget) - n_p
    return list(budget[:n_t]), list(budget[n_t:])


def set_process_affinity(cpus):
    """Pin every thread of the current process to `cpus`.

    On Linux sched_setaffinity acts per thread, so all existing tasks are updated;
    on Windows the process mask applies to all threads."""
    cpus = sorted(set(int(c) for c in cpus))
    if platform.system() == "Linux":
        for tid in os.listdir("/proc/self/task"):
            try:
                os.sched_setaffinity(int(tid), cpus)
            except OSError:
                pass
    else:
        try:
            psutil.Process().cpu_affinity(cpus)
        except (AttributeError, psutil.Error, OSError):
            pass  # macOS has no affinity API; counts still apply


def reset_affinity():
    set_process_affinity(_ALL_CPUS)


def main_affinity_for(mode, budget, n_p):
    if mode == "pinned":
        return split_budget(budget, n_p)[0]
    if mode == "count":
        return list(budget)
    return _ALL_CPUS


class WorkerInit:
    """DataLoader worker_init_fn. Picklable (works with spawn on Windows).

    Limits the worker to one intra-op thread and one BLAS/OpenMP thread, seeds its
    generators, optionally pins it to one CPU of B_p, and logs what it ended up with."""

    def __init__(self, pin_cpus=None, log_path=None):
        self.pin_cpus = list(pin_cpus) if pin_cpus else None
        self.log_path = log_path

    def __call__(self, worker_id):
        torch.set_num_threads(1)
        try:
            from threadpoolctl import threadpool_limits

            self._limits = threadpool_limits(limits=1)  # keep a reference so the limit stays
        except ImportError:
            pass
        seed = torch.initial_seed() % 2**32
        random.seed(seed)
        np.random.seed(seed)
        if self.pin_cpus:
            set_process_affinity([self.pin_cpus[worker_id % len(self.pin_cpus)]])
        if self.log_path:
            try:
                aff = psutil.Process().cpu_affinity()
            except (AttributeError, psutil.Error):
                aff = None
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"worker_id": worker_id, "pid": os.getpid(),
                                    "torch_threads": torch.get_num_threads(),
                                    "affinity": aff}) + "\n")
