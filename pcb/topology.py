"""CPU topology and the core budget B (paper Section III-E).

B holds one logical CPU per physical core (SMT siblings excluded), ordered with
performance cores first on hybrid CPUs. N = len(B).
"""
import glob
import os
import platform

import psutil


def _read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def _parse_cpu_list(text):
    cpus = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            cpus.extend(range(int(a), int(b) + 1))
        else:
            cpus.append(int(part))
    return cpus


def _linux_budget():
    """One logical CPU per physical core from sysfs; P-cores first when /sys/devices/cpu_core exists."""
    allowed = sorted(os.sched_getaffinity(0))
    seen, budget = set(), []
    for cpu in allowed:
        sib = _read(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        if sib is None:
            return allowed, "logical (sysfs topology not exposed)"
        key = tuple(_parse_cpu_list(sib))
        if key not in seen:
            seen.add(key)
            budget.append(cpu)
    pcores = _read("/sys/devices/cpu_core/cpus")
    if pcores:
        pset = set(_parse_cpu_list(pcores))
        budget.sort(key=lambda c: (c not in pset, c))
    return budget, "physical (sysfs)"


def _heuristic_budget():
    """Windows/macOS fallback. Assumes SMT siblings are adjacent logical CPUs (0,1),(2,3),...
    and, on hybrid CPUs, that the SMT-capable P-cores come first (true for Intel 12th-14th gen
    laptops on Windows). Check the result and override `budget.cpus` in the config if needed."""
    logical = psutil.cpu_count(logical=True)
    physical = psutil.cpu_count(logical=False) or logical
    if logical == physical:
        return list(range(logical)), "physical (no SMT)"
    smt_cores = logical - physical  # cores with 2 threads, assuming at most 2 threads per core
    paired = list(range(0, 2 * smt_cores, 2))
    single = list(range(2 * smt_cores, logical))
    return paired + single, "physical (heuristic: adjacent SMT siblings, P-cores first)"


def core_budget(override=None):
    """Return (B, source). `override` is a list of logical CPU ids from the config."""
    if override and override != "auto":
        return [int(c) for c in override], "config override"
    if platform.system() == "Linux":
        try:
            return _linux_budget()
        except Exception:  # noqa: BLE001
            pass
    return _heuristic_budget()


def describe():
    info = {
        "logical_cpus": psutil.cpu_count(logical=True),
        "physical_cores": psutil.cpu_count(logical=False),
    }
    if platform.system() == "Linux":
        info["smt_active"] = _read("/sys/devices/system/cpu/smt/active")
        info["p_cores_sysfs"] = _read("/sys/devices/cpu_core/cpus")
        info["e_cores_sysfs"] = _read("/sys/devices/cpu_atom/cpus")
        info["caches_cpu0"] = [
            {k: _read(f"{d}/{k}") for k in ("level", "type", "size")}
            for d in sorted(glob.glob("/sys/devices/system/cpu/cpu0/cache/index*"))
        ]
    return info
