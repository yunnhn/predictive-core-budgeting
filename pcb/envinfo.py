"""Environment record (paper Table II). Missing fields are stored as "not exposed"."""
import io
import os
import platform
import sys
import time
from contextlib import redirect_stdout

import psutil
import torch

from . import DEFAULT_THREADS
from .topology import core_budget, describe

NE = "not exposed"


def _version(mod):
    try:
        return __import__(mod).__version__
    except Exception:  # noqa: BLE001
        return NE


def _cpu_model():
    try:
        import cpuinfo  # py-cpuinfo

        info = cpuinfo.get_cpu_info()
        return info.get("brand_raw", NE), {k: info.get(k, NE) for k in
                                           ("l2_cache_size", "l3_cache_size", "hz_advertised_friendly", "arch")}
    except Exception:  # noqa: BLE001
        pass
    if platform.system() == "Linux":
        try:
            for line in open("/proc/cpuinfo"):
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip(), {}
        except OSError:
            pass
    return platform.processor() or NE, {}


def _numpy_config():
    try:
        import numpy as np

        buf = io.StringIO()
        with redirect_stdout(buf):
            np.show_config()
        return buf.getvalue()[:4000]
    except Exception:  # noqa: BLE001
        return NE


def _power():
    try:
        b = psutil.sensors_battery()
        return {"plugged": b.power_plugged, "percent": b.percent} if b else NE
    except Exception:  # noqa: BLE001
        return NE


def record(budget_override=None, machine=None) -> dict:
    model, extra = _cpu_model()
    budget, source = core_budget(budget_override)
    freq = psutil.cpu_freq()
    try:
        aff = psutil.Process().cpu_affinity()
    except (AttributeError, psutil.Error):
        aff = NE
    return {
        "type": "env",
        "machine": machine or platform.node(),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "cpu_model": model,
        "cpu_extra": extra,
        "topology": describe(),
        "budget": budget,
        "budget_source": source,
        "N": len(budget),
        "freq_mhz": {"current": freq.current, "min": freq.min, "max": freq.max} if freq else NE,
        "memory_total_gb": round(psutil.virtual_memory().total / 2**30, 2),
        "memory_available_gb": round(psutil.virtual_memory().available / 2**30, 2),
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "versions": {m: _version(m) for m in ("torch", "torchvision", "numpy", "PIL", "medmnist", "psutil", "threadpoolctl")},
        "torch_default_threads": DEFAULT_THREADS,
        "torch_interop_threads": torch.get_num_interop_threads(),
        "torch_config": torch.__config__.show(),
        "torch_parallel_info": torch.__config__.parallel_info(),
        "numpy_config": _numpy_config(),
        "env_vars": {k: os.environ.get(k, "unset") for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
        "process_affinity": aff,
        "power": _power(),
        "mp_start_method": __import__("multiprocessing").get_start_method(allow_none=True) or "default",
        "cloud_session": {k: os.environ.get(k) for k in ("KAGGLE_KERNEL_RUN_TYPE", "COLAB_RELEASE_TAG", "KAGGLE_URL_BASE") if os.environ.get(k)},
    }
