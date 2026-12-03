"""Machine-state snapshot for the E2-slowdown check (reviewer V2 comment [25]).

snapshot() is slow (about 1-2 s on Windows because of typeperf), so it is only used by the
diagnosis experiment (configs/e3_diag.yaml), never inside a method's calibration.

Fields
  perf_pct      Windows "% Processor Performance" (100 = base clock; above 100 = turbo). psutil.cpu_freq()
                reports a fixed value on many Windows laptops, so this counter is the usable frequency signal.
  power_scheme  active Windows power plan (powercfg). The Windows 11 "power mode" slider is not shown here.
  plugged       on mains power or not.
  load_pct      system-wide CPU use in the 0.5 s before the snapshot (other programs running?).
  n_children    processes still alive under this Python process (leftover DataLoader workers?).
  n_python      Python processes on the whole machine.
  temp_c        CPU temperature where psutil exposes it (Linux); None on Windows/macOS.
"""
import platform
import subprocess
import time

import psutil

_COUNTER = r"\Processor Information(_Total)\% Processor Performance"


def _perf_pct():
    if platform.system() != "Windows":
        return None
    try:
        out = subprocess.run(["typeperf", _COUNTER, "-sc", "1"], capture_output=True, text=True, timeout=20).stdout
        rows = [ln for ln in out.splitlines() if ln.startswith('"') and "," in ln]
        return float(rows[-1].rsplit(",", 1)[1].strip().strip('"'))
    except Exception:  # noqa: BLE001  (counter missing, localized Windows, timeout)
        return None


def _power_scheme():
    if platform.system() != "Windows":
        return None
    try:
        out = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True, timeout=10).stdout
        return out.strip().split("(")[-1].rstrip(")") if "(" in out else out.strip()
    except Exception:  # noqa: BLE001
        return None


def _temp_c():
    try:
        temps = psutil.sensors_temperatures()
    except AttributeError:
        return None
    vals = [t.current for ts in temps.values() for t in ts if t.current]
    return max(vals) if vals else None


def n_children():
    try:
        return len(psutil.Process().children(recursive=True))
    except psutil.Error:
        return None


def snapshot():
    bat = psutil.sensors_battery()
    n_py = 0
    for p in psutil.process_iter(["name"]):
        try:
            if (p.info["name"] or "").lower().startswith("python"):
                n_py += 1
        except psutil.Error:
            pass
    return {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "perf_pct": _perf_pct(),
        "power_scheme": _power_scheme(),
        "plugged": bat.power_plugged if bat else None,
        "battery_pct": bat.percent if bat else None,
        "load_pct": psutil.cpu_percent(interval=0.5),
        "n_children": n_children(),
        "n_python": n_py,
        "mem_avail_gb": psutil.virtual_memory().available / 2 ** 30,
        "temp_c": _temp_c(),
    }
