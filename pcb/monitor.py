"""1 Hz monitor of frequency, utilization, thread count and worker memory (paper III-D, III-P)."""
import threading
import time

import psutil


class Monitor(threading.Thread):
    def __init__(self, interval=1.0):
        super().__init__(daemon=True)
        self.interval = interval
        self.samples = []
        self._stop_evt = threading.Event()
        self._proc = psutil.Process()

    def run(self):
        psutil.cpu_percent(None)
        while not self._stop_evt.wait(self.interval):
            try:
                children = self._proc.children(recursive=True)
                tree = [self._proc] + children
                threads = sum(p.num_threads() for p in tree if p.is_running())
                child_rss = max((p.memory_info().rss for p in children), default=0)
                freq = psutil.cpu_freq()
                self.samples.append({
                    "t": time.perf_counter(),
                    "freq_mhz": freq.current if freq else None,
                    "cpu_percent": psutil.cpu_percent(None),
                    "threads": threads,
                    "n_children": len(children),
                    "max_child_rss": child_rss,
                    "main_rss": self._proc.memory_info().rss,
                })
            except (psutil.Error, OSError):
                pass

    def stop(self):
        self._stop_evt.set()
        self.join(timeout=2 * self.interval)
        return self.summary()

    def summary(self):
        s = self.samples
        if not s:
            return {"n_samples": 0}
        freqs = [x["freq_mhz"] for x in s if x["freq_mhz"]]
        out = {
            "n_samples": len(s),
            "threads_max": max(x["threads"] for x in s),
            "cpu_percent_mean": sum(x["cpu_percent"] for x in s) / len(s),
            "max_child_rss": max(x["max_child_rss"] for x in s),
            "n_children_max": max(x["n_children"] for x in s),
            "main_rss": max(x["main_rss"] for x in s),
        }
        if freqs:
            med = sorted(freqs)[len(freqs) // 2]
            out.update(freq_median=med, freq_min=min(freqs),
                       throttle_flag=min(freqs) < 0.8 * med)
        return out
