"""Allocation methods compared in E2 (paper Table VII).

Every method exposes select(sess, ctx) -> dict(n_p, n_t, mode, tuning_s, log).
`n_t = None` with mode "none" means "leave PyTorch's default thread count".
The exhaustive oracle is not a method: it is taken from the E1 sweep in analysis/stats.py.
"""
from . import autotune_style, default, equal, intel_style, manual, plumber_style, proposed

METHODS = {
    "pcb": proposed.select,
    "pcb_reliable": proposed.select_reliable,
    "pcb_isolated_only": proposed.select_isolated_only,
    "default": default.select,
    "equal": equal.select,
    "manual": manual.select,
    "plumber_style": plumber_style.select,
    "autotune_style": autotune_style.select,
    "intel_style": intel_style.select,
}
