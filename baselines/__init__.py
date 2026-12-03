"""Allocation methods compared in E2 (paper Table IV).

Every method exposes select(sess, ctx) -> dict(n_p, n_t, mode, tuning_s, log).
`n_t = None` with mode "none" means "leave PyTorch's default thread count".
The exhaustive oracle is not a method: it is taken from the E1 sweep in analysis/stats.py.
"""
from . import autotune_style, default, equal, grid_only, intel_style, manual, plumber_style, proposed, short_sweep

METHODS = {
    "pcb": proposed.select,
    "pcb_v1": proposed.select_v1,
    "default": default.select,
    "equal": equal.select,
    "manual": manual.select,
    "short_sweep": short_sweep.select,
    "grid_only": grid_only.select,  # ablation (b), reviewer V2 [18]
    "plumber_style": plumber_style.select,
    "autotune_style": autotune_style.select,
    "intel_style": intel_style.select,
}
