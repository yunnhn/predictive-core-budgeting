"""Predictive Core Budgeting (PCB).

Splits a fixed budget of N physical cores between PyTorch DataLoader workers (n_p)
and intra-op computation threads (n_t) for CPU-only training (paper Section III).
"""
import torch

# Recorded at import, before anything calls torch.set_num_threads (PyTorch default baseline).
DEFAULT_THREADS = torch.get_num_threads()

__all__ = ["DEFAULT_THREADS"]
