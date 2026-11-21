"""PyTorch default: num_workers = 0, library-default intra-op threads, no affinity."""
from pcb import DEFAULT_THREADS


def select(sess, ctx):
    return {"n_p": 0, "n_t": DEFAULT_THREADS, "mode": "none", "tuning_s": 0.0, "log": {}}
