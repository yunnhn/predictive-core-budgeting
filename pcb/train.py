"""Epoch-based training with per-iteration timing, optional online adaptation and validation.

Used by E3b (online adaptation under a workload shift) and E4 (correctness check).
Per epoch: w_i = time blocked in next(), c_i = step time, D_e = sum(w_i + c_i),
delta_e = DataLoader rebuild time, omega_e = sum(w_i) / D_e, X_e = samples / (D_e + delta_e)  (Eq. 8).
"""
import gc
import time

import torch
from torch.utils.data import DataLoader, Subset

from .data import heavy_transform


@torch.no_grad()
def evaluate(sess, ds, n_workers=0):
    sess.model.eval()
    dl = DataLoader(ds, batch_size=256, shuffle=False, num_workers=n_workers)
    correct = total = 0
    loss_sum = 0.0
    for x, y in dl:
        out = sess.model(x)
        loss_sum += float(torch.nn.functional.cross_entropy(out, y, reduction="sum"))
        correct += int((out.argmax(1) == y).sum())
        total += y.numel()
    return {"val_acc": correct / total, "val_loss": loss_sum / total}


def run_epochs(sess, n_p, mode, epochs, epoch_subset=None, adapter=None, shift_epoch=None,
               val_ds=None, seed=0, log=None):
    """Train for `epochs` passes over a fixed subset; returns per-epoch records."""
    train_ds = Subset(sess.ds, range(min(epoch_subset, len(sess.ds)))) if epoch_subset else sess.ds
    records, dl, it_np, it = [], None, None, None
    for e in range(1, epochs + 1):
        rebuild = dl is None or n_p != it_np
        if shift_epoch and e == shift_epoch and sess.workload == "H":
            sess.ds.transform = heavy_transform(train=True, shift=True)  # extra augmentation
            rebuild = True
        delta = 0.0
        if rebuild:
            t = time.perf_counter()
            it = dl = None  # drop the old iterator too, so its persistent workers shut down
            gc.collect()
            sess.apply(n_p, sess.N - n_p if mode != "none" else None, mode)
            dl = sess.loader(n_p, mode, dataset=train_ds, seed=seed + e)
            it_np = n_p
            delta = time.perf_counter() - t
        wait = comp = 0.0
        samples, losses = 0, []
        it = iter(dl)
        while True:
            ta = time.perf_counter()
            try:
                x, y = next(it)
            except StopIteration:
                break
            tb = time.perf_counter()
            losses.append(sess.step(x, y))
            tc = time.perf_counter()
            wait += tb - ta
            comp += tc - tb
            samples += x.size(0)
        D = wait + comp
        rec = {"epoch": e, "n_p": n_p, "n_t": torch.get_num_threads(), "mode": mode, "samples": samples,
               "D_e": D, "delta_e": delta, "omega": wait / D if D else 0.0,
               "X_e": samples / (D + delta) if D else 0.0, "train_loss": sum(losses) / max(1, len(losses)),
               "shifted": bool(shift_epoch and e >= shift_epoch)}
        if val_ds is not None:
            rec.update(evaluate(sess, val_ds))
        if adapter is not None:
            n_p = adapter.update(e, rec["omega"], rec["X_e"], n_p)
            rec["next_n_p"] = n_p
        records.append(rec)
        if log:
            log(rec)
    it = dl = None
    gc.collect()
    return records
