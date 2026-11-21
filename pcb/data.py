"""Datasets and the two preprocessing workloads (paper Section III-C).

L (light) : 28x28 arrays in memory -> float, /255, normalize(0.5, 0.5), 3 channels.
H (heavy) : 224x224 JPEG files on disk -> PIL decode -> RandomResizedCrop(224, (0.8, 1.0))
            -> RandomRotation(15) -> Grayscale(3) -> ToTensor -> Normalize(0.5, 0.5).
H+shift   : H plus ColorJitter(0.2, 0.2) and GaussianBlur(5) (E3b workload change).
Validation/test never use random operations.
"""
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

MEDMNIST = {"organamnist": "OrganAMNIST", "organsmnist": "OrganSMNIST"}
N_CLASSES = 11


# ---------- transforms (top-level classes so they pickle under spawn) ----------
class LightTransform:
    def __call__(self, arr):  # arr: uint8 HxW numpy
        x = torch.from_numpy(np.ascontiguousarray(arr)).float().div_(255.0)
        x = (x - 0.5) / 0.5
        return x.unsqueeze(0).expand(3, -1, -1).contiguous()


def heavy_transform(train=True, shift=False):
    import torchvision.transforms as T

    norm = [T.Grayscale(3), T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)]
    # paper III-B: rotation, crop to 112 x 112, color jitter and blur, then normalization
    if not train:
        return T.Compose([T.Resize(112)] + norm)
    ops = [T.RandomRotation(15), T.RandomResizedCrop(112), T.ColorJitter(brightness=0.2, contrast=0.2),
           T.GaussianBlur(5)]
    return T.Compose(ops + norm)


# ---------- datasets ----------
class ArrayDataset(Dataset):
    """Light workload: images already in memory."""

    def __init__(self, imgs, labels, transform=None):
        self.imgs, self.labels = imgs, labels.reshape(-1).astype(np.int64)
        self.transform = transform or LightTransform()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.transform(self.imgs[i]), int(self.labels[i])


class JpegDataset(Dataset):
    """Heavy workload: one JPEG file per image, decoded on every access."""

    def __init__(self, folder, transform):
        self.folder = folder
        self.labels = np.load(os.path.join(folder, "labels.npy")).reshape(-1).astype(np.int64)
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        with Image.open(os.path.join(self.folder, f"{i:06d}.jpg")) as im:
            img = im.convert("L")
        return self.transform(img), int(self.labels[i])


# ---------- raw arrays ----------
def subset_indices(n_total, n_sub, seed=0):
    """First n_sub indices of a fixed permutation (seed 0), as in Section III-C."""
    perm = np.random.RandomState(seed).permutation(n_total)
    return np.sort(perm[: min(n_sub, n_total)]) if n_sub else np.arange(n_total)


def load_arrays(name, split, size, root, n_sub=None):
    """Return (imgs uint8 [n,size,size], labels [n]) for the requested split/subset."""
    if name == "synthetic":
        n = n_sub or 2048
        rs = np.random.RandomState({"train": 0, "val": 1, "test": 2}[split])
        return rs.randint(0, 256, (n, size, size), dtype=np.uint8), rs.randint(0, N_CLASSES, n)
    import medmnist

    cls = getattr(medmnist, MEDMNIST[name])
    os.makedirs(root, exist_ok=True)
    ds = cls(split=split, download=True, size=size, root=root)
    idx = subset_indices(len(ds.labels), n_sub) if (split == "train" and n_sub) else np.arange(len(ds.labels))
    return ds.imgs[idx], ds.labels[idx].reshape(-1)


def jpeg_folder(root, name, split, n_sub):
    return os.path.join(root, f"{name}_224_jpeg", f"{split}_{n_sub or 'all'}")


def export_jpeg(name, split, root, n_sub=None, quality=95):
    """One-off export of the 224x224 images to JPEG files (not timed)."""
    out = jpeg_folder(root, name, split, n_sub)
    if os.path.exists(os.path.join(out, "labels.npy")):
        return out
    imgs, labels = load_arrays(name, split, 224, root, n_sub)
    os.makedirs(out, exist_ok=True)
    for i, a in enumerate(imgs):
        Image.fromarray(a).save(os.path.join(out, f"{i:06d}.jpg"), quality=quality)
    np.save(os.path.join(out, "labels.npy"), labels)
    return out


def build_dataset(name, workload, split="train", root="datasets", n_sub=None, shift=False):
    train = split == "train"
    if workload == "L":
        imgs, labels = load_arrays(name, split, 28, root, n_sub if train else None)
        return ArrayDataset(imgs, labels)
    if workload == "H":
        folder = export_jpeg(name, split, root, n_sub if train else None)
        return JpegDataset(folder, heavy_transform(train=train, shift=shift))
    raise ValueError(f"unknown workload {workload}")
