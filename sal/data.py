from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

import fcntl
import shutil


def _with_file_lock(lock_path: Path):
    class _LockCtx:
        def __enter__(self):
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = lock_path.open("w")
            fcntl.flock(self._fh, fcntl.LOCK_EX)
            return self

        def __exit__(self, exc_type, exc, tb):
            fcntl.flock(self._fh, fcntl.LOCK_UN)
            self._fh.close()
            return False

    return _LockCtx()


def _load_cifar10_split(root: str, train: bool, transform) -> Dataset:
    lock_path = Path(root) / ".cifar10_download.lock"
    last_err: Optional[Exception] = None
    for attempt in range(3):
        try:
            with _with_file_lock(lock_path):
                return datasets.CIFAR10(root=root, train=train, download=True, transform=transform)
        except RuntimeError as err:
            last_err = err
            # Handle transient/corrupted artifacts from concurrent download/extract attempts.
            if "Dataset not found or corrupted" not in str(err):
                raise
            root_path = Path(root)
            tar_path = root_path / "cifar-10-python.tar.gz"
            extracted = root_path / "cifar-10-batches-py"
            if tar_path.exists():
                tar_path.unlink()
            if extracted.exists():
                shutil.rmtree(extracted)
            if attempt == 2:
                raise
    if last_err is not None:
        raise last_err
    raise RuntimeError("Unexpected CIFAR-10 load failure.")


@dataclass
class CIFAR10Bundle:
    train_loader: DataLoader
    test_loader: DataLoader
    input_dim: int = 32 * 32 * 3
    num_classes: int = 10


def _subset(dataset: Dataset, n: Optional[int], seed: int) -> Dataset:
    if n is None or n >= len(dataset):
        return dataset
    g = torch.Generator()
    g.manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=g)[:n].tolist()
    return Subset(dataset, indices)


def build_cifar10_loaders(
    data_root: str,
    batch_size: int,
    num_workers: int,
    input_normalization: str = "standard",
    train_subset: Optional[int] = None,
    test_subset: Optional[int] = None,
    seed: int = 0,
) -> CIFAR10Bundle:
    if input_normalization not in {"standard", "none"}:
        raise ValueError("input_normalization must be one of: standard, none")

    transform_ops = [transforms.ToTensor()]
    if input_normalization == "standard":
        transform_ops.append(
            transforms.Normalize(
                mean=(0.4914, 0.4822, 0.4465),
                std=(0.2470, 0.2435, 0.2616),
            )
        )
    transform_ops.append(transforms.Lambda(lambda x: torch.flatten(x)))
    transform = transforms.Compose(transform_ops)

    train_ds = _load_cifar10_split(root=data_root, train=True, transform=transform)
    test_ds = _load_cifar10_split(root=data_root, train=False, transform=transform)

    train_ds = _subset(train_ds, train_subset, seed)
    test_ds = _subset(test_ds, test_subset, seed + 1)

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    return CIFAR10Bundle(train_loader=train_loader, test_loader=test_loader)
