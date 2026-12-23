"""Vectorized indexing for the in-memory IQ datasets.

The original DataLoader still owns shuffling, RNG consumption, batching and
pinning. Only fetching a list of rows is vectorized, eliminating one Python
call and two tiny tensor allocations per training sequence.
"""
import os

import torch
from torch.utils.data import DataLoader, Dataset

RESIDENT_SHARE = 0.25       # of the memory the driver recommends for this process; larger datasets are copied per batch


class _BatchedIQ(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return self.dataset[index]

    def __getitems__(self, indices):
        return self.dataset.features[indices], self.dataset.targets[indices]


def _already_batched(batch):
    return batch


class _ResidentLoader:
    """``iq_loader`` for tensors that stay on the device. A ``DataLoader`` over the row numbers still draws the order,
    so the global random state moves exactly as before and every batch holds the same rows; only the copy of each
    batch to the device is gone. Used on MPS, where that copy also waits for the GPU."""

    def __init__(self, dataset, *, batch_size, shuffle, device):
        self.dataset = dataset
        self.batch_size = batch_size
        self.device = device
        self.order = DataLoader(range(len(dataset)), batch_size=batch_size, shuffle=shuffle, collate_fn=torch.tensor)
        self.tensors = None

    def __len__(self):
        return len(self.order)

    def __iter__(self):
        if self.tensors is None:
            self.tensors = self.dataset.features.to(self.device), self.dataset.targets.to(self.device)
        rows = list(self.order)
        sizes = [len(r) for r in rows]
        features, targets = self.tensors
        for index in torch.cat(rows).to(self.device).split(sizes) if rows else ():
            yield features[index], targets[index]


def _fits(dataset, device):
    if device is None or device.type != "mps":
        return False
    size = sum(t.numel() * t.element_size() for t in (dataset.features, dataset.targets))
    return size <= RESIDENT_SHARE * torch.mps.recommended_max_memory()


def iq_loader(dataset, *, batch_size, shuffle, pin_memory, device=None):
    if os.getenv("OPENDPD_DISABLE_BATCHED_LOADER", "0") == "1":
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, pin_memory=pin_memory)
    if _fits(dataset, device):
        return _ResidentLoader(dataset, batch_size=batch_size, shuffle=shuffle, device=device)
    return DataLoader(_BatchedIQ(dataset), batch_size=batch_size, shuffle=shuffle,
                      pin_memory=pin_memory, collate_fn=_already_batched)
