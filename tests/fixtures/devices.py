"""Whether hardware tests can run here."""

import functools


@functools.lru_cache(maxsize=None)
def mps_usable() -> bool:
    """An allocation on MPS works. Virtual Macs, GitHub's runners among them, may report the backend as available and
    then fail on the first tensor."""
    import torch

    if not torch.backends.mps.is_available():
        return False
    try:
        return float((torch.ones(4, device="mps") * 2).sum()) == 8.0
    except RuntimeError:
        return False


if __name__ == "__main__":                       # the macOS job reports what it could not cover
    print("yes" if mps_usable() else "no")
