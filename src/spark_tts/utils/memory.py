"""Best-effort device memory cleanup."""

import torch


def clear_cuda_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
