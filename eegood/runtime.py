from __future__ import annotations

import os

import torch


def configure_runtime(cpu_threads: int = 16) -> int:
    """Limit CPU thread usage across torch and common BLAS backends."""
    threads = max(1, int(cpu_threads))

    # Set environment variables for libraries that honor runtime env checks.
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
    os.environ["NUMEXPR_NUM_THREADS"] = str(threads)

    torch.set_num_threads(threads)
    if hasattr(torch, "set_num_interop_threads"):
        torch.set_num_interop_threads(max(1, min(threads, 2)))

    # Runtime clamp for threadpools used by numpy/scipy/sklearn.
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(limits=threads)
    except Exception:
        pass

    return threads
