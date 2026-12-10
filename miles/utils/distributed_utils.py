from contextlib import contextmanager
from datetime import timedelta
from typing import Any

import torch
import torch.distributed as dist
from packaging.version import parse
from torch.distributed.distributed_c10d import (
    Backend,
    PrefixStore,
    Store,
    _new_process_group_helper,
    _world,
    default_pg_timeout,
    rendezvous,
)

from miles.utils.ft_utils.process_group_utils import GeneralPGUtil

GLOO_GROUP = None


def init_gloo_group():
    """Initialize Gloo group for distributed communication."""
    global GLOO_GROUP
    if GLOO_GROUP is None:
        GLOO_GROUP = dist.new_group(backend="gloo")
    return GLOO_GROUP


def get_gloo_group():
    """Get the Gloo group for distributed communication."""
    global GLOO_GROUP
    if GLOO_GROUP is None:
        raise RuntimeError("Gloo group has not been initialized. Call _init_gloo_group() first.")
    return GLOO_GROUP


@contextmanager
def one_rank_at_a_time():
    for rank in range(dist.get_world_size()):
        if rank == dist.get_rank():
            yield
        dist.barrier(group=get_gloo_group())


# Copy from pytorch to allow creating multiple main groups.
# https://github.com/pytorch/pytorch/blob/main/torch/distributed/distributed_c10d.py
def init_process_group(
    backend: str | Backend = None,
    init_method: str | None = None,
    timeout: timedelta | None = None,
    world_size: int = -1,
    rank: int = -1,
    store: Store | None = None,
    group_name: str = None,
    pg_options: Any | None = None,
):
    assert (store is None) or (init_method is None), "Cannot specify both init_method and store."

    if store is not None:
        assert world_size > 0, "world_size must be positive if using store"
        assert rank >= 0, "rank must be non-negative if using store"
    elif init_method is None:
        init_method = "env://"

    if backend:
        backend = Backend(backend)
    else:
        backend = Backend("undefined")

    if timeout is None:
        timeout = default_pg_timeout

    # backward compatible API
    if store is None:
        rendezvous_iterator = rendezvous(init_method, rank, world_size, timeout=timeout)
        store, rank, world_size = next(rendezvous_iterator)
        store.set_timeout(timeout)

        # Use a PrefixStore to avoid accidental overrides of keys used by
        # different systems (e.g. RPC) in case the store is multi-tenant.
        store = PrefixStore(group_name, store)

    # NOTE: The pg_options parameter was renamed into backend_options in PyTorch 2.6.0
    # https://github.com/pytorch/pytorch/commit/a0c7029a75628cd5fa8df83c0de0ea98ee7fd844
    # We need to determine the appropriate parameter name based on PyTorch version
    pg_options_param_name = "backend_options" if parse(torch.__version__) >= parse("2.6") else "pg_options"
    pg, _ = _new_process_group_helper(
        world_size,
        rank,
        [],
        backend,
        store,
        group_name=group_name,
        **{pg_options_param_name: pg_options},
        timeout=timeout,
    )

    _world.pg_group_ranks[pg] = {i: i for i in range(world_size)}

    return pg


def distributed_masked_whiten(
    values: torch.Tensor,
    mask: torch.Tensor,
    process_group: dist.ProcessGroup | None = None,
    shift_mean: bool = True,
    epsilon: float = 1e-8,
    *,
    unbiased: bool = True,
):
    """
    Performs whitening on a tensor using global statistics from all participating GPUs.

    It calculates the global mean and variance across all ranks in the default
    process group (the WORLD) and uses these global statistics to normalize the
    local data on each rank.

    Args:
        values (torch.Tensor): The local tensor of values to whiten.
        mask (torch.Tensor): The local mask corresponding to the values.
        process_group: The process group for all_reduce.
                      If None, uses the default world group.
        shift_mean (bool): If True, the output is zero-mean. Defaults to True.
        epsilon (float): A small value for numerical stability.
        unbiased (bool): Apply the sample-variance correction for a binary mask.
            Set False for population moments with fractional token weights.

    Returns:
        torch.Tensor: The locally whitened tensor using global statistics.
    """
    # Mask before squaring: a large excluded advantage must not overflow
    # and poison the reduction through inf * 0.
    active = mask != 0
    # Fractional prompt weights require enough precision in both the weighted
    # sum and its mass to center even a batch with a large common offset.
    stat_dtype = torch.float32 if unbiased else torch.float64
    observed = values.masked_fill(~active, 0).to(stat_dtype)
    stats = [(observed * mask).sum(), mask.sum(dtype=stat_dtype)]
    if unbiased:
        stats.append((observed.square() * mask).sum())
    totals = torch.stack(stats)
    pg = GeneralPGUtil.create(process_group)
    pg.all_reduce(totals, process_group, op=dist.ReduceOp.SUM)
    mass = totals[1].item()
    if mass == 0:
        raise ValueError("The global mask sum across all participating GPUs is zero.")

    mean = totals[0] / mass
    if unbiased:
        variance = totals[2] / mass - mean.square()
        if mass >= 2:
            variance *= mass / (mass - 1)
    else:
        # Center first to retain small within-batch differences around a large mean.
        variance = ((observed - mean).masked_fill(~active, 0).square() * mask).sum()
        pg.all_reduce(variance, process_group, op=dist.ReduceOp.SUM)
        variance /= mass

    centered = values - mean if unbiased else values.to(stat_dtype) - mean
    denominator = variance.clamp_min(0) + epsilon
    inv_std = denominator.rsqrt()
    if epsilon == 0:
        inv_std = torch.where(denominator > 0, inv_std, 0)
    whitened_values = centered * inv_std

    if not shift_mean:
        whitened_values += mean

    return whitened_values.to(values.dtype) if values.is_floating_point() else whitened_values
