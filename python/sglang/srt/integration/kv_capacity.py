"""Startup capacity negotiation; external resource authority stays in the adapter."""
from dataclasses import dataclass
from typing import Callable, Optional

from sglang.srt.runtime_context import get_parallel, get_schedule
from sglang.srt.integration.external_pool import logical_kv_page_size, physical_kv_storage_page_size


@dataclass(frozen=True)
class CapacityProfile:
    """Readonly startup KV capacity description handed to external adapters."""

    device: str
    page_size: int
    tp_rank: int
    tp_size: int
    pp_rank: int
    pp_size: int
    attn_dp_size: int
    max_total_tokens: Optional[int] = None
    has_mamba_config: bool = False
    configured_max_mamba_cache_size: Optional[int] = None
    restore_state_slots: Optional[Callable[[int], None]] = None
    proposed_tokens: int = 0


def _device(kvc):
    device = str(kvc.device)
    if device == "cpu" or ":" in device:
        return device
    return f"{device}:{kvc.gpu_id}"


def prepare_capacity(kvc):
    from sglang.srt.mem_cache.request_cache import RequestCache

    if RequestCache is None:
        return None
    barrier = getattr(RequestCache, "kv_pool_barrier", None)
    if barrier is not None:
        barrier(device_id=kvc.gpu_id)
    if not kvc.server_args.enable_omni_kv_cache:
        return None
    parallel = get_parallel()
    cache = RequestCache.get_instance()
    prepare_profile = getattr(cache, "prepare_capacity_profile", None)
    if callable(prepare_profile):
        def _restore_state_slots(slots: int) -> None:
            from sglang.srt.runtime_context import get_context
            get_context().override("external_state_pool.restore", max_mamba_cache_size=slots)

        return prepare_profile(
            CapacityProfile(
                device=_device(kvc),
                page_size=logical_kv_page_size(cache, kvc.page_size),
                tp_rank=parallel.tp_rank,
                tp_size=parallel.tp_size,
                pp_rank=getattr(parallel, "pp_rank", 0),
                pp_size=getattr(parallel, "pp_size", 1),
                attn_dp_size=kvc.attn_dp_size,
                max_total_tokens=get_schedule().max_total_tokens,
                has_mamba_config=kvc.mambaish_config is not None,
                configured_max_mamba_cache_size=get_schedule().max_mamba_cache_size,
                restore_state_slots=_restore_state_slots,
            )
        )
    storage_page = physical_kv_storage_page_size(cache, kvc.page_size)
    negotiation_rank = getattr(cache, '_request_rank', parallel.tp_rank)
    negotiation_width = getattr(cache, 'tp_size', parallel.tp_size)
    pages = cache.finalized_global_params_page_count(
        name="kv_cache", page_size=logical_kv_page_size(cache, kvc.page_size), device=_device(kvc),
        rank=negotiation_rank, tp_size=negotiation_width,
    )
    if pages is None:
        return None
    if isinstance(pages, bool) or not isinstance(pages, int) or pages <= 0:
        raise RuntimeError("finalized shared KV page count must be positive")
    tokens = pages * storage_page
    limit = get_schedule().max_total_tokens
    if limit is not None and tokens > limit:
        raise RuntimeError("finalized shared KV capacity exceeds configured token limit")
    project = getattr(cache, 'restored_global_params_resource_capacities', None)
    if project is not None:
        groups = project(name='kv_cache', device=_device(kvc))
        state_capacities = {item['slots'] for item in groups if item['kind'] == 'state_slots'}
        if state_capacities:
            if len(state_capacities) != 1 or kvc.mambaish_config is None:
                raise RuntimeError('sealed linear state geometry differs from the requested engine')
            slots = state_capacities.pop()
            configured = get_schedule().max_mamba_cache_size
            if configured is not None and configured // kvc.attn_dp_size != slots:
                raise RuntimeError('sealed linear state capacity differs from configured max_mamba_cache_size')
            from sglang.srt.runtime_context import get_context
            get_context().override('external_state_pool.restore', max_mamba_cache_size=slots)
    return tokens


def negotiate_capacity(kvc, configurator, config):
    from sglang.srt.mem_cache.request_cache import RequestCache

    if RequestCache is None:
        return config
    shared = kvc.server_args.enable_omni_kv_cache
    parallel, schedule = get_parallel(), get_schedule()
    capacity = config.max_total_num_tokens
    coordinate = getattr(RequestCache, "negotiate_device_kv_capacity", None)
    bytes_per_token = configurator.external_bytes_per_token()
    if coordinate is not None and bytes_per_token is not None:
        fixed_reserve = (getattr(kvc, 'profile_fixed_reserve_bytes', 0)
                         + getattr(configurator, 'external_fixed_bytes', lambda: 0)())
        coordinated = coordinate(
            free_bytes=kvc.profile_free_bytes,
            bytes_per_token=bytes_per_token,
            mem_fraction_static=schedule.mem_fraction_static,
            reserve_bytes=kvc.profile_reserve_bytes,
            fixed_reserve_bytes=fixed_reserve,
            token_share=kvc.server_args.kv_pool_token_share,
            shared_pool=shared, rank=parallel.tp_rank,
            device_id=kvc.gpu_id, device_type=kvc.device,
        )
        if coordinated is not None:
            if isinstance(coordinated, bool) or not isinstance(coordinated, int) or coordinated <= 0:
                raise RuntimeError("device KV negotiation returned invalid token capacity")
            # Profiling already solved fixed state/window budgets. Shared
            # negotiation may reduce capacity, never increase its local bound.
            if kvc.mambaish_config is not None or fixed_reserve:
                coordinated = min(capacity, coordinated)
            capacity = kvc._apply_token_constraints(coordinated)
    elif shared and bytes_per_token is None:
        raise NotImplementedError(
            "shared KV capacity requires an explicit physical bytes/token contract; "
            "hybrid fixed-state and window budgets are not yet migrated"
        )
    if shared:
        cache = RequestCache.get_instance()
        storage_page = physical_kv_storage_page_size(cache, kvc.page_size)
        negotiate_profile = getattr(cache, "negotiate_capacity_profile", None)
        if callable(negotiate_profile):
            capacity = negotiate_profile(
                CapacityProfile(
                    device=_device(kvc),
                    page_size=logical_kv_page_size(cache, kvc.page_size),
                    tp_rank=parallel.tp_rank,
                    tp_size=parallel.tp_size,
                    pp_rank=getattr(parallel, "pp_rank", 0),
                    pp_size=getattr(parallel, "pp_size", 1),
                    attn_dp_size=kvc.attn_dp_size,
                    proposed_tokens=capacity,
                )
            )
        else:
            proposed = capacity // storage_page
            if proposed <= 0:
                raise RuntimeError("post-load memory cannot fit one shared KV page")
            participant_id = (
                f"pp{getattr(parallel, 'pp_rank', 0)}_tp{parallel.tp_rank}"
                if getattr(parallel, 'pp_size', 1) > 1
                else f"tp{parallel.tp_rank}"
            )
            pages = cache.negotiate_global_params_page_count(
                name="kv_cache", page_size=logical_kv_page_size(cache, kvc.page_size), device=_device(kvc),
                proposed_page_count=proposed, participant_id=participant_id,
            )
            if isinstance(pages, bool) or not isinstance(pages, int) or not 0 < pages <= proposed:
                raise RuntimeError("shared KV page count exceeds the locally safe proposal")
            capacity = pages * storage_page
    if capacity != config.max_total_num_tokens:
        config = configurator.calculate_pool_sizes_from_max_tokens(capacity, kvc.page_size)
        if shared and getattr(config, "full_max_total_num_tokens", None) is not None:
            # Ensure full subpool aligns to storage_page while SWA keeps compute page_size.
            aligned_full = (config.full_max_total_num_tokens // storage_page) * storage_page
            if aligned_full <= 0:
                raise RuntimeError("post-load memory cannot fit one full KV storage page")
            config.full_max_total_num_tokens = aligned_full
            config.max_total_num_tokens = aligned_full
    return config


def has_device_capacity_plan(gpu_id):
    """Only an explicit device planner can replace standalone TP balance checks."""
    from sglang.srt.mem_cache.request_cache import RequestCache

    planner = getattr(RequestCache, "has_device_capacity_plan", None)
    return callable(planner) and bool(planner(gpu_id))
