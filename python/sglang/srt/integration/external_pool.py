"""Startup-only physical pool mapping through the selected resource adapter."""
from contextvars import ContextVar
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Optional, Tuple


_active_pool_cache = ContextVar("external_pool_cache", default=None)


_subpool_layout = ContextVar("external_kv_subpool_layout", default=None)


@dataclass(frozen=True)
class TokenPoolGeometry:
    """Readonly KV subpool geometry passed to external adapters implementing ``bind_token_pool``."""

    fields: Tuple[Tuple[str, int], ...]
    layers: Tuple[int, ...]
    heads: Tuple[int, ...]
    total_kv_heads: int
    size: int
    page_size: int
    dtype: Any
    device: Any
    sliding_window: Optional[int]
    dcp_replicated: bool
    has_explicit_subpool: bool


def construct_subpool(pool_class, *, layer_ids, sliding_window_size=None, **kwargs):
    """Carry actual layer identities through unmodified engine constructors.

    Only construction metadata is scoped here. Ownership and allocation stay
    with the registered global_param components, including independent pools.
    """
    layers = tuple(layer_ids)
    if len(set(layers)) != len(layers) or any(type(layer) is not int or layer < 0 for layer in layers):
        raise ValueError("external subpool layer identities must be unique nonnegative integers")
    if sliding_window_size is not None and (
        type(sliding_window_size) is not int or sliding_window_size <= 0
    ):
        raise ValueError("external sliding window must be a positive integer")
    token = _subpool_layout.set((layers, sliding_window_size))
    try:
        return pool_class(**kwargs)
    finally:
        _subpool_layout.reset(token)


def initialized_external_cache():
    from sglang.srt.mem_cache.request_cache import RequestCache

    has_instance = getattr(RequestCache, "has_instance", None)
    if not callable(has_instance) or not has_instance():
        return None
    cache = _active_pool_cache.get() or RequestCache.get_instance()
    if not getattr(cache, "enable_omni_kv_cache", False):
        return None
    # Concrete pool binders validate their actual layout and auxiliary planes.
    # Hybrid state/window resources share the same native registration path.
    return cache


def logical_kv_page_size(cache, physical_page_size):
    """Resolve the Data Flow KV storage page size (pure L1Block(P) per-page ownership)."""
    del cache
    return int(physical_page_size)


def physical_kv_storage_page_size(cache, physical_page_size):
    """Per-rank physical rows per Data Flow storage page."""
    del cache
    return int(physical_page_size)


def _dcp_width(cache):
    stripe = getattr(cache, 'kv_page_stripe', None)
    if stripe is not None:
        return int(stripe['stride'])
    return 1


def _page_stripe(cache, pool):
    # Standalone model runners declare dense storage by leaving this optional
    # capability unset. Serving RequestCache binds it from its resolved engine
    # context before any pool registration; pool mapping never guesses ranks.
    if getattr(pool, 'dcp_replicated', False):
        return None
    return getattr(cache, 'kv_page_stripe', None)


def _total_kv_heads(cache, *, mla, is_window):
    if mla:
        return 1
    model_config = getattr(cache, "model_config", None)
    if model_config is None:
        model_config = cache.model_runner.model_config
    if is_window:
        swa_heads = getattr(model_config, "get_swa_num_kv_heads", None)
        if swa_heads is not None:
            return int(swa_heads(1))
    return int(model_config.get_total_num_kv_heads())


def _heads(cache, count, *, mla):
    if mla:
        return [0]
    group = cache.attn_tp_group
    width = _dcp_width(cache)
    if group.world_size % width:
        raise ValueError("external KV attention group does not contain complete decode context groups")
    rank, world_size = group.rank_in_group // width, group.world_size // width
    construction = _subpool_layout.get()
    total = _total_kv_heads(cache, mla=False, is_window=(construction is not None and construction[1] is not None))
    if total >= world_size:
        if total % world_size or count != total // world_size:
            raise ValueError("external KV head geometry differs from attention TP partition")
        start = rank * count
    else:
        if world_size % total or count != 1:
            raise ValueError("external replicated KV head geometry is unsupported")
        start = rank // (world_size // total)
    return list(range(start, start + count))


def _map_fields(cache, pool, fields, *, heads, dtype=None, total_heads=None):
    if pool.size % pool.page_size:
        raise ValueError("external KV capacity must contain whole pages")
    runner = cache.model_runner
    # Subpools with remapped/noncontiguous layers must supply their actual
    # identities rather than silently using their compact local index.
    layers = getattr(pool, 'external_layer_ids', None)
    construction = _subpool_layout.get()
    if layers is None and construction is not None:
        layers, window = construction
        pool.external_layer_ids = layers
        pool.external_sliding_window = window
    if layers is None:
        if runner.model_config.is_hybrid_swa or getattr(
                runner.model_config, "linear_attn_registry_result", None) is not None:
            raise ValueError("external hybrid subpool requires explicit layer identities")
        layers = list(range(pool.start_layer, pool.start_layer + pool.layer_num))
    if len(layers) != pool.layer_num:
        raise ValueError("external layer identity count differs from pool geometry")
    is_window = getattr(pool, 'external_sliding_window', None) is not None
    resolved_dtype = pool.store_dtype if dtype is None else dtype
    binder = getattr(cache, "bind_token_pool", None)
    if callable(binder):
        resolved_total_heads = (
            int(total_heads)
            if total_heads is not None
            else _total_kv_heads(
                cache,
                mla=(len(heads) == 1 and list(heads) == [0] and any(w == getattr(pool, 'kv_cache_dim', None) for _, w in fields)),
                is_window=is_window,
            )
        )
        geometry = TokenPoolGeometry(
            fields=tuple((str(name), int(width)) for name, width in fields),
            layers=tuple(int(layer) for layer in layers),
            heads=tuple(int(head) for head in heads),
            total_kv_heads=resolved_total_heads,
            size=int(pool.size),
            page_size=int(pool.page_size),
            dtype=resolved_dtype,
            device=pool.device,
            sliding_window=getattr(pool, "external_sliding_window", None),
            dcp_replicated=bool(getattr(pool, "dcp_replicated", False)),
            has_explicit_subpool=construction is not None,
        )
        return binder(pool, geometry)
    buffers = {}
    page_stripe = _page_stripe(cache, pool)
    dcp_width = 1 if (page_stripe is None) else int(page_stripe['stride'])
    logical_page = logical_kv_page_size(cache, pool.page_size)
    physical_storage_page = physical_kv_storage_page_size(cache, pool.page_size)
    if pool.size % physical_storage_page:
        raise ValueError(
            f"external KV capacity ({pool.size}) must contain whole storage pages ({physical_storage_page})"
        )
    pages = pool.size // physical_storage_page
    physical_rows = pool.size + physical_storage_page
    for name, width in fields:
        values = []
        for layer in layers:
            tensor, actual_pages = cache.alloc_global_params(
                'kv_cache', [name], [layer], pages, logical_page, heads,
                (width,), pool.store_dtype if dtype is None else dtype, pool.device,
                first_n_token_for_dummy_output=logical_page,
                sliding_window_size=getattr(pool, 'external_sliding_window', None),
                reuse=True,
                resource_group=dict(
                    same_slots=True,
                    group_id=("full" if getattr(pool, "external_sliding_window", None) is None
                              else f"window:{pool.external_sliding_window}"),
                    kind=("token_pages" if getattr(pool, "external_sliding_window", None) is None else "window_pages")),
                slot_group=(None if construction is None else
                            ("full" if pool.external_sliding_window is None
                             else f"window:{pool.external_sliding_window}")),
                **({} if page_stripe is None else {"page_stripe": page_stripe}),
            )
            if actual_pages != pages:
                raise RuntimeError("external KV capacity differs from startup negotiation")
            tensor = tensor.view(physical_rows, len(heads), width)
            group_id = ("full" if getattr(pool, "external_sliding_window", None) is None
                        else f"window:{pool.external_sliding_window}")
            project_group = getattr(cache, 'resource_group_id', None)
            if project_group is not None:
                group_id = project_group(group_id,
                    'window_pages' if getattr(pool, 'external_sliding_window', None) is not None else 'token_pages')
            pool.external_resource_group = group_id
            _remember_padding_view(cache, group_id, tensor)
            if getattr(pool, 'external_sliding_window', None) is not None:
                if page_stripe is not None:
                    raise ValueError('window checkpoint requires an explicit unsharded token plane')
                if not hasattr(cache, '_native_window_checkpoint_views'):
                    cache._native_window_checkpoint_views = {}
                key = f'window.{pool.external_sliding_window}.layer.{layer}.{name}'
                if key in cache._native_window_checkpoint_views:
                    raise ValueError('duplicate window checkpoint plane')
                total_heads = _total_kv_heads(
                    cache,
                    mla=(len(heads) == 1 and heads == [0] and width == getattr(pool, 'kv_cache_dim', None)),
                    is_window=True,
                )
                window_group = getattr(cache, 'attn_tp_group', None)
                window_dcp_width = _dcp_width(cache)
                effective_head_world = (
                    1 if window_group is None else max(1, window_group.world_size // window_dcp_width)
                )
                replicated = (window_dcp_width > 1) or (effective_head_world > total_heads)
                cache._native_window_checkpoint_views[key] = dict(tensor=tensor,
                    window=pool.external_sliding_window, page_size=logical_page, group=group_id,
                    heads=list(heads), total_heads=total_heads, replicated=replicated)
            values.append(tensor)
        buffers[name] = values
    pool.external_physical_token_capacity = physical_rows
    pool.external_physical_page_size = physical_storage_page
    pool.external_reserved_tokens = physical_storage_page
    pool.external_logical_page_size = logical_page
    pool.external_index_token_capacity = (pages + 1) * logical_page * dcp_width
    pool.external_reserved_index_tokens = logical_page * dcp_width
    _remember_pool_fields(cache, pool, [name for name, _ in fields])
    return buffers


def _is_mapped_fp4_recipe(pool):
    from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import FP4MXBlock16KVCacheMethod
    return isinstance(getattr(pool, "quant_method", None), FP4MXBlock16KVCacheMethod)


def bind_quantized_mha_pool(pool):
    """Use native KV planes and separately account for ordinary compute scratch."""
    if initialized_external_cache() is None:
        return False
    if not _is_mapped_fp4_recipe(pool):
        raise ValueError("external quantized KV recipe mapping is not installed")
    import torch
    from contextlib import nullcontext
    from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
    bind_fp4_pool(pool)
    pool.native_k_scale_buffer = pool.native_v_scale_buffer = None
    dtype = pool.quant_method.dequant_workspace_dtype()
    # Dequant scratch is reused by successive layer kernels; it is not KV
    # history, receives no slots and is never published as a cache component.
    device_module = (
        torch.get_device_module(pool.device)
        if torch.device(pool.device).type != "cpu"
        else None
    )
    use_mem_pool = getattr(device_module, "use_mem_pool", None)
    with pool.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
        with (
            use_mem_pool(pool.custom_mem_pool)
            if pool.enable_custom_mem_pool and callable(use_mem_pool)
            else nullcontext()
        ):
            shape = (pool.size + pool.page_size, pool.head_num, pool.head_dim)
            pool.dq_k_buffer = torch.zeros(shape, dtype=dtype, device=pool.device) if dtype is not None else None
            pool.dq_v_buffer = torch.zeros(shape, dtype=dtype, device=pool.device) if dtype is not None else None
    pool._check_quantized_buffer_access_requirements()
    return True


def validate_mha_pool_mapping(pool):
    """Reject unmapped storage recipes before any local allocation branch."""
    if initialized_external_cache() is not None and (
        pool.kv_cache_layout != "nhd"
        or pool.post_capture_active
        or (pool.is_quantized_kv_cache and not _is_mapped_fp4_recipe(pool))
    ):
        raise ValueError("external MHA packed/layout/post-capture pool mapping is not installed")


def bind_mha_pool(pool):
    cache = initialized_external_cache()
    if cache is None:
        return False
    if pool.kv_cache_layout != 'nhd' or pool.post_capture_active or pool.is_quantized_kv_cache:
        raise ValueError("external MHA packed/layout/post-capture pool mapping is not installed")
    buffers = _map_fields(cache, pool,
        [('k_buffer', pool.head_dim), ('v_buffer', pool.v_head_dim)],
        heads=_heads(cache, pool.head_num, mla=False))
    pool.k_buffer, pool.v_buffer = buffers['k_buffer'], buffers['v_buffer']
    return True


def bind_mla_pool(pool):
    cache = initialized_external_cache()
    if cache is None:
        return False
    buffers = _map_fields(cache, pool, [('kv_buffer', pool.kv_cache_dim)],
                          heads=_heads(cache, 1, mla=True))
    pool.kv_buffer = buffers['kv_buffer']
    return True



def bind_fp4_pool(pool, *, mla=False):
    """Map the legacy block-16 packed data and scale planes independently."""
    cache = initialized_external_cache()
    if cache is None:
        return False
    import torch
    width = pool.kv_cache_dim if mla else pool.head_dim
    if width % 16:
        raise ValueError("external FP4 head width must contain complete scale blocks")
    if not mla and (pool.kv_cache_layout != "nhd" or pool.post_capture_active
                    or pool.v_head_dim != width):
        raise ValueError("external FP4 mapping requires equal NHD K/V geometry")
    pool.store_dtype = torch.uint8
    fields = ([('kv_buffer', width // 2), ('kv_scale_buffer', width // 16)] if mla
              else [('k_buffer', width // 2), ('v_buffer', width // 2),
                    ('k_scale_buffer', width // 16), ('v_scale_buffer', width // 16)])
    buffers = _map_fields(cache, pool, fields,
                          heads=_heads(cache, 1 if mla else pool.head_num, mla=mla))
    for name, values in buffers.items():
        if 'scale' in name:
            values = [value.view(pool.external_physical_token_capacity, -1) for value in values]
        setattr(pool, name, values)
    return True


def bind_index_key_cache(pool, index_buf_size):
    """Map the original page-packed index-K+scale plane under full KV grants."""
    cache = initialized_external_cache()
    if cache is None:
        return None
    if index_buf_size != pool.size or any(pool.skip_topk_layers):
        raise ValueError("external index-K mapping requires matching capacity and all layers")
    width = pool.index_head_dim + pool.index_head_dim // pool.quant_block_size * 4
    buffers = _map_fields(cache, pool, [('index_k_with_scale_buffer', width)],
                          heads=[0], dtype=pool.index_k_with_scale_buffer_dtype,
                          total_heads=1)
    return [value.view(pool.size // pool.page_size + 1, pool.page_size * width)
            for value in buffers['index_k_with_scale_buffer']]


def bind_compressed_index_key_cache(pool, full_attention_layer_ids):
    """Map a compressed per-page index-K plane aligned to the full KV slot group.

    Uses exact per-token bytes in ``uint8`` so ``tensor.page_size == pool.page_size``
    holds within the ``full`` ``same_slots`` token-page group while keeping
    ``[pages + 1, compressed_page_size, kv_heads, head_dim]`` contiguous per page.
    Both target and auxiliary (draft) views are supported through the cache's
    token-plane registration hook.
    """
    cache = initialized_external_cache()
    if cache is None:
        return None
    import torch

    full_pool = pool.full_kv_pool
    if getattr(full_pool, "external_physical_token_capacity", None) is None:
        raise ValueError("compressed index-K cache requires a mapped full KV pool")
    ratio = int(pool.qsa_compress_ratio)
    elem_bytes = torch.empty((), dtype=pool.qsa_compressed_dtype).element_size()
    block_bytes = int(pool.qsa_index_kv_heads) * int(pool.qsa_index_head_dim) * elem_bytes
    if block_bytes % ratio != 0:
        raise ValueError(
            f"compressed index-K block bytes ({block_bytes}) must be divisible by ratio ({ratio})"
        )
    bytes_per_token = block_bytes // ratio
    logical_page = logical_kv_page_size(cache, full_pool.page_size)
    physical_storage_page = physical_kv_storage_page_size(cache, full_pool.page_size)
    if logical_page % ratio != 0 or physical_storage_page % ratio != 0:
        raise ValueError(
            f"compressed index-K page size ({logical_page}/{physical_storage_page}) "
            f"must be divisible by ratio ({ratio})"
        )
    if full_pool.size % physical_storage_page:
        raise ValueError("compressed index-K capacity must contain whole storage pages")
    pages = full_pool.size // physical_storage_page
    expected_capacity = ((pages + 1) * physical_storage_page) // ratio
    if int(pool.qsa_compressed_capacity) != expected_capacity:
        raise ValueError(
            f"compressed index-K capacity ({pool.qsa_compressed_capacity}) differs from "
            f"mapped full KV pool capacity ({expected_capacity}); KV-sharded widened "
            "PageInterleave pools are not supported by single-plane external binding"
        )
    page_stripe = _page_stripe(cache, full_pool)
    # Pass unprojected base group id ("full") to register() so auxiliary/draft
    # views apply namespace projection exactly once, and use the projected
    # group_id for local padding-view bookkeeping (matching bind_linear_states).
    projected_group_id = getattr(full_pool, "external_resource_group", "full")
    slot_group = "full"
    register = getattr(cache, "register_token_plane_params", None)
    if register is None:
        register = cache.params_manager.alloc_global_params
    views = []
    for layer in full_attention_layer_ids:
        tensor, actual_pages = register(
            "kv_cache",
            sub_names_list=[["qsa_compressed_k_buffer"], [str(layer)]],
            page_count=pages,
            page_size=logical_page,
            mid_shape=(1,),
            slice_names_list=[["0"]],
            canonical_slice_names_list=[["0"]],
            post_shape=(bytes_per_token,),
            dtype=torch.uint8,
            device=pool.device,
            first_n_token_for_dummy_output=logical_page,
            sliding_window_size=None,
            reuse=True,
            slot_group=slot_group,
            resource_group=dict(same_slots=True, group_id="full", kind="token_pages"),
            **({} if page_stripe is None else {"page_stripe": page_stripe}),
        )
        if actual_pages != pages:
            raise RuntimeError("compressed index-K capacity differs from startup negotiation")
        raw_rows = tensor.view((pages + 1) * physical_storage_page, bytes_per_token)
        _remember_padding_view(cache, projected_group_id, raw_rows)
        typed = tensor.view(pool.qsa_compressed_dtype).view(
            pool.qsa_compressed_capacity,
            pool.qsa_index_kv_heads,
            pool.qsa_index_head_dim,
        )
        views.append(typed)
    _remember_pool_fields(cache, pool, ["qsa_compressed_k_buffer_pool"])
    return views


def bind_replicated_slot_state(
    pool,
    *,
    name,
    layer_ids,
    shape,
    dtype,
    fill_value=0,
    owner=None,
    fields=(),
    per_layer=False,
):
    """Map a replicated per-state-slot side state into the ``linear_state`` group."""
    cache = initialized_external_cache()
    if cache is None:
        return None
    import json

    register = getattr(cache, "register_linear_state_params", None)
    if register is None:
        register = cache.params_manager.alloc_global_params
    project_group = getattr(cache, "resource_group_id", lambda group, kind: group)
    group_id = project_group("linear_state", "state_slots")
    if shape:
        partition = {
            "axis": 0,
            "full_size": int(shape[0]),
            "ranges": [{"start": 0, "length": int(shape[0])}],
            "replicated": True,
        }
        field_name = name[len("linear_") :] if name.startswith("linear_") else name
        partitions = getattr(pool, "external_checkpoint_partitions", None)
        if isinstance(partitions, dict):
            partitions[(field_name, 0)] = partition
        else:
            pool.external_checkpoint_partitions = {(field_name, 0): partition}
    if per_layer:
        if not layer_ids:
            raise ValueError(f"per_layer replicated slot state {name!r} requires layer_ids")
        views = []
        for layer_id in layer_ids:
            tensor, count = register(
                "kv_cache",
                sub_names_list=[[name], [str(int(layer_id))]],
                page_count=pool.size,
                page_size=1,
                mid_shape=(),
                slice_names_list=[["0"]],
                canonical_slice_names_list=[["0"]],
                post_shape=tuple(shape),
                dtype=dtype,
                device=pool.device,
                first_n_token_for_dummy_output=1,
                slot_group="linear_state",
                reuse=True,
                resource_group=dict(
                    group_id="linear_state", kind="state_slots", same_slots=True
                ),
            )
            if count != pool.size:
                raise RuntimeError(
                    f"external replicated slot state {name!r} capacity differs from pool"
                )
            view = tensor.view(pool.size + 1, *shape)
            if fill_value != 0:
                view.fill_(fill_value)
            _remember_padding_view(cache, group_id, view)
            views.append(view)
        if fields:
            _remember_pool_fields(cache, pool if owner is None else owner, fields)
        return views
    has_layers = layer_ids is not None
    layers = tuple(layer_ids) if has_layers else (0,)
    mid = (len(layers),) if has_layers else ()
    tensor, count = register(
        "kv_cache",
        sub_names_list=[[name], [json.dumps(layers, separators=(",", ":"))]],
        page_count=pool.size,
        page_size=1,
        mid_shape=mid,
        slice_names_list=[["0"]],
        canonical_slice_names_list=[["0"]],
        post_shape=tuple(shape),
        dtype=dtype,
        device=pool.device,
        first_n_token_for_dummy_output=1,
        slot_group="linear_state",
        reuse=True,
        resource_group=dict(group_id="linear_state", kind="state_slots", same_slots=True),
    )
    if count != pool.size:
        raise RuntimeError(f"external replicated slot state {name!r} capacity differs from pool")
    if has_layers:
        view = tensor.view(pool.size + 1, len(layers), *shape)
        if fill_value != 0:
            view.fill_(fill_value)
        _remember_padding_view(cache, group_id, view)
        if fields:
            _remember_pool_fields(cache, pool if owner is None else owner, fields)
        return view.transpose(0, 1)
    view = tensor.view(pool.size + 1, *shape)
    if fill_value != 0:
        view.fill_(fill_value)
    _remember_padding_view(cache, group_id, view)
    if fields:
        _remember_pool_fields(cache, pool if owner is None else owner, fields)
    return view


def bind_linear_states(pool, cache_params, *, speculative_num_draft_tokens=None):
    """Map fixed state slots, with independent component dtype and shape.

    The native page unit is one state snapshot, not one token/page of history.
    Page-major views preserve all layers without a stack/copy allocation.
    Request working-slot and committed-session policies are separate from
    this startup mapping.
    """
    cache = initialized_external_cache()
    if cache is None:
        return None
    import json
    from sglang.srt.utils.device import is_npu
    from sglang.srt.runtime_context import linear_attn_parallel_group
    try:
        use_tp = linear_attn_parallel_group() == 'tp'
    except ValueError:
        use_tp = False
    group = (
        getattr(cache, 'tp_group', cache.attn_tp_group)
        if use_tp
        else cache.attn_tp_group
    )
    # Linear attention (e.g. Qwen3.5 GDN / Mamba) shards heads across the
    # entire `linear_attn_parallel_group()` (`attn_tp` under DCP/TP, or `tp`
    # under CP-TP group sharing), never replicating states across DCP ranks
    # unless the local shape itself matches a smaller group.
    state_rank = group.rank_in_group
    state_size = group.world_size
    layers = tuple(pool.mamba_layer_ids)
    if not layers or len(set(layers)) != len(layers):
        raise ValueError("external linear states require distinct actual layer identities")
    npu_layout = is_npu() and str(getattr(pool, "device", "npu")).startswith("npu")
    is_kda = bool(getattr(cache_params, "is_kda", False))
    extra_conv_len = (
        (speculative_num_draft_tokens - 1)
        if (npu_layout and speculative_num_draft_tokens is not None)
        else 0
    )
    fields = [(f"linear_conv_{index}", shape, cache_params.dtype.conv)
              for index, shape in enumerate(cache_params.shape.conv)]
    fields.append(("linear_temporal", cache_params.shape.temporal, cache_params.dtype.temporal))
    mapped = []
    register = getattr(cache, 'register_linear_state_params', None)
    if register is None:
        register = cache.params_manager.alloc_global_params
    project_group = getattr(cache, 'resource_group_id', lambda group, kind: group)
    group_id = project_group('linear_state', 'state_slots')
    pool.external_checkpoint_partitions = {}
    for name, shape, dtype in fields:
        # Some recurrent layouts have only convolution state. Preserve the
        # backend's empty view without registering a nonexistent MM payload.
        from math import prod
        kind = 'temporal' if name == 'linear_temporal' else 'conv'
        transposed_conv = bool(npu_layout and kind == 'conv' and len(shape) == 2 and not is_kda)
        if npu_layout and kind == 'conv' and len(shape) == 2:
            target_shape = (
                (shape[0] if is_kda else shape[1]) + extra_conv_len,
                shape[1] if is_kda else shape[0],
            )
        else:
            target_shape = shape
        if prod(target_shape) == 0:
            import torch
            mapped.append(torch.empty((len(layers), pool.size + 1, *target_shape), dtype=dtype, device=pool.device))
            continue
        partition_fn = getattr(cache, 'state_partition', None)
        if not callable(partition_fn):
            from .state_layout import state_partition as partition_fn
        partition = partition_fn(cache_params.shape, shape, field=kind,
                                    rank=state_rank, size=state_size)
        if partition is not None and transposed_conv:
            partition = dict(partition, axis=1 - partition['axis'])
        if partition is None:
            mid, local, canonical, post = (len(layers),), [state_rank], list(range(state_size)), target_shape
        else:
            axis = partition['axis']
            mid, post = (len(layers), *target_shape[:axis]), target_shape[axis + 1:]
            local = [i for part in partition['ranges']
                     for i in range(part['start'], part['start'] + part['length'])]
            canonical = list(range(partition['full_size']))
            ordinal = 0 if kind == 'temporal' else int(name.rsplit('_', 1)[1])
            pool.external_checkpoint_partitions[(kind, ordinal)] = partition
        tensor, count = register(
            'kv_cache', sub_names_list=[[name], [json.dumps(layers, separators=(',', ':'))]],
            page_count=pool.size, page_size=1, mid_shape=mid,
            slice_names_list=[local], canonical_slice_names_list=[canonical],
            post_shape=post, dtype=dtype, device=pool.device,
            first_n_token_for_dummy_output=1, slot_group='linear_state', reuse=True,
            resource_group=dict(group_id='linear_state', kind='state_slots', same_slots=True))
        if count != pool.size:
            raise RuntimeError("external linear state capacity differs from registered pool")
        view = tensor.view(pool.size + 1, len(layers), *target_shape)
        _remember_padding_view(cache, group_id, view)
        mapped.append(view.transpose(0, 1))
    pool.external_state_resource_group = group_id
    pool.external_state_slot_capacity = pool.size + 1
    _remember_pool_fields(cache, pool, ['mamba_cache', '_slot_siblings'])
    return mapped[:-1], mapped[-1]



def _remember_pool_fields(cache, pool, fields):
    # This records Python tensor-view holders, not allocation ownership.
    # The original ModelPools grants remain authoritative until native close.
    if not hasattr(cache, '_native_pool_fields'):
        cache._native_pool_fields = []
    cache._native_pool_fields.append((pool, tuple(fields)))


def release_external_pool_views(cache):
    """Drop declared compute views only after the worker's physical fence."""
    views = [cache, *getattr(cache, '_native_draft_views', ())]
    for view in views:
        for pool, fields in getattr(view, '_native_pool_fields', ()):
            for field in fields:
                setattr(pool, field, None)
            if hasattr(pool, '__dict__'):
                pool.__dict__.pop('layer_router', None)
        for name in ('_native_pool_fields', '_native_padding_views', '_native_window_checkpoint_views'):
            values = getattr(view, name, None)
            if values is not None:
                values.clear()


def _remember_padding_view(cache, group_id, tensor):
    # Views only: ownership remains the sealed native ModelPools request.
    if not hasattr(cache, "_native_padding_views"):
        cache._native_padding_views = []
    cache._native_padding_views.append((group_id, tensor))


def external_pool_context(function):
    from functools import wraps
    @wraps(function)
    def wrapped(runner, *args, **kwargs):
        token = _active_pool_cache.set(getattr(runner, 'request_cache', None))
        try:
            return function(runner, *args, **kwargs)
        finally:
            _active_pool_cache.reset(token)
    return wrapped


def finalize_external_bundle(target_runner):
    """Let the selected adapter seal its pools before graph construction."""
    cache = target_runner.request_cache
    if cache is None or not cache.enable_omni_kv_cache:
        return
    finalize = getattr(cache, "finalize_model_pools", None)
    if not callable(finalize):
        raise TypeError("external KV adapter must implement finalize_model_pools(runner)")
    finalize(target_runner)


def create_external_kv_allocator(token_to_kv_pool):
    """Delegate KV slot allocator construction to the active external adapter."""
    cache = initialized_external_cache()
    if cache is None:
        raise RuntimeError("external KV allocator requires an initialized RequestCache")
    factory = getattr(cache, "create_external_allocator", None)
    if not callable(factory):
        raise TypeError("external KV adapter must implement create_external_allocator(pool)")
    return factory(token_to_kv_pool)


def create_external_state_allocator(*, size, device, group_id):
    """Delegate linear-state slot allocator construction to the active external adapter."""
    cache = initialized_external_cache()
    if cache is None:
        raise RuntimeError("external state allocator requires an initialized RequestCache")
    factory = getattr(cache, "create_external_state_allocator", None)
    if not callable(factory):
        raise TypeError("external KV adapter must implement create_external_state_allocator")
    return factory(size=size, device=device, group_id=group_id)
