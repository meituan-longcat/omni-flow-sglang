"""External request metadata normalization, independent of engine internals.

Container copies isolate scheduler mutation across parallel samples. Opaque
leaves (including tensors and native capabilities) retain identity in-process;
IPC encoding remains the engine transport's responsibility. This module never
allocates, waits for, or releases external resources.
"""


def copy_metadata(value):
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("input_extra_infos must be a dictionary or None")
    active = set()
    memo = {}

    def clone(obj):
        if not isinstance(obj, (dict, list, tuple, set)):
            return obj
        identity = id(obj)
        if identity in active:
            raise ValueError("cyclic request metadata containers are unsupported")
        if identity in memo:
            return memo[identity]
        active.add(identity)
        try:
            if isinstance(obj, dict):
                result = {key: clone(item) for key, item in obj.items()}
            elif isinstance(obj, list):
                result = [clone(item) for item in obj]
            elif isinstance(obj, tuple):
                result = tuple(clone(item) for item in obj)
            else:
                result = {clone(item) for item in obj}
            memo[identity] = result
            return result
        finally:
            active.remove(identity)

    try:
        return clone(value)
    finally:
        # The recursive closure captures itself and memo. Without explicit
        # teardown that cycle retains discarded container copies (and their
        # borrowed native tensor leaves) until an unrelated cyclic GC pass.
        # Only the returned metadata may retain those leaves after copying.
        memo.clear()
        active.clear()
        clone = None


def expand_metadata(value, *, batch_size, parallel_samples):
    """Use the same sample-major ordering as GenerateReqInput._expand_inputs."""
    if value is None or isinstance(value, dict):
        items = [value] * batch_size
    elif isinstance(value, list) and len(value) == batch_size:
        items = value
    else:
        raise ValueError("input_extra_infos must match the unexpanded batch size")
    return [copy_metadata(item) for _ in range(parallel_samples) for item in items]


def output_metadata(requests, *, partition_native=False):
    """Freeze output containers before IPC; retain opaque leaf ownership."""
    values = []
    selected = []
    for req in requests:
        # Snapshot this property once so conversion and partitioning agree,
        # including adapters exposing a computed/native binding property.
        is_native = partition_native and bool(getattr(req, "native_output_metadata", False))
        if is_native:
            value = req.output_extra_info
            if value is not None and not isinstance(value, dict):
                raise ValueError("input_extra_infos must be a dictionary or None")
            # Portable conversion freezes every container and validates leaves.
            # Legacy copying keeps its original implementation unchanged.
            selected.append((len(values), _native_metadata(value, _snapshot=True)))
            values.append(None)
        else:
            values.append(copy_metadata(req.output_extra_info))
    native = [None] * len(values)
    for index, value in selected:
        native[index] = value
    legacy = values if any(value is not None for value in values) else None
    if partition_native:
        return legacy, native if any(value is not None for value in native) else None
    return legacy


def _native_metadata(value, *, _snapshot=False, _active=None):
    """Validate/copy the portable wire subset without tensor/object conversion.

    This is scheduler-side serialization, not a resource ownership transfer.
    Reject opaque objects before consuming pending publication descriptors.
    """
    import math

    if value is None or type(value) in (bool, str):
        return value
    if type(value) is int and -(1 << 63) <= value < (1 << 64):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    sequence = type(value) in (list, tuple) or _snapshot and isinstance(value, (list, tuple))
    mapping = (type(value) is dict or _snapshot and isinstance(value, dict)) and all(
        type(key) is str for key in value)
    if _snapshot and (sequence or mapping):
        # Output snapshots formerly passed through copy_metadata first. Match
        # its container-subclass normalization and cycle rejection here, while
        # retaining strict native validation for all other callers by default.
        active = set() if _active is None else _active
        identity = id(value)
        if identity in active:
            raise ValueError("cyclic request metadata containers are unsupported")
        active.add(identity)
        try:
            if sequence:
                return [_native_metadata(item, _snapshot=True, _active=active) for item in value]
            return {key: _native_metadata(item, _snapshot=True, _active=active)
                    for key, item in value.items()}
        finally:
            active.remove(identity)
    if sequence:
        return [_native_metadata(item) for item in value]
    if mapping:
        return {key: _native_metadata(item) for key, item in value.items()}
    raise ValueError("native output metadata requires finite scalars, string-key maps and arrays")


def merge_external_outputs(callbacks, output):
    """Let the configured adapter preserve its opaque callback notifications.

    The frontend coalesces token snapshots independently. It cannot infer which
    external metadata are cumulative snapshots and which describe distinct IO.
    This hook merges descriptors only; it never performs resource IO.
    """
    if not any(item.get("output_extra_info") for item in callbacks):
        return output
    from sglang.srt.mem_cache.request_cache import RequestCache

    merge = getattr(RequestCache, "merge_callback_outputs", None)
    return merge(callbacks, output) if merge is not None else output


def retain_external_output(state, output, extra=None):
    """Retain descriptors when a nonstream frontend suppresses intermediate IO."""
    current = output
    if extra is not None:
        current = dict(output or {})
        current["output_extra_info"] = extra
    previous = state.pending_external_output
    if current is not None and previous is not None:
        current = merge_external_outputs([previous, current], current)
    if output is None:
        if current is not None:
            state.pending_external_output = current
        return None
    state.pending_external_output = None
    return current


def partition_customized_info(requests, values):
    """Freeze token deltas and request snapshots without confusing their scope.

    Only native-bound token columns move off the legacy transport. Request
    metadata is always portable and cumulative: it is never token-sliced.
    """
    values = values or {}
    count = len(requests)
    if any(type(key) is not str or len(rows) != count for key, rows in values.items()):
        raise ValueError("customized output columns must align with requests")
    native_rows = [None] * count
    legacy = {key: list(rows) for key, rows in values.items()}
    has_legacy = False
    for index, req in enumerate(requests):
        snapshot = getattr(req, "request_customized_info", None) or {}
        if type(snapshot) is not dict or set(snapshot).intersection(values):
            raise ValueError("request metadata must be a map with distinct token keys")
        tokens = {}
        if getattr(req, "native_output_metadata", False):
            tokens = {key: rows[index] for key, rows in values.items()}
            for rows in legacy.values():
                rows[index] = None
        else:
            has_legacy = True
        if tokens or snapshot:
            native_rows[index] = _native_metadata({"tokens": tokens, "request": snapshot})
    return (legacy if has_legacy and legacy else None,
            native_rows if any(row is not None for row in native_rows) else None)


def _customized_scopes(row):
    if type(row) is not dict or set(row) != {"tokens", "request"}:
        raise ValueError("native customized output requires explicit scopes")
    tokens, snapshot = row["tokens"], row["request"]
    if type(tokens) is not dict or type(snapshot) is not dict or set(tokens).intersection(snapshot):
        raise ValueError("customized output scopes must have distinct keys")
    return tokens, snapshot


def merge_customized_info(legacy, native, count):
    """Restore token-column semantics for the ordinary SGLang frontend."""
    result = {key: list(rows) for key, rows in (legacy or {}).items()}
    if any(len(rows) != count for rows in result.values()):
        raise ValueError("customized output columns must align with requests")
    if native is not None:
        if len(native) != count:
            raise ValueError("native customized output must align with requests")
        for index, row in enumerate(native):
            if row is None:
                continue
            tokens, snapshot = _customized_scopes(row)
            if set(snapshot).intersection(result):
                raise ValueError("request metadata collides with a token column")
            for key, value in tokens.items():
                column = result.setdefault(key, [None] * count)
                if column[index] is not None:
                    raise ValueError("duplicate customized output across wire protocols")
                column[index] = value
    return result or None


def request_output_metadata(native, index):
    """A request snapshot replaces its prior value, never appends token rows."""
    if native is None or native[index] is None:
        return {}
    return _customized_scopes(native[index])[1]


def merge_output_extra_infos(legacy, native, count):
    """Merge legacy pickled and native portable output_extra_infos without dropping rows."""
    if legacy is not None and len(legacy) != count:
        raise ValueError("external output metadata must align with response requests")
    if native is not None and len(native) != count:
        raise ValueError("native external output metadata must align with response requests")
    if legacy is None and native is None:
        return None
    merged = [None] * count
    for index in range(count):
        legacy_row = legacy[index] if legacy is not None else None
        native_row = native[index] if native is not None else None
        if legacy_row is not None and native_row is not None:
            raise ValueError("duplicate output_extra_info across wire protocols")
        merged[index] = native_row if native_row is not None else legacy_row
    return merged if any(row is not None for row in merged) else None
