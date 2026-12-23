"""Explicit semantic coordinates for recurrent state; no allocation or IO."""


def state_partition(state_shape, shape, *, field, rank, size):
    if not 0 <= rank < size:
        raise ValueError('invalid state partition rank')
    if field == 'temporal':
        axis = 0
        groups = [getattr(state_shape, 'num_heads', 0)]
    else:
        axis = getattr(state_shape, 'conv_slice_axis', 0)
        groups = getattr(state_shape, 'conv_shard_groups', None)
        if groups is None:
            # An opaque local shape cannot prove how packed channels are sharded.
            return None
    if not groups or any(type(n) is not int or n <= 0 for n in groups):
        return None
    if not 0 <= axis < len(shape):
        return None
    total = sum(groups)
    if all(n % size == 0 for n in groups) and total // size == shape[axis]:
        ranges, offset = [], 0
        for width in groups:
            local = width // size
            ranges.append(dict(start=offset + rank * local, length=local))
            offset += width
        return dict(axis=axis, full_size=offset, ranges=ranges)
    # Full replication across ranks (e.g. DCP-replicated or TP=1-equivalent local view).
    if total == shape[axis]:
        result = dict(axis=axis, full_size=total, ranges=[dict(start=0, length=total)])
        if size > 1:
            result['replicated'] = True
        return result
    # Block-replicated heads when parallel world exceeds group width (size % width == 0).
    if all(size % n == 0 for n in groups) and shape[axis] == len(groups):
        ranges, offset = [], 0
        for width in groups:
            replica_group = size // width
            head_idx = rank // replica_group
            ranges.append(dict(start=offset + head_idx, length=1))
            offset += width
        return dict(axis=axis, full_size=offset, ranges=ranges, replicated=True)
    return None
