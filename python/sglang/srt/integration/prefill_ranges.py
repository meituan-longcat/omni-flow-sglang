"""Logical prefill boundaries shared by scheduler admission and chunking.

No storage owner or external runtime dependency belongs in these rules.
"""

class InvalidPrefillRange(ValueError):
    """A request cannot satisfy its declared indivisible attention boundaries."""


def parse_atomic_ranges(extra):
    if extra is None:
        return ()
    if not isinstance(extra, dict):
        raise ValueError("input_extra_infos must be a dictionary")
    raw = extra.get("prefill_atomic_ranges", ())
    if not isinstance(raw, (list, tuple)):
        raise ValueError("prefill_atomic_ranges must be a sequence")
    ranges, previous = [], 0
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("prefill atomic ranges must contain [start, end] pairs")
        start, end = item
        if any(isinstance(n, bool) or not isinstance(n, int) for n in item):
            raise ValueError("prefill atomic range boundaries must be integers")
        if not previous <= start < end:
            raise ValueError("prefill atomic ranges must be nonnegative, sorted and disjoint")
        ranges.append((start, end))
        previous = end
    return tuple(ranges)


def align_chunk(req, prefix_len, proposed, available, *, alignment=None, is_truncated=True):
    """Return a safe chunk length without exceeding the admitted token budget."""
    length = max(0, min(int(proposed), int(available)))
    stride = getattr(req, "prefill_checkpoint_stride", 0)
    if type(stride) is not int or stride < 0:
        raise InvalidPrefillRange("checkpoint stride must be a non-negative integer")
    boundary = (prefix_len // stride + 1) * stride if stride else None
    if boundary is not None:
        length = min(length, boundary - prefix_len)
    for start, end in getattr(req, "prefill_atomic_ranges", ()):
        if start < prefix_len < end:
            raise InvalidPrefillRange("cached prefix splits an indivisible prefill attention range")
        if start < prefix_len + length < end:
            length = start - prefix_len if prefix_len < start else end - prefix_len
            if length > available:
                return 0
            break
    if boundary is not None and prefix_len + length > boundary:
        raise InvalidPrefillRange("required checkpoint splits an indivisible attention range")
    if alignment is not None and (is_truncated or length < int(proposed)) and length % alignment:
        raise InvalidPrefillRange("prefill atomic boundary conflicts with required chunk alignment")
    return length


def request_chunk_limit(req, rem_chunk_tokens):
    """Cap remaining chunk budget by optional checkpoint stride boundary."""
    stride = getattr(req, "prefill_checkpoint_stride", 0)
    if not stride:
        return rem_chunk_tokens
    boundary_tokens = stride - req.prefix_len % stride
    if rem_chunk_tokens is None:
        return boundary_tokens
    return min(rem_chunk_tokens, boundary_tokens)


def has_chunk_constraints(req) -> bool:
    return bool(
        getattr(req, "prefill_atomic_ranges", ())
        or getattr(req, "prefill_checkpoint_stride", 0)
    )
