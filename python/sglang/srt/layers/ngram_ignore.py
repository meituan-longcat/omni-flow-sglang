import torch


def parse_ignore_token_ids(spec) -> list[int]:
    """Normalize an n-gram ignore-token config into a flat ID list."""
    if spec is None:
        return []
    if isinstance(spec, str):
        ids = []
        for segment in spec.split(","):
            segment = segment.strip()
            if not segment:
                continue
            if ":" in segment:
                start, end = segment.split(":", 1)
                ids.extend(range(int(start), int(end)))
            else:
                ids.append(int(segment))
        return sorted(set(ids))
    return sorted(set(int(token_id) for token_id in spec))


def compact_token_id_ranges(token_ids) -> list[tuple[int, int]]:
    """Convert sorted or unsorted IDs to half-open contiguous ranges."""
    ranges = []
    for token_id in sorted(set(int(value) for value in token_ids)):
        if ranges and token_id == ranges[-1][1]:
            ranges[-1] = (ranges[-1][0], token_id + 1)
        else:
            ranges.append((token_id, token_id + 1))
    return ranges


def token_id_range_mask(
    input_ids: torch.Tensor, ranges: list[tuple[int, int]]
) -> torch.Tensor:
    """Build a CUDA Graph capture-safe mask for fixed token-ID ranges."""
    mask = torch.zeros_like(input_ids, dtype=torch.bool)
    for start, end in ranges:
        mask |= (input_ids >= start) & (input_ids < end)
    return mask
