"""Rank partitions for resources shared by one request replica.

Attention DP separates requests; CP and TP cooperate on the same request.
Pipeline stages own different components of that request. These groups are
control/resource boundaries and do not replace attention compute groups.
"""


def request_group_ranks(tp_size: int, pp_size: int, attn_dp_size: int):
    if any(type(size) is not int or size < 1 for size in (tp_size, pp_size, attn_dp_size)):
        raise ValueError("request parallel dimensions must be positive integers")
    if tp_size % attn_dp_size:
        raise ValueError("request parallel TP must be divisible by attention DP")
    width = tp_size // attn_dp_size
    stages = [
        list(range(stage * tp_size + dp * width, stage * tp_size + (dp + 1) * width))
        for stage in range(pp_size)
        for dp in range(attn_dp_size)
    ]
    return stages
