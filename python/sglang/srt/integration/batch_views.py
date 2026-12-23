"""Keep request-indexed metadata and flattened token views aligned on selection."""
import torch
from sglang.srt.utils import is_pin_memory_available

def filter_extend_fields(self, keep_indices, keep_indices_device):
    if self.forward_mode is None or not self.forward_mode.is_extend() or self.extend_lens is None:
        return False

    old_extend_lens = list(self.extend_lens)
    if len(old_extend_lens) != len(self.reqs):
        # A completed EXTEND batch can already have been merged into the
        # running decode batch. Its flattened prefill tensors are dead at
        # that point and merge_batch intentionally does not extend this
        # metadata. Only fresh, internally complete EXTEND batches need
        # token-layout filtering before their forward pass.
        return False

    offsets = [0]
    for length in old_extend_lens:
        offsets.append(offsets[-1] + int(length))
    token_indices = [position for index in keep_indices
                     for position in range(offsets[index], offsets[index + 1])]
    token_indices_device = torch.tensor(
        token_indices,
        dtype=torch.int64,
        pin_memory=is_pin_memory_available(self.device),
    ).to(self.device, non_blocking=True)

    for field in ("input_ids", "out_cache_loc", "input_embeds", "token_type_ids"):
        value = getattr(self, field, None)
        if value is not None:
            setattr(self, field, value[token_indices_device])

    old_prefix_lens = list(self.prefix_lens)
    old_logprob_start_lens = list(self.extend_logprob_start_lens)
    self.prefix_lens = [old_prefix_lens[i] for i in keep_indices]
    self.extend_lens = [old_extend_lens[i] for i in keep_indices]
    self.extend_logprob_start_lens = [
        old_logprob_start_lens[i] for i in keep_indices
    ]
    self.extend_num_tokens = sum(self.extend_lens)

    if self.extend_input_logprob_token_ids is not None:
        offsets = [0]
        for length, start in zip(old_extend_lens, old_logprob_start_lens):
            offsets.append(offsets[-1] + max(int(length) - int(start), 0))
        logprob_indices = [position for index in keep_indices
                           for position in range(offsets[index], offsets[index + 1])]
        # prepare_for_extend keeps these IDs on CPU until model-worker input
        # preparation. Other flattened fields are already on the compute
        # device; select using the actual storage device of this field.
        logprob_device = self.extend_input_logprob_token_ids.device
        logprob_indices_device = torch.tensor(
            logprob_indices,
            dtype=torch.int64,
            device=logprob_device,
        )
        self.extend_input_logprob_token_ids = (
            self.extend_input_logprob_token_ids[logprob_indices_device]
        )

    if getattr(self, "dimensions", None) is not None:
        self.dimensions = [self.dimensions[i] for i in keep_indices]
    return True


def filter_encoder_decoder_fields(self, keep_indices, keep_indices_device):
    """Keep request- and token-indexed encoder metadata aligned."""

    old_encoder_lens_cpu = list(self.encoder_lens_cpu)
    old_encoder_cached = (
        list(self.encoder_cached) if self.encoder_cached is not None else None
    )

    if self.encoder_out_cache_loc is not None and old_encoder_cached is not None:
        offsets = [0]
        for length, cached in zip(old_encoder_lens_cpu, old_encoder_cached):
            offsets.append(offsets[-1] + (0 if cached else int(length)))
        encoder_token_indices = [position for index in keep_indices
                                 for position in range(offsets[index], offsets[index + 1])]
        encoder_token_indices_device = torch.tensor(
            encoder_token_indices,
            dtype=torch.int64,
            pin_memory=is_pin_memory_available(self.device),
        ).to(self.device, non_blocking=True)
        self.encoder_out_cache_loc = self.encoder_out_cache_loc[
            encoder_token_indices_device
        ]

    self.encoder_lens = self.encoder_lens[keep_indices_device]
    self.encoder_lens_cpu = [old_encoder_lens_cpu[i] for i in keep_indices]
    if old_encoder_cached is not None:
        self.encoder_cached = [old_encoder_cached[i] for i in keep_indices]



def validate_request_selection(reqs, keep_indices):
    if len(set(keep_indices)) != len(keep_indices) or any(
        type(i) is not int or not 0 <= i < len(reqs) for i in keep_indices
    ):
        raise ValueError("batch selection requires unique in-range request indices")
    selected = set(keep_indices)
    groups = {}
    for index, req in enumerate(reqs):
        group, _ = req.get_group_specs()
        if group is not None:
            groups.setdefault(group, []).append(index)
    for group, indices in groups.items():
        count = sum(index in selected for index in indices)
        if count and count != len(indices):
            raise ValueError(f"batch selection splits atomic request group {group!r}")
