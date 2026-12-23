"""Capture resets only declared index buffers, preserving pool ownership."""
from dataclasses import dataclass

import torch

from sglang.srt.model_executor.input_buffers import ForwardInputBuffers


@dataclass
class ReadBuffers(ForwardInputBuffers):
    positions: torch.Tensor
    hidden_states: torch.Tensor


@dataclass
class WriteBuffers(ReadBuffers):
    out_cache_loc: torch.Tensor


def test_read_only_buffers_do_not_require_write_addresses():
    buffers = ReadBuffers(torch.full((4,), 7), torch.full((4,), 11))
    buffers.reset_index_buffers(cache_loc_padding_value=23)
    assert buffers.positions.tolist() == [0] * 4
    assert buffers.hidden_states.tolist() == [11] * 4


def test_recapture_restores_native_padding_without_replacing_storage():
    buffers = WriteBuffers(torch.full((4,), 7), torch.full((4,), 11), torch.full((4,), 9))
    address = buffers.out_cache_loc.data_ptr()
    buffers.reset_index_buffers(cache_loc_padding_value=23)
    assert buffers.out_cache_loc.data_ptr() == address
    assert buffers.out_cache_loc.tolist() == [23] * 4
    assert buffers.positions.tolist() == [0] * 4
    assert buffers.hidden_states.tolist() == [11] * 4
    buffers.reset_index_buffers()
    assert buffers.out_cache_loc.tolist() == [0] * 4
