"""Startup hook ownership and failure behavior, independent of model identity."""
from types import SimpleNamespace
from unittest.mock import patch
import pytest
import torch
from sglang.srt.model_executor.model_runner_components import load_model_utils as util


class Operator(torch.nn.Module):
    def __init__(self, events):
        super().__init__()
        self.events = events

    def precompile_operator_kernels_after_loading(self):
        self.events.append("operator")


class Model(torch.nn.Module):
    def __init__(self, events):
        super().__init__()
        self.events = events
        self.first = Operator(events)
        self.alias = self.first

    def precompile_kernels_after_loading(self):
        self.events.append("model")


def platform(events):
    return SimpleNamespace(synchronize=lambda: events.append("sync"),
                           empty_cache=lambda: events.append("empty"))


def test_shared_operator_and_existing_model_hook_each_run_once():
    events = []
    with patch.object(util, "current_platform", platform(events)):
        util.maybe_precompile_model_kernels_after_loading(Model(events), "cuda")
    assert events == ["sync", "empty", "model", "operator", "sync", "empty"]


def test_cpu_keeps_existing_model_hook_without_cuda_operator_work():
    events = []
    with patch.object(util, "current_platform", platform(events)):
        util.maybe_precompile_model_kernels_after_loading(Model(events), "cpu")
    assert events == ["model"]


def test_non_module_model_retains_original_precompile_contract():
    events = []
    model = SimpleNamespace(precompile_kernels_after_loading=lambda: events.append("model"))
    with patch.object(util, "current_platform", platform(events)):
        util.maybe_precompile_model_kernels_after_loading(model, "cuda")
    assert events == ["sync", "empty", "model", "sync", "empty"]


def test_operator_failure_is_not_silently_accepted_as_ready():
    model = Model([])
    def fail():
        raise RuntimeError("compiler failure")
    model.first.precompile_operator_kernels_after_loading = fail
    with patch.object(util, "current_platform", platform([])):
        with pytest.raises(RuntimeError, match="compiler failure"):
            util.maybe_precompile_model_kernels_after_loading(model, "cuda")


@pytest.mark.parametrize("dispatch", ["lazy_cuda", "bound_cuda", "native", "override", "forced"])
def test_rope_precompile_respects_lazy_and_overridden_dispatch(dispatch):
    from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
    from sglang.kernels.ops.attention import rope
    from sglang.kernels import fused_op
    from types import MethodType
    from unittest.mock import Mock

    # Exercise the actual startup method without allocating any CUDA tensor.
    op = SimpleNamespace(
        cos_sin_cache=SimpleNamespace(device=SimpleNamespace(type="cuda")),
        use_fallback_kernel=False, dtype=torch.bfloat16,
        is_neox_style=True, rotary_dim=64,
    )
    cuda = MethodType(RotaryEmbedding.forward_cuda, op)
    other = MethodType(RotaryEmbedding.forward_native, op)
    if dispatch == "override":
        def custom_forward(self, *args, **kwargs):
            raise AssertionError("Precompilation must not execute a forward")
        other = MethodType(custom_forward, op)
    op._forward_method = None if dispatch == "lazy_cuda" else (
        other if dispatch in ("native", "override") else cuda
    )
    op._resolve_forward_method = Mock(return_value=cuda)
    with patch.object(fused_op, "get_fused_op_backend",
                      return_value=object() if dispatch == "forced" else None), \
         patch.object(rope, "_jit_fused_rope_module") as compile_kernel:
        RotaryEmbedding.precompile_operator_kernels_after_loading(op)
    assert compile_kernel.call_count == int(dispatch in ("lazy_cuda", "bound_cuda"))
    assert op._resolve_forward_method.call_count == int(dispatch == "lazy_cuda")
    if dispatch == "lazy_cuda":
        assert op._forward_method is None  # Preload must not freeze runtime dispatch.
