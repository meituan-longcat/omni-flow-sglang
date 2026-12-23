from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.kernels.ops.communication import all_reduce


@pytest.mark.parametrize("external", [False, True])
def test_result_storage_and_conversion(monkeypatch, external):
    storage = torch.arange(8, dtype=torch.float32)

    class ExternalTensor:
        def __dlpack_device__(self):
            return storage.__dlpack_device__()

        def __dlpack__(self, **kwargs):
            return storage.__dlpack__(**kwargs)

    result = ExternalTensor() if external else storage
    kernel = Mock(return_value=result)
    monkeypatch.setattr(
        all_reduce, "get_all_reduce_module",
        lambda *_: SimpleNamespace(all_reduce=kernel),
    )
    convert = Mock(wraps=torch.from_dlpack)
    monkeypatch.setattr(torch, "from_dlpack", convert)
    output = all_reduce.custom_all_reduce(
        SimpleNamespace(world_size=2), storage,
        SimpleNamespace(algo_name="test"),
    )
    assert output.data_ptr() == storage.data_ptr()
    output.add_(1)
    assert torch.equal(storage, torch.arange(1, 9, dtype=torch.float32))
    if external:
        convert.assert_called_once_with(result)
    else:
        assert output is storage
        convert.assert_not_called()
