"""CPU checks for publication ordering after auxiliary compute."""

from types import SimpleNamespace

import pytest

from sglang.srt.integration.request_runtime import external_generation_bundle
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


@pytest.mark.parametrize("keyword_arguments", [False, True])
def test_external_generation_bundle_dispatches_to_bound_driver(keyword_arguments):
    batch = object()
    result = object()
    recorded = []

    class BoundDriver:
        def forward(self, actual_batch, args, kwargs):
            recorded.append((actual_batch, args, kwargs))
            return result

    @external_generation_bundle
    def forward(worker, batch, on_publish=None):
        recorded.append(("direct", batch, on_publish))
        return result

    assert hasattr(forward, "__omni_numerical_bundle__")
    assert forward.__omni_numerical_bundle__[0] is forward

    standalone_worker = SimpleNamespace(
        target_worker=SimpleNamespace(model_runner=SimpleNamespace(request_cache=None))
    )
    def publish(value, *, ready):
        pass

    assert forward(standalone_worker, batch, publish) is result
    assert recorded == [("direct", batch, publish)]
    recorded.clear()

    external_worker = SimpleNamespace(
        target_worker=SimpleNamespace(model_runner=SimpleNamespace(request_cache=object())),
        _omni_numerical_bundle=BoundDriver(),
    )
    if keyword_arguments:
        assert forward(external_worker, batch=batch, on_publish=publish) is result
        assert recorded == [(batch, (), {"on_publish": publish})]
    else:
        assert forward(external_worker, batch, publish) is result
        assert recorded == [(batch, (publish,), {})]
