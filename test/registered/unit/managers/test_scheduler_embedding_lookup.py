import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.io_struct import EmbeddingLookupReqInput
from sglang.srt.managers.scheduler import Scheduler

register_cpu_ci(est_time=2, suite="stage-a-test-cpu")


class TestSchedulerEmbeddingLookup(unittest.TestCase):
    def test_model_lookup_runs_on_forward_stream(self):
        scheduler = Scheduler.__new__(Scheduler)
        stream_state = SimpleNamespace(active=False)

        @contextmanager
        def forward_stream():
            stream_state.active = True
            try:
                yield
            finally:
                stream_state.active = False

        def embedding_lookup(rid, input_ids_list, aux_info):
            self.assertTrue(stream_state.active)
            self.assertEqual(rid, "request-1")
            self.assertEqual(input_ids_list, [[1, 2, 3]])
            self.assertEqual(aux_info, {"source": "test"})
            return {"embs": "result"}

        scheduler.forward_stream_ctx = forward_stream()
        scheduler.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(embedding_lookup=embedding_lookup)
        )
        scheduler.send_to_tokenizer = MagicMock()
        request = EmbeddingLookupReqInput(
            rid="request-1",
            input_ids_list=[[1, 2, 3]],
            aux_info={"source": "test"},
        )

        scheduler.handle_embedding_lookup(request)

        output = scheduler.send_to_tokenizer.send_output.call_args.args[0]
        self.assertEqual(output.rid, request.rid)
        self.assertEqual(output.output_dict, {"embs": "result"})
        self.assertFalse(stream_state.active)


if __name__ == "__main__":
    unittest.main()
