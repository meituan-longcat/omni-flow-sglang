"""Unit test for DetokenizerManager.trim_matched_stop.

Under speculative decoding the output handed to trim_matched_stop may carry
content after the matched stop. With no_stop_trim the stop string must be kept
but the trailing over-generation still dropped (`output[:end]`); without it the
stop is removed (`output[:pos]`). Pure CPU: calls the method with a stub self,
so no DetokenizerManager.__init__ / IPC / tokenizer."""

import unittest
from array import array
import msgspec
from sglang.srt.managers.io_struct import BatchTokenIDOutput
from types import SimpleNamespace

from sglang.srt.managers.detokenizer_manager import (
    DetokenizeHeader,
    DetokenizeStateTable,
    DetokenizerManager,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

GPT_OSS_CALL_TOKEN = 200012


def _trim(output, matched, no_stop_trim, *, gpt_oss=False, tool_close=()):
    stub = SimpleNamespace(
        is_tool_call_parser_gpt_oss=gpt_oss, tool_close_token_ids=frozenset(tool_close)
    )
    finished_reason = None if matched is None else {"matched": matched}
    return DetokenizerManager.trim_matched_stop(
        stub, output, finished_reason, no_stop_trim
    )


class TestTrimMatchedStop(unittest.TestCase):
    def test_native_output_descriptors_survive_real_detokenization(self):
        manager = DetokenizerManager.__new__(DetokenizerManager)
        manager.vocab_size = 10
        manager.detokenize_state_table = DetokenizeStateTable(capacity=16)
        manager.disable_tokenizer_batch_decode = True
        manager.is_tool_call_parser_gpt_oss = False
        manager.tool_close_token_ids = frozenset()
        manager.tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: "".join(map(str, ids)))
        fields = {field.name: None for field in msgspec.structs.fields(BatchTokenIDOutput)
                  if field.default is msgspec.NODEFAULT and field.default_factory is msgspec.NODEFAULT}
        packet = {"field": "hidden_states", "start": 0, "end": 2, "shape": [2, 8]}
        extra = [{"native_output_rows": [{"stream": "native-output", "start": 0, "end": 2}]}]
        header = DetokenizeHeader(
            http_worker_ipc=None,
            prompt_tail_ids=array("q"),
            skip_special_tokens=True,
            spaces_between_special_tokens=True,
            no_stop_trim=False,
        )
        fields.update(rids=["row"], finished_reasons=[{"type": "length", "length": 2}],
                      output_ids_flat=array("q", [1, 2]), output_ids_offsets=array("q", [0, 2]),
                      detokenize_headers=[header], completion_tokens=[2],
                      output_hidden_states=[[packet]], routed_experts=[packet],
                      output_extra_infos=extra)
        from unittest.mock import patch
        with patch("sglang.srt.managers.detokenizer_manager.maybe_perturb_batch_token_id_out"):
            output = manager.handle_batch_token_id_out(BatchTokenIDOutput(**fields))
        self.assertEqual(output.output_strs, ["12"])
        self.assertEqual(output.output_extra_infos, extra)
        self.assertEqual(output.output_hidden_states, [[packet]])
        self.assertEqual(output.routed_experts, [packet])
        self.assertIsNone(manager.detokenize_state_table.get("row"))


    def test_no_finished_reason_returns_output(self):
        self.assertEqual(_trim("abc", None, False), "abc")
    def test_no_matched_returns_output(self):
        stub = SimpleNamespace(is_tool_call_parser_gpt_oss=False)
        self.assertEqual(
            DetokenizerManager.trim_matched_stop(stub, "abc", {}, False), "abc"
        )

    # --- stop string ---
    def test_str_trim_removes_stop(self):
        # no_stop_trim=False: drop the stop string and anything after it.
        self.assertEqual(_trim("ans\n\nQuestion: A", "Question", False), "ans\n\n")

    def test_str_no_trim_keeps_stop_but_drops_trailing(self):
        # no_stop_trim=True: keep through the stop, drop the over-generated tail.
        self.assertEqual(
            _trim("ans\n\nQuestion: A", "Question", True), "ans\n\nQuestion"
        )

    # --- stop token ---
    def test_token_trim_drops_last(self):
        self.assertEqual(_trim([1, 2, 3], 3, False), [1, 2])

    def test_token_no_trim_keeps_all(self):
        self.assertEqual(_trim([1, 2, 3], 3, True), [1, 2, 3])

    def test_token_zero_is_a_stop_token(self):
        # Token id 0 is falsy; the guard checks `matched is None`, not truthiness.
        self.assertEqual(_trim([123, 0], 0, False), [123])
        self.assertEqual(_trim([123, 0], 0, True), [123, 0])

    def test_matched_none_inside_a_finished_reason_returns_output(self):
        stub = SimpleNamespace(is_tool_call_parser_gpt_oss=False)
        trimmed = DetokenizerManager.trim_matched_stop(
            stub, [123, 0], {"type": "stop", "matched": None}, False
        )
        self.assertEqual(trimmed, [123, 0])

    def test_token_gpt_oss_call_kept(self):
        # gpt-oss tool-call token is also an eos; keep it even when trimming.
        self.assertEqual(
            _trim([1, 2, GPT_OSS_CALL_TOKEN], GPT_OSS_CALL_TOKEN, False, gpt_oss=True),
            [1, 2, GPT_OSS_CALL_TOKEN],
        )

    def test_token_tool_close_kept(self):
        self.assertEqual(_trim([1, 2, 3], 3, False, tool_close=[3]), [1, 2, 3])
        self.assertEqual(_trim([1, 2, 4], 4, False, tool_close=[3]), [1, 2])


if __name__ == "__main__":
    unittest.main()
