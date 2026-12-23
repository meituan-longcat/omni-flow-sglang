"""Optional reverse interoperability using actual scheduler structs and reasons."""
from array import array
import json
import os
import subprocess
import unittest

import msgspec

from sglang.srt.managers.io_struct import BatchTokenIDOutput, msgpack_decode, msgpack_encode
from sglang.srt.managers.schedule_batch import (
    FINISH_ABORT, FINISH_LENGTH, FINISH_MATCHED_STR, FINISH_MATCHED_TOKEN,
)


def output_packet(rids, reasons):
    count = len(rids)
    values = {field.name: None for field in msgspec.structs.fields(BatchTokenIDOutput)
              if field.required}
    values.update(rids=rids, finished_reasons=reasons, decoded_texts=[""] * count,
        decode_ids=[array("i") for _ in rids], read_offsets=[0] * count,
        output_ids=[array("i", [3]) for _ in rids], skip_special_tokens=[True] * count,
        spaces_between_special_tokens=[True] * count, no_stop_trim=[False] * count,
        prompt_tokens=[2] * count, reasoning_tokens=[0] * count,
        completion_tokens=[1] * count, cached_tokens=[0] * count)
    return BatchTokenIDOutput(**values)


class TestRustOutputWire(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("OMNI_FLOW_WIRE_DECODE_FIXTURE"), "Rust decoder executable not selected")
    def test_real_scheduler_outputs_and_finish_reasons(self):
        reasons = [None, FINISH_LENGTH(1).to_json(), FINISH_MATCHED_TOKEN(3).to_json(),
                   FINISH_MATCHED_STR("stop").to_json(), FINISH_ABORT("cancelled").to_json()]
        for selected in ([None], reasons):
            with self.subTest(reasons=selected):
                rids = [f"wire-{i}" for i in range(len(selected))]
                packet = output_packet(rids, selected)
                packet.native_customized_info = [{"tokens": {}, "request": {"scores": [{"position": 1, "scores": {"value": 0.25}}]}} for _ in rids]
                data = msgpack_encode(packet)
                self.assertEqual(msgpack_decode(data), packet)
                result = subprocess.run([os.environ["OMNI_FLOW_WIRE_DECODE_FIXTURE"]],
                                        input=data, capture_output=True, timeout=10, check=True)
                self.assertEqual(json.loads(result.stdout),
                                 [[rid, index, selected[index] is not None] for index, rid in enumerate(rids)])


if __name__ == "__main__":
    unittest.main()
