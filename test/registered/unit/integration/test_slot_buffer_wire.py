"""Exercise the production buffer parser without importing CUDA dependencies."""
import ast
from array import array
from pathlib import Path
import struct
import unittest

import msgspec

SOURCE = Path(__file__).resolve().parents[4] / "python/sglang/srt/utils/msgpack_utils.py"
node = next(node for node in ast.parse(SOURCE.read_text()).body
            if isinstance(node, ast.FunctionDef) and node.name == "_unpack_buffer_ext")
namespace = dict(msgspec=msgspec, _MSGPACK_BUFFER_METADATA_SIZE=struct.Struct(">I"))
exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(SOURCE), "exec"), namespace)
unpack = namespace["_unpack_buffer_ext"]


class TestBufferBoundary(unittest.TestCase):
    def test_array_extension_is_bounded_inside_larger_message(self):
        source = array("i", [1, 2, 3])
        metadata = msgspec.msgpack.encode("i")
        payload = struct.pack(">I", len(metadata)) + metadata + source.tobytes()
        # A following field exposes an ext memoryview whose shape can cover
        # the outer message in msgspec 0.19, while nbytes is still correct.
        encoded = msgspec.msgpack.encode([msgspec.msgpack.Ext(1, payload), "tail" * 100])
        def decode(code, data):
            typecode, buffer = unpack(data)
            result = array(typecode)
            result.frombytes(buffer)
            return result
        decoded = msgspec.msgpack.decode(encoded, ext_hook=decode)
        self.assertEqual(decoded, [source, "tail" * 100])

    def test_metadata_cannot_claim_following_field(self):
        payload = struct.pack(">I", 100) + b"x"
        encoded = msgspec.msgpack.encode([msgspec.msgpack.Ext(1, payload), "tail" * 100])
        with self.assertRaisesRegex(msgspec.DecodeError, "invalid metadata"):
            msgspec.msgpack.decode(encoded, ext_hook=lambda code, data: unpack(data))

    def test_short_extension_does_not_read_outer_message(self):
        encoded = msgspec.msgpack.encode([msgspec.msgpack.Ext(1, b"x"), "tail" * 100])
        with self.assertRaisesRegex(msgspec.DecodeError, "missing metadata"):
            msgspec.msgpack.decode(encoded, ext_hook=lambda code, data: unpack(data))


if __name__ == "__main__":
    unittest.main()
