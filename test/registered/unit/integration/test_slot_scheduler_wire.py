"""Full scheduler decoder parity with a Rust-generated ZMQ request fixture."""
import unittest
from unittest.mock import patch

from sglang.srt.managers.io_struct import msgpack_decode, msgpack_encode

# Produced by omni_flow/compute_flow/llm/native/examples/wire_fixture.rs.
RUST_REQUEST = bytes.fromhex(
    "dc0021b9546f6b656e697a656447656e6572617465526571496e707574a766697874757265b76970633a2f2f2f746d702f6f6d6e692d66697874757265c0c7120100000002a169010000000200000003000000c0c0c0dc002004c0c0c0cb3ff0000000000000cb3ff000000000000001cb0000000000000000cb0000000000000000cb0000000000000000cb3ff00000000000000001c0c0c0c0c0c2c3c3c2c0c0c0c0c0c0c00000c3c2ff00c0c3c2c2c2c200c2c0c0c0c0c0c0c0c0c0c001c0a8616666696e697479"
)


class TestSchedulerSlotWire(unittest.TestCase):
    def test_rust_request_decodes_with_defaulted_extension(self):
        req = msgpack_decode(RUST_REQUEST)
        self.assertEqual(list(req.input_ids), [1, 2, 3])
        self.assertEqual(req.rid, "fixture")
        self.assertEqual(req.routed_dp_rank, 1)
        self.assertEqual(req.routing_key, "affinity")
        self.assertEqual(req.sampling_params.max_new_tokens, 4)
        self.assertEqual(req.sampling_params.top_k, 1)
        self.assertIsNone(req.reserved_slot_request)

    def test_native_metadata_roundtrip_uses_plain_wire_map(self):
        req = msgpack_decode(RUST_REQUEST)
        req.native_input_extra_infos = {"omni_flow": {"prefix_len": 16, "extend_len": 4}}
        req.unwrap_pickle_fields()
        req.wrap_pickle_fields()
        actual = msgpack_decode(msgpack_encode(req))
        actual.unwrap_pickle_fields()
        self.assertEqual(actual.input_extra_infos, req.native_input_extra_infos)
        self.assertIs(actual.input_extra_infos, actual.native_input_extra_infos)
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            actual.input_extra_infos = {"different": True}
            actual.wrap_pickle_fields()

    def test_removed_slot_protocol_is_rejected(self):
        import msgspec
        packet = msgspec.msgpack.decode(RUST_REQUEST)
        packet.extend([None] * (52 - len(packet)))
        packet[51] = {"version": 1, "outputs": []}
        with self.assertRaises(msgspec.ValidationError):
            msgpack_decode(msgspec.msgpack.encode(packet))

    def test_native_group_metadata_retains_dp_affinity_before_unwrap(self):
        from sglang.srt.integration.group_dp_affinity import GroupDPAffinityMixin

        controller = GroupDPAffinityMixin()
        controller.group_affinity_capacity = 8
        controller.group_affinity_timeout = 30
        first = msgpack_decode(RUST_REQUEST)
        first.native_input_extra_infos = {
            "group_scope": "scope", "group_name": "pair", "group_size": 2,
            "omni_flow": {"native_output_stream": "canonical-descriptor"},
        }
        first = msgpack_decode(msgpack_encode(first))
        self.assertIsNone(first.input_extra_infos)
        controller._record_group_dispatch(first, 1)
        sibling = msgpack_decode(msgpack_encode(first))
        sibling.rid = "sibling"
        self.assertEqual(controller._existing_group_target(sibling), 1)
        # The DP layer must not materialize, mutate or pickle native metadata.
        self.assertIsNone(sibling.input_extra_infos)
        self.assertEqual(sibling.native_input_extra_infos, first.native_input_extra_infos)
        sibling.routed_dp_rank = 0
        self.assertEqual(controller._existing_group_target(sibling), 1)
        self.assertIn("conflicts", sibling.omni_admission_error)
        sibling.routed_dp_rank = 1
        sibling.omni_admission_error = None
        controller._record_group_dispatch(sibling, 1)
        self.assertFalse(controller._group_affinity_state())

    def test_conflicting_native_group_columns_do_not_crash_dp_controller(self):
        from sglang.srt.integration.group_dp_affinity import GroupDPAffinityMixin

        req = msgpack_decode(RUST_REQUEST)
        req.native_input_extra_infos = {
            "group_scope": "scope", "group_name": "pair", "group_size": 2,
        }
        req.input_extra_infos = {"group_scope": "other"}
        self.assertIsNone(GroupDPAffinityMixin._group_dispatch_spec(req))
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            req.unwrap_pickle_fields()

    @patch("sglang.srt.managers.io_struct._USE_PICKLE_IPC", False)
    def test_legacy_and_unwrapped_native_group_views_share_routing(self):
        from sglang.srt.integration.group_dp_affinity import GroupDPAffinityMixin
        from sglang.srt.managers.io_struct import wrap_as_pickle

        metadata = {"group_scope": "scope", "group_name": "pair", "group_size": 2}
        req = msgpack_decode(RUST_REQUEST)
        req.input_extra_infos = wrap_as_pickle(metadata)
        req = msgpack_decode(msgpack_encode(req))
        self.assertEqual(GroupDPAffinityMixin._group_dispatch_spec(req), (("scope", "pair"), 2))
        req.input_extra_infos = None
        req.native_input_extra_infos = metadata
        req.unwrap_pickle_fields()
        self.assertIs(req.input_extra_infos, metadata)
        self.assertEqual(GroupDPAffinityMixin._group_dispatch_spec(req), (("scope", "pair"), 2))


if __name__ == "__main__":
    unittest.main()
