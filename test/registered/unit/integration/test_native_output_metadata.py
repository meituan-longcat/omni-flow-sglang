"""Portable output metadata must preserve row identity and isolate containers."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

SOURCE = Path(__file__).resolve().parents[4] / 'python/sglang/srt/integration/metadata.py'
spec = importlib.util.spec_from_file_location('native_output_metadata_under_test', SOURCE)
metadata = importlib.util.module_from_spec(spec)
spec.loader.exec_module(metadata)


def request(value, native):
    return SimpleNamespace(output_extra_info=value, native_output_metadata=native)


class NativeOutputMetadataTest(unittest.TestCase):
    def test_mixed_batch_preserves_rows_and_freezes_metadata(self):
        opaque = object()
        native = request({'end': 8, 'slots': (2, 3)}, True)
        legacy = request({'opaque': opaque}, False)
        rows = [native, legacy, request(None, True)]
        old, plain = metadata.output_metadata(rows, partition_native=True)
        self.assertEqual(old, [None, {'opaque': opaque}, None])
        self.assertEqual(plain, [{'end': 8, 'slots': [2, 3]}, None, None])
        native.output_extra_info['end'] = 9
        self.assertEqual(plain[0]['end'], 8)

    def test_failed_conversion_preserves_source_metadata(self):
        for invalid in (object(), float('nan'), float('inf'), 1 << 64, {1: 'bad'}, b'opaque'):
            rows = [request({'end': 7}, True), request({'bad': invalid}, True)]
            with self.assertRaises(ValueError):
                metadata.output_metadata(rows, partition_native=True)
            self.assertEqual(rows[0].output_extra_info, {'end': 7})

    def test_legacy_contract_and_empty_columns(self):
        self.assertIsNone(metadata.output_metadata([request(None, False)]))
        self.assertEqual(metadata.output_metadata([request(None, True)], partition_native=True),
                         (None, None))
        self.assertEqual(metadata.output_metadata([request({'end': 1}, False)]), [{'end': 1}])

    def test_native_snapshot_copies_shared_containers_independently(self):
        shared = [{'slots': (2, 3)}]
        source = {'left': shared, 'right': shared}
        legacy = metadata.output_metadata([request(source, False)])[0]
        self.assertIs(legacy['left'], legacy['right'])
        _, rows = metadata.output_metadata([request(source, True)], partition_native=True)
        snapshot = rows[0]
        self.assertEqual(snapshot, {'left': [{'slots': [2, 3]}], 'right': [{'slots': [2, 3]}]})
        self.assertIsNot(snapshot['left'], snapshot['right'])
        self.assertIsNot(snapshot['left'][0], snapshot['right'][0])
        shared.append({'slots': (4,)})
        snapshot['left'][0]['slots'].append(5)
        self.assertEqual(snapshot['right'], [{'slots': [2, 3]}])

    def test_native_snapshot_preserves_container_subclass_normalization(self):
        class Map(dict):
            pass
        class Rows(list):
            pass
        class Columns(tuple):
            pass
        source = Map(values=Rows([Columns((1, 2)), Map(end=3)]))
        _, rows = metadata.output_metadata([request(source, True)], partition_native=True)
        self.assertEqual(rows, [{'values': [[1, 2], {'end': 3}]}])
        self.assertIs(type(rows[0]), dict)
        self.assertIs(type(rows[0]['values']), list)
        self.assertIs(type(rows[0]['values'][0]), list)
        self.assertIs(type(rows[0]['values'][1]), dict)

    def test_native_snapshot_rejects_cycles_through_supported_containers(self):
        for via_tuple in (False, True):
            values = []
            values.append((values,) if via_tuple else values)
            source = {'values': values}
            for native in (False, True):
                with self.subTest(via_tuple=via_tuple, native=native):
                    with self.assertRaisesRegex(ValueError, 'cyclic'):
                        metadata.output_metadata([request(source, native)], partition_native=True)
            self.assertIs(values[0][0] if via_tuple else values[0], values)

    def test_native_snapshot_preserves_scalar_and_root_boundaries(self):
        valid = {'min': -(1 << 63), 'max': (1 << 64) - 1,
                 'bool': True, 'float': 1.25, 'string': 'wire', 'nil': None}
        _, rows = metadata.output_metadata([request(valid, True)], partition_native=True)
        self.assertEqual(rows, [valid])
        class Integer(int):
            pass
        class String(str):
            pass
        for invalid in (-(1 << 63) - 1, 1 << 64, float('-inf'),
                        Integer(2), String('value'), {String('key'): 3}, {1, 2}):
            with self.subTest(invalid=repr(invalid)):
                with self.assertRaises(ValueError):
                    metadata.output_metadata([request({'bad': invalid}, True)], partition_native=True)
        for invalid_root in ([], (), 1, 'invalid'):
            with self.assertRaisesRegex(ValueError, 'dictionary or None'):
                metadata.output_metadata([request(invalid_root, True)], partition_native=True)

    def test_rejected_native_snapshot_does_not_pin_opaque_leaf(self):
        import gc
        import weakref

        class View:
            pass
        # Run this check against BOTH frozen sources. Error traceback frames
        # can retain locals independently of the candidate's copy strategy.
        enabled = gc.isenabled()
        gc.disable()
        try:
            view = View()
            reference = weakref.ref(view)
            source = {'nested': [view]}
            with self.assertRaises(ValueError):
                metadata.output_metadata([request(source, True)], partition_native=True)
            del view, source
            self.assertIsNone(reference())
        finally:
            if enabled:
                gc.enable()

    def test_conversion_and_partition_share_one_native_property_read(self):
        class DynamicRequest:
            output_extra_info = {'slots': (2, 3)}
            reads = 0

            @property
            def native_output_metadata(self):
                self.reads += 1
                return self.reads == 1

        row = DynamicRequest()
        self.assertEqual(metadata.output_metadata([row], partition_native=True),
                         (None, [{'slots': [2, 3]}]))
        self.assertEqual(row.reads, 1)
        legacy = DynamicRequest()
        self.assertEqual(metadata.output_metadata([legacy]), [{'slots': (2, 3)}])
        self.assertEqual(legacy.reads, 0)

    def test_invalid_keys_and_cycles_reject_without_mutating_the_source(self):
        values = []
        values.append(values)
        source = {1: values}
        # Combined invalid inputs can report the cycle or portable-map error
        # first. Both sources must reject and retain the original descriptors.
        with self.assertRaises(ValueError):
            metadata.output_metadata([request(source, True)], partition_native=True)
        self.assertIs(source[1], values)
        self.assertIs(values[0], values)


class CustomizedMetadataTest(unittest.TestCase):
    def test_customized_validator_keeps_strict_container_types(self):
        class Map(dict):
            pass
        class Rows(list):
            pass
        class Columns(tuple):
            pass
        for value in (Map(end=1), Rows([1]), Columns((1,))):
            with self.subTest(container=type(value).__name__):
                with self.assertRaises(ValueError):
                    metadata.partition_customized_info([request(None, True)], {'value': [[value]]})

    def test_mixed_rows_roundtrip_and_scalar_scores_without_pickle(self):
        opaque = object()
        rows = [request(None, True), request(None, False)]
        scores = [{"position": 12, "scores": {"focus": 0.5, "pitch": 0.25}}]
        values = {"scores": [scores, [opaque]], "other": [[2], []]}
        legacy, native = metadata.partition_customized_info(rows, values)
        self.assertEqual(native, [{"tokens": {"scores": scores, "other": [2]}, "request": {}}, None])
        self.assertIsNone(legacy["scores"][0])
        self.assertIs(legacy["scores"][1][0], opaque)
        self.assertEqual(metadata.merge_customized_info(legacy, native, 2), values)
        scores[0]["scores"]["focus"] = 0.75
        self.assertEqual(native[0]["tokens"]["scores"][0]["scores"]["focus"], 0.5)

    def test_native_has_no_legacy_fallback(self):
        for value in [object(), float("nan"), float("inf"), 1 << 64, {1: 2}]:
            values = {"value": [[value]]}
            with self.assertRaises(ValueError):
                metadata.partition_customized_info([request(None, True)], values)
            self.assertIs(values["value"][0][0], value)

    def test_native_only_does_not_duplicate_legacy_payload(self):
        values = {"value": [[1], [2]]}
        legacy, native = metadata.partition_customized_info(
            [request(None, True), request(None, True)], values)
        self.assertIsNone(legacy)
        self.assertEqual(metadata.merge_customized_info(legacy, native, 2), values)

    def test_alignment_and_collision_rejected(self):
        with self.assertRaises(ValueError):
            metadata.partition_customized_info([request(None, True)], {"value": []})
        with self.assertRaises(ValueError):
            metadata.merge_customized_info(None, [{}, {}], 1)
        with self.assertRaises(ValueError):
            metadata.merge_customized_info({"value": [[1]]}, [{"tokens": {"value": [2]}, "request": {}}], 1)

    def test_request_snapshot_is_not_sliced_by_token_count_or_accumulated(self):
        req = request(None, False)
        req.request_customized_info = {"scores": [
            {"position": 3, "value": .25}, {"position": 7, "value": .75}]}
        legacy, native = metadata.partition_customized_info([req], {"token_feature": [[1]]})
        self.assertEqual(legacy, {"token_feature": [[1]]})
        self.assertEqual(metadata.request_output_metadata(native, 0), req.request_customized_info)
        # Another decode callback carries the same snapshot, including both
        # prompt decisions even when only one sample was produced.
        _, later = metadata.partition_customized_info([req], {})
        self.assertEqual(metadata.request_output_metadata(later, 0), req.request_customized_info)
        req.request_customized_info["scores"].append({"position": 11, "value": .5})
        self.assertEqual(len(metadata.request_output_metadata(native, 0)["scores"]), 2)

    def test_request_and_token_scope_keys_cannot_collide(self):
        req = request(None, True)
        req.request_customized_info = {"same": 1}
        with self.assertRaises(ValueError):
            metadata.partition_customized_info([req], {"same": [[2]]})
        with self.assertRaises(ValueError):
            metadata.merge_customized_info(None, [{"tokens": {"same": [2]}, "request": {"same": 1}}], 1)


if __name__ == '__main__':
    unittest.main()
