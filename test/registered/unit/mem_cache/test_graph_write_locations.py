"""Stable graph write views preserve live ids and isolate inactive lanes."""
import unittest

import torch

from sglang.srt.mem_cache.kv.alloc.iteration_ids import prepare_graph_write_locations


class TestGraphWriteLocations(unittest.TestCase):
    def test_capture_uses_pool_padding_without_replacing_storage(self):
        for padding in (0, 913):
            for dtype in (torch.int32, torch.int64):
                for n in (0, 3, 8):
                    with self.subTest(padding=padding, dtype=dtype, n=n):
                        buffer = torch.arange(8, dtype=dtype)
                        address = buffer.data_ptr()
                        active = prepare_graph_write_locations(
                            buffer, n, padding, in_capture=True
                        )
                        self.assertEqual(buffer.data_ptr(), address)
                        self.assertEqual(active.shape, (n,))
                        self.assertEqual(active.untyped_storage().data_ptr(), address)
                        self.assertTrue(torch.equal(buffer, torch.full_like(buffer, padding)))

    def test_replay_shrinking_and_growing_bucket_does_not_retain_live_tail(self):
        for padding in (0, 913):
            with self.subTest(padding=padding):
                buffer = torch.full((8,), -1, dtype=torch.int64)
                address = buffer.data_ptr()
                # A full bucket followed by a small one must discard stale
                # physical destinations; a later larger bucket must still alias
                # the same storage captured by the attention kernel.
                for n in (8, 3, 0, 6):
                    before = buffer.clone()
                    active = prepare_graph_write_locations(
                        buffer, n, padding, in_capture=False
                    )
                    self.assertTrue(torch.equal(active, before[:n]))
                    self.assertTrue(torch.equal(buffer[n:], torch.full_like(buffer[n:], padding)))
                    ids = torch.arange(100, 100 + n, dtype=buffer.dtype)
                    active.copy_(ids)
                    self.assertEqual(buffer.data_ptr(), address)
                    self.assertTrue(torch.equal(buffer[:n], ids))
                    self.assertTrue(torch.equal(buffer[n:], torch.full_like(buffer[n:], padding)))

    def test_subview_preserves_other_graph_buckets(self):
        storage = torch.arange(16, dtype=torch.int64)
        before = storage.clone()
        buffer = storage[4:12]
        active = prepare_graph_write_locations(buffer, 2, 913, in_capture=False)
        active.copy_(torch.tensor([101, 102]))
        self.assertTrue(torch.equal(storage[:4], before[:4]))
        self.assertTrue(torch.equal(storage[12:], before[12:]))
        self.assertEqual(storage[4:12].tolist(), [101, 102, 913, 913, 913, 913, 913, 913])


if __name__ == '__main__':
    unittest.main()
