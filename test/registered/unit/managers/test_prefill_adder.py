import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.schedule_policy import AddReqResult, PrefillAdder
from sglang.srt.mem_cache.base_prefix_cache import (
    DecLockRefResult,
    IncLockRefResult,
)
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=8, suite="stage-b-test-1-gpu-small")
register_amd_ci(est_time=2, suite="stage-b-test-1-gpu-small-amd")


class TestPrefillAdder(CustomTestCase):
    def setUp(self):
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
        self.mock_tree_cache = self.create_tree_cache()
        self.mock_token_allocator = self.create_token_allocator()

    def create_tree_cache(
        self,
        *,
        full_evictable_size: int = 0,
        swa_evictable_size: int = 0,
        evictable_size: int = 0,
    ) -> MagicMock:
        tree_cache = MagicMock()
        tree_cache.full_evictable_size.return_value = full_evictable_size
        tree_cache.swa_evictable_size.return_value = swa_evictable_size
        tree_cache.evictable_size.return_value = evictable_size
        tree_cache.disable = False
        tree_cache.inc_lock_ref.return_value = IncLockRefResult()
        tree_cache.dec_lock_ref.return_value = DecLockRefResult()
        return tree_cache

    def create_token_allocator(
        self,
        *,
        full_available_size: int = 0,
        swa_available_size: int = 0,
        available_size: int = 0,
    ) -> MagicMock:
        allocator = MagicMock()
        allocator.full_available_size.return_value = full_available_size
        allocator.swa_available_size.return_value = swa_available_size
        allocator.available_size.return_value = available_size
        return allocator

    def create_running_batch(self, reqs=None) -> MagicMock:
        batch = MagicMock()
        batch.reqs = list(reqs or [])
        batch.release_req.return_value = None
        batch.filter_batch.return_value = None
        return batch

    def create_server_args(
        self, *, schedule_low_priority_values_first: bool
    ) -> MagicMock:
        server_args = MagicMock()
        server_args.schedule_low_priority_values_first = (
            schedule_low_priority_values_first
        )
        return server_args

    def create_mock_req(self, rid, priority, max_new_tokens, output_len=0, wait_time=0):
        req = MagicMock(spec=Req)
        req.rid = str(rid)
        req.priority = priority
        req.extend_input_len = 0
        req.extend_logprob_start_len = 0
        req.output_ids = [0] * output_len
        req.sampling_params = SimpleNamespace(max_new_tokens=max_new_tokens)
        req.time_stats = SimpleNamespace(wait_queue_entry_time=wait_time)
        req.finished.return_value = False
        return req

    def create_prefill_req(self, rid, input_len, atomic_ranges=None):
        req = self.create_mock_req(rid, priority=0, max_new_tokens=16)
        req.extend_input_len = input_len
        req.host_hit_length = 0
        req.prefix_indices = []
        req.fill_ids = list(range(input_len))
        req.origin_input_ids = list(range(input_len))
        req.last_node = MagicMock()
        req.prefill_atomic_ranges = list(atomic_ranges or [])
        req.sampling_params.ignore_eos = False
        req.set_extend_input_len.side_effect = lambda size: setattr(
            req, "extend_input_len", size
        )
        return req

    def create_adder(self, running_batch, **kwargs):
        defaults = dict(
            page_size=1,
            tree_cache=self.mock_tree_cache,
            token_to_kv_pool_allocator=self.mock_token_allocator,
            running_batch=running_batch,
            new_token_ratio=1.0,
            rem_input_tokens=10000,
            rem_chunk_tokens=None,
            mixed_with_decode_tokens=0,
            priority_scheduling_preemption_threshold=0,
        )
        defaults.update(kwargs)
        return PrefillAdder(**defaults)

    def test_preempt_success_high_priority_values_first(self):
        params = [
            ("run1", 0, 50),
            ("run2", 1, 75),
            ("run3", 2, 100),
        ]
        running_reqs = [
            self.create_mock_req(rid, priority, max_new_tokens)
            for rid, priority, max_new_tokens in params
        ]
        mock_server_args = self.create_server_args(
            schedule_low_priority_values_first=False
        )
        running_batch = self.create_running_batch(running_reqs)
        adder = self.create_adder(running_batch)

        self.assertEqual(adder.rem_total_token_offset, 225)

        self.mock_token_allocator.full_available_size.return_value = (
            225  # full occupation of GRam
        )
        self.mock_token_allocator.available_size.return_value = 225

        new_req = self.create_mock_req("new1", priority=1, max_new_tokens=49)

        success = adder.preempt_to_schedule(new_req, mock_server_args)

        self.assertTrue(success)
        self.assertIn(running_reqs[0], adder.preempt_list)
        self.assertEqual(adder.rem_total_token_offset, 175)  # 50 + 75 + 100 - 50 = 175
        running_batch.release_req.assert_called_once()

    def test_preempt_success_low_priority_values_first(self):
        params = [
            ("run1", 0, 50),
            ("run2", 1, 75),
            ("run3", 2, 100),
        ]
        running_reqs = [
            self.create_mock_req(rid, priority, max_new_tokens)
            for rid, priority, max_new_tokens in params
        ]
        mock_server_args = self.create_server_args(
            schedule_low_priority_values_first=True
        )
        running_batch = self.create_running_batch(running_reqs)
        adder = self.create_adder(running_batch)

        self.assertEqual(adder.rem_total_token_offset, 225)

        self.mock_token_allocator.full_available_size.return_value = (
            225  # full occupation of GRam
        )
        self.mock_token_allocator.available_size.return_value = 225

        new_req = self.create_mock_req("new1", priority=1, max_new_tokens=49)

        success = adder.preempt_to_schedule(new_req, mock_server_args)

        self.assertTrue(success)
        self.assertIn(running_reqs[2], adder.preempt_list)
        self.assertEqual(adder.rem_total_token_offset, 125)  # 50 + 75 + 100 - 100 = 125
        running_batch.release_req.assert_called_once()

    def test_preempt_fail_low_priority_values_first(self):
        params = [
            ("run1", 0, 50),
            ("run2", 1, 75),
            ("run3", 2, 100),
        ]
        running_reqs = [
            self.create_mock_req(rid, priority, max_new_tokens)
            for rid, priority, max_new_tokens in params
        ]
        mock_server_args = self.create_server_args(
            schedule_low_priority_values_first=True
        )
        running_batch = self.create_running_batch(running_reqs)
        adder = self.create_adder(running_batch)

        self.assertEqual(adder.rem_total_token_offset, 225)

        self.mock_token_allocator.full_available_size.return_value = (
            225  # full occupation of GRam
        )
        self.mock_token_allocator.available_size.return_value = 225

        new_req_fail_by_priority_check = self.create_mock_req(
            "new1", priority=2, max_new_tokens=49
        )

        success_by_priority_check = adder.preempt_to_schedule(
            new_req_fail_by_priority_check, mock_server_args
        )
        self.assertFalse(success_by_priority_check)

        new_req_fail_by_priority_check = self.create_mock_req(
            "new2", priority=1, max_new_tokens=110
        )
        success_by_capacity_check = adder.preempt_to_schedule(
            new_req_fail_by_priority_check, mock_server_args
        )
        self.assertFalse(success_by_capacity_check)

    def test_preempt_fail_high_priority_values_first(self):
        params = [
            ("run1", 0, 50),
            ("run2", 1, 75),
            ("run3", 2, 100),
        ]
        running_reqs = [
            self.create_mock_req(rid, priority, max_new_tokens)
            for rid, priority, max_new_tokens in params
        ]
        mock_server_args = self.create_server_args(
            schedule_low_priority_values_first=False
        )
        running_batch = self.create_running_batch(running_reqs)
        adder = self.create_adder(running_batch)

        self.assertEqual(adder.rem_total_token_offset, 225)

        self.mock_token_allocator.full_available_size.return_value = (
            225  # full occupation of GRam
        )
        self.mock_token_allocator.available_size.return_value = 225

        new_req_fail_by_priority_check = self.create_mock_req(
            "new1", priority=0, max_new_tokens=49
        )

        success_by_priority_check = adder.preempt_to_schedule(
            new_req_fail_by_priority_check, mock_server_args
        )
        self.assertFalse(success_by_priority_check)

        new_req_fail_by_priority_check = self.create_mock_req(
            "new2", priority=-1, max_new_tokens=110
        )
        success_by_capacity_check = adder.preempt_to_schedule(
            new_req_fail_by_priority_check, mock_server_args
        )
        self.assertFalse(success_by_capacity_check)

    def test_preempt_skip_already_preempted_request(self):
        params = [
            ("req_prio_0", 0, 50),
            ("req_prio_1", 1, 75),
            ("req_prio_2", 2, 100),
        ]
        running_reqs = [
            self.create_mock_req(rid, priority, max_new_tokens)
            for rid, priority, max_new_tokens in params
        ]
        mock_server_args = self.create_server_args(
            schedule_low_priority_values_first=False
        )
        running_batch = self.create_running_batch(running_reqs)
        adder = self.create_adder(running_batch)

        self.assertEqual(adder.rem_total_token_offset, 225)

        self.mock_token_allocator.full_available_size.return_value = 225
        self.mock_token_allocator.available_size.return_value = 225

        # New request preempts req_prio_0
        first_req = self.create_mock_req(
            "new_req_prio_1", priority=1, max_new_tokens=49
        )
        first_success = adder.preempt_to_schedule(first_req, mock_server_args)
        self.assertTrue(first_success)
        self.assertIn(running_reqs[0], adder.preempt_list)
        self.assertEqual(adder.rem_total_token_offset, 175)
        running_batch.release_req.assert_called_once()

        # Second call needs more tokens than currently free, so it would need to
        # preempt req_prio_0 again if already-preempted requests were not filtered out.
        second_req = self.create_mock_req(
            "second_new_req_prio_1", priority=1, max_new_tokens=76
        )
        second_success = adder.preempt_to_schedule(second_req, mock_server_args)

        self.assertFalse(second_success)
        self.assertEqual(adder.rem_total_token_offset, 175)
        self.assertEqual(adder.preempt_list.count(running_reqs[0]), 1)
        running_batch.release_req.assert_called_once()

    def test_preempt_success_low_priority_values_first_exact_once(self):
        params = [
            ("run1", 0, 50),
            ("run2", 1, 75),
            ("run3", 2, 100),
            ("run4", 2, 125),
            ("run4", 2, 125),
        ]
        running_reqs = [
            self.create_mock_req(rid, priority, max_new_tokens)
            for rid, priority, max_new_tokens in params
        ]
        mock_server_args = self.create_server_args(
            schedule_low_priority_values_first=True
        )
        running_batch = self.create_running_batch(running_reqs)
        adder = self.create_adder(running_batch)

        self.assertEqual(adder.rem_total_token_offset, 475)

        self.mock_token_allocator.full_available_size.return_value = (
            475  # full occupation of GRam
        )
        self.mock_token_allocator.available_size.return_value = 475

        new_req = self.create_mock_req("new1", priority=1, max_new_tokens=75)

        success = adder.preempt_to_schedule(new_req, mock_server_args)
        self.assertTrue(success)
        self.assertIn(running_reqs[2], adder.preempt_list)
        self.assertEqual(
            adder.rem_total_token_offset, 375
        )  # 50 + 75 + 100 + 125 + 125 - 100 = 375
        running_batch.release_req.assert_called_once()

    def test_preempt_success_low_priority_values_first_exact_twice(self):
        params = [
            ("run1", 0, 50),
            ("run2", 1, 75),
            ("run3", 2, 100),
            ("run4", 2, 125),
            ("run4", 2, 125),
        ]
        running_reqs = [
            self.create_mock_req(rid, priority, max_new_tokens)
            for rid, priority, max_new_tokens in params
        ]
        mock_server_args = self.create_server_args(
            schedule_low_priority_values_first=True
        )
        running_batch = self.create_running_batch(running_reqs)
        adder = self.create_adder(running_batch)

        self.assertEqual(adder.rem_total_token_offset, 475)

        self.mock_token_allocator.full_available_size.return_value = (
            475  # full occupation of GRam
        )
        self.mock_token_allocator.available_size.return_value = 475

        new_req = self.create_mock_req("new1", priority=1, max_new_tokens=200)

        success = adder.preempt_to_schedule(new_req, mock_server_args)
        self.assertTrue(success)
        self.assertIn(running_reqs[2], adder.preempt_list)
        self.assertIn(running_reqs[3], adder.preempt_list)
        self.assertEqual(
            adder.rem_total_token_offset, 250
        )  # 50 + 75 + 100 + 125 + 125 - 100 - 125 = 250
        self.assertEqual(running_batch.release_req.call_count, 2)

    def test_mixed_chunk_prefill_budgets(self):
        self.mock_token_allocator.available_size.return_value = 1000

        decode_reqs = [
            self.create_mock_req(f"decode_{i}", priority=0, max_new_tokens=50)
            for i in range(8)
        ]
        running_batch = self.create_running_batch(decode_reqs)

        adder = self.create_adder(
            running_batch,
            rem_input_tokens=200,
            rem_chunk_tokens=64,
            mixed_with_decode_tokens=len(decode_reqs),
        )

        self.assertEqual(adder.rem_input_tokens, 192)  # 200 - 8
        self.assertEqual(adder.rem_chunk_tokens, 56)  # 64 - 8
        self.assertEqual(adder.rem_total_token_offset, 408)  # 8 + 8 * 50
        self.assertEqual(adder.cur_rem_token_offset, 8)
        self.assertEqual(adder.budget_state(), AddReqResult.CONTINUE)

        # Add a prefill that exactly consumes the chunk budget
        req1 = self.create_mock_req("req1", priority=0, max_new_tokens=64)
        req1.extend_input_len = 56
        req1.host_hit_length = 0
        req1.prefix_indices = []
        req1.fill_ids = list(range(56))
        req1.last_node = MagicMock()
        req1.sampling_params.ignore_eos = False

        result1 = adder.add_one_req(req1, truncation_align_size=None)

        self.assertEqual(len(adder.can_run_list), 1)
        self.assertEqual(adder.rem_chunk_tokens, 0)  # 56 - 56
        self.assertEqual(adder.rem_input_tokens, 136)  # 192 - 56
        self.assertEqual(result1, AddReqResult.OTHER)

        # 3 decode requests finished
        remaining_decode_reqs = decode_reqs[3:]
        running_batch2 = self.create_running_batch(remaining_decode_reqs)

        adder2 = self.create_adder(
            running_batch2,
            rem_input_tokens=200,
            rem_chunk_tokens=64,
            mixed_with_decode_tokens=len(remaining_decode_reqs),
        )

        self.assertEqual(adder2.rem_input_tokens, 195)  # 200 - 5
        self.assertEqual(adder2.rem_chunk_tokens, 59)  # 64 - 5
        self.assertEqual(adder2.rem_total_token_offset, 255)  # 5 + 5 * 50
        self.assertEqual(adder2.budget_state(), AddReqResult.CONTINUE)

        # Same prefill no longer exhausts the chunk budget
        req2 = self.create_mock_req("req2", priority=0, max_new_tokens=64)
        req2.extend_input_len = 56
        req2.host_hit_length = 0
        req2.prefix_indices = []
        req2.fill_ids = list(range(56))
        req2.last_node = MagicMock()
        req2.sampling_params.ignore_eos = False

        result2 = adder2.add_one_req(req2, truncation_align_size=None)

        self.assertEqual(len(adder2.can_run_list), 1)
        self.assertEqual(adder2.rem_chunk_tokens, 3)  # 59 - 56 = 3 remaining
        self.assertEqual(result2, AddReqResult.CONTINUE)

        # Fit last small prefill request
        req3 = self.create_mock_req("req3", priority=0, max_new_tokens=16)
        req3.extend_input_len = 3
        req3.host_hit_length = 0
        req3.prefix_indices = []
        req3.fill_ids = list(range(3))
        req3.last_node = MagicMock()
        req3.sampling_params.ignore_eos = False

        result3 = adder2.add_one_req(req3, truncation_align_size=None)

        self.assertEqual(len(adder2.can_run_list), 2)
        self.assertEqual(adder2.rem_chunk_tokens, 0)  # 3 - 3 = 0
        self.assertEqual(result3, AddReqResult.OTHER)

    def test_atomic_range_moves_seam_to_block_start(self):
        req = SimpleNamespace(prefill_atomic_ranges=[[100, 300]])
        self.assertEqual(
            PrefillAdder._align_chunk_to_atomic_ranges(req, 0, 200, 256), 100
        )

    def test_atomic_range_includes_whole_block_from_its_start(self):
        req = SimpleNamespace(prefill_atomic_ranges=[[100, 300]])
        self.assertEqual(
            PrefillAdder._align_chunk_to_atomic_ranges(req, 100, 128, 256), 200
        )

    def test_atomic_range_rejects_already_split_prefix(self):
        req = SimpleNamespace(prefill_atomic_ranges=[[100, 300]])
        self.assertEqual(
            PrefillAdder._align_chunk_to_atomic_ranges(req, 200, 100, 256), 0
        )

    def test_atomic_range_rejects_overlapping_metadata(self):
        req = SimpleNamespace(prefill_atomic_ranges=[[100, 300], [200, 400]])
        with self.assertRaisesRegex(ValueError, "overlapping or unsorted"):
            PrefillAdder._align_chunk_to_atomic_ranges(req, 0, 64, 256)

    def test_atomic_range_rejects_block_larger_than_available_budget(self):
        req = SimpleNamespace(prefill_atomic_ranges=[[100, 400]])
        self.assertEqual(
            PrefillAdder._align_chunk_to_atomic_ranges(req, 100, 128, 256), 0
        )

    def test_existing_atomic_chunk_blocks_a_second_chunk_owner(self):
        self.mock_token_allocator.available_size.return_value = 1000
        old_req = self.create_prefill_req(
            "old", input_len=12, atomic_ranges=[[0, 5], [6, 12]]
        )
        adder = self.create_adder(
            self.create_running_batch(),
            rem_input_tokens=1000,
            rem_chunk_tokens=8,
            existing_chunked_req=old_req,
        )

        adder.add_chunked_req()
        self.assertEqual(old_req.extend_input_len, 6)
        self.assertEqual(adder.rem_chunk_tokens, 2)

        new_req = self.create_prefill_req("new", input_len=5)
        result = adder.add_one_req(new_req, truncation_align_size=None)

        self.assertEqual(result, AddReqResult.OTHER)
        self.assertEqual(adder.can_run_list, [old_req])
        self.assertIs(adder.chunked_req, old_req)
        self.assertEqual(new_req.extend_input_len, 5)

    def test_same_batch_cannot_create_two_chunk_owners(self):
        self.mock_token_allocator.available_size.return_value = 1000
        adder = self.create_adder(
            self.create_running_batch(), rem_input_tokens=1000, rem_chunk_tokens=8
        )
        first_req = self.create_prefill_req(
            "first", input_len=12, atomic_ranges=[[0, 5], [6, 12]]
        )
        second_req = self.create_prefill_req("second", input_len=5)

        first_result = adder.add_one_req(first_req, truncation_align_size=None)
        second_result = adder.add_one_req(second_req, truncation_align_size=None)

        self.assertEqual(first_result, AddReqResult.CONTINUE)
        self.assertEqual(second_result, AddReqResult.OTHER)
        self.assertEqual(adder.can_run_list, [first_req])
        self.assertIs(adder.chunked_req, first_req)
        self.assertEqual(second_req.extend_input_len, 5)

    def test_group_admission_rejects_partial_chunk_without_committing_locks(self):
        self.mock_token_allocator.available_size.return_value = 1000
        adder = self.create_adder(
            self.create_running_batch(), rem_input_tokens=1000, rem_chunk_tokens=8
        )
        siblings = [
            self.create_prefill_req("cfg-cond", input_len=5),
            self.create_prefill_req("cfg-uncond", input_len=5),
        ]

        with adder.group_admission(siblings) as group_fits:
            self.assertFalse(group_fits)

        self.assertEqual(adder.can_run_list, [])
        self.assertIsNone(adder.chunked_req)
        self.assertEqual(adder.rem_chunk_tokens, 8)
        self.assertEqual(adder.log_input_tokens, 0)
        self.assertEqual(self.mock_tree_cache.inc_lock_ref.call_count, 2)
        self.assertEqual(self.mock_tree_cache.dec_lock_ref.call_count, 2)

    def test_group_admission_holds_reservation_until_all_siblings_commit(self):
        self.mock_token_allocator.available_size.return_value = 1000
        adder = self.create_adder(
            self.create_running_batch(), rem_input_tokens=1000, rem_chunk_tokens=8
        )
        siblings = [
            self.create_prefill_req("cfg-cond", input_len=4),
            self.create_prefill_req("cfg-uncond", input_len=4),
        ]

        with adder.group_admission(siblings) as group_fits:
            self.assertTrue(group_fits)
            results = [
                adder.add_one_req(req, truncation_align_size=None)
                for req in siblings
            ]

        self.assertEqual(adder.can_run_list, siblings)
        self.assertEqual(results, [AddReqResult.CONTINUE, AddReqResult.OTHER])
        self.assertIsNone(adder.chunked_req)
        self.assertEqual(adder.rem_chunk_tokens, 0)
        # Two permanent request locks remain; all temporary reservation/add
        # locks have been released.
        self.assertEqual(
            self.mock_tree_cache.inc_lock_ref.call_count
            - self.mock_tree_cache.dec_lock_ref.call_count,
            2,
        )

    def test_existing_chunk_owner_allows_complete_prefill(self):
        self.mock_token_allocator.available_size.return_value = 1000
        old_req = self.create_prefill_req(
            "old", input_len=12, atomic_ranges=[[0, 5], [6, 12]]
        )
        adder = self.create_adder(
            self.create_running_batch(),
            rem_input_tokens=1000,
            rem_chunk_tokens=8,
            existing_chunked_req=old_req,
        )
        adder.add_chunked_req()

        short_req = self.create_prefill_req("short", input_len=2)
        result = adder.add_one_req(short_req, truncation_align_size=None)

        self.assertEqual(result, AddReqResult.OTHER)
        self.assertEqual(adder.can_run_list, [old_req, short_req])
        self.assertIs(adder.chunked_req, old_req)
        self.assertEqual(short_req.extend_input_len, 2)

    def test_completed_owner_can_transfer_to_new_chunked_request(self):
        self.mock_token_allocator.available_size.return_value = 1000
        old_req = self.create_prefill_req("old", input_len=6)
        adder = self.create_adder(
            self.create_running_batch(),
            rem_input_tokens=1000,
            rem_chunk_tokens=8,
            existing_chunked_req=old_req,
        )

        adder.add_chunked_req()
        self.assertIsNone(adder.chunked_req)
        self.assertEqual(adder.rem_chunk_tokens, 2)

        new_req = self.create_prefill_req("new", input_len=5)
        result = adder.add_one_req(new_req, truncation_align_size=None)

        self.assertEqual(result, AddReqResult.OTHER)
        self.assertEqual(adder.can_run_list, [old_req, new_req])
        self.assertIs(adder.chunked_req, new_req)
        self.assertEqual(new_req.extend_input_len, 2)

    def test_ignore_eos_respects_existing_chunk_owner(self):
        self.mock_token_allocator.available_size.return_value = 1000
        self.mock_tree_cache.disable = True
        old_req = self.create_prefill_req(
            "old", input_len=12, atomic_ranges=[[0, 5], [6, 12]]
        )
        adder = self.create_adder(
            self.create_running_batch(),
            rem_input_tokens=1000,
            rem_chunk_tokens=8,
            existing_chunked_req=old_req,
        )
        adder.add_chunked_req()

        new_req = self.create_prefill_req("new", input_len=5)
        new_req.sampling_params.ignore_eos = True
        result = adder.add_one_req(new_req, truncation_align_size=None)

        self.assertEqual(result, AddReqResult.OTHER)
        self.assertEqual(adder.can_run_list, [old_req])
        self.assertIs(adder.chunked_req, old_req)
        self.assertEqual(new_req.extend_input_len, 5)

    def test_ignore_eos_owner_uses_page_aligned_chunk_budget(self):
        self.mock_token_allocator.available_size.return_value = 1000
        self.mock_tree_cache.disable = True
        old_req = self.create_prefill_req("old", input_len=12)
        adder = self.create_adder(
            self.create_running_batch(),
            page_size=64,
            rem_input_tokens=1000,
            rem_chunk_tokens=3,
            existing_chunked_req=old_req,
        )

        short_req = self.create_prefill_req("short", input_len=3)
        short_req.sampling_params.ignore_eos = True
        result = adder.add_one_req(short_req, truncation_align_size=None)

        self.assertEqual(result, AddReqResult.OTHER)
        self.assertEqual(adder.can_run_list, [])
        self.assertIs(adder.chunked_req, old_req)
        self.assertEqual(adder.rem_chunk_tokens, 3)
        self.assertEqual(adder.log_input_tokens, 0)

    def test_chunk_owner_preserves_no_token_result_priority(self):
        self.mock_token_allocator.available_size.return_value = 10
        old_req = self.create_prefill_req("old", input_len=12)
        adder = self.create_adder(
            self.create_running_batch(),
            rem_input_tokens=1000,
            rem_chunk_tokens=2,
            existing_chunked_req=old_req,
        )

        new_req = self.create_prefill_req("new", input_len=5)
        result = adder.add_one_req(new_req, truncation_align_size=None)

        self.assertEqual(result, AddReqResult.NO_TOKEN)
        self.mock_tree_cache.inc_lock_ref.assert_not_called()
        self.assertIs(adder.chunked_req, old_req)

    def test_hunyuan_atomic_ranges_keep_a_single_chunk_owner(self):
        self.mock_token_allocator.available_size.return_value = 300000
        old_req = self.create_prefill_req("0094", input_len=15189)
        old_req.prefix_indices = list(range(1216))
        old_req.fill_ids = list(range(16405))
        old_req.prefill_atomic_ranges = [
            [1230, 6207],
            [6211, 11188],
            [11192, 16313],
        ]
        adder = self.create_adder(
            self.create_running_batch(),
            page_size=64,
            rem_input_tokens=300000,
            rem_chunk_tokens=8192,
            existing_chunked_req=old_req,
        )

        adder.add_chunked_req()
        self.assertEqual(old_req.extend_input_len, 4995)
        self.assertEqual(adder.rem_chunk_tokens, 3136)

        new_req = self.create_prefill_req(
            "0085",
            input_len=20195,
            atomic_ranges=[[1230, 6095], [6099, 10724], [10728, 15593]],
        )
        result = adder.add_one_req(new_req, truncation_align_size=None)

        self.assertEqual(result, AddReqResult.OTHER)
        self.assertEqual(adder.can_run_list, [old_req])
        self.assertIs(adder.chunked_req, old_req)
        self.assertEqual(new_req.extend_input_len, 20195)

    def test_chunk_owner_rejects_host_load_before_resource_mutation(self):
        self.mock_token_allocator.available_size.return_value = 1000
        old_req = self.create_prefill_req("old", input_len=12)
        adder = self.create_adder(
            self.create_running_batch(),
            rem_input_tokens=1000,
            rem_chunk_tokens=8,
            existing_chunked_req=old_req,
        )
        new_req = self.create_prefill_req("new", input_len=16)
        new_req.host_hit_length = 4

        result = adder.add_one_req(new_req, truncation_align_size=None)

        self.assertEqual(result, AddReqResult.OTHER)
        self.mock_tree_cache.init_load_back.assert_not_called()
        self.mock_tree_cache.inc_lock_ref.assert_not_called()
        self.assertEqual(new_req.extend_input_len, 16)
        self.assertEqual(new_req.prefix_indices, [])
        self.assertEqual(adder.rem_chunk_tokens, 8)
        self.assertIs(adder.chunked_req, old_req)

    def test_chunk_owner_rechecks_after_host_load_failure(self):
        self.mock_token_allocator.available_size.return_value = 1000
        old_req = self.create_prefill_req("old", input_len=12)
        adder = self.create_adder(
            self.create_running_batch(),
            rem_input_tokens=1000,
            rem_chunk_tokens=8,
            existing_chunked_req=old_req,
        )
        new_req = self.create_prefill_req("new", input_len=12)
        new_req.host_hit_length = 5
        new_req.prefix_indices = torch.empty(0, dtype=torch.int64)
        new_req.last_host_node = MagicMock()
        new_req.cache_protected_len = 0
        fallback_node = MagicMock()
        self.mock_tree_cache.init_load_back.return_value = (
            torch.empty(0, dtype=torch.int64),
            fallback_node,
        )

        result = adder.add_one_req(new_req, truncation_align_size=None)

        self.assertEqual(result, AddReqResult.OTHER)
        self.mock_tree_cache.init_load_back.assert_called_once()
        self.assertEqual(new_req.extend_input_len, 12)
        self.assertEqual(len(new_req.prefix_indices), 0)
        self.assertEqual(adder.can_run_list, [])
        self.assertEqual(adder.rem_chunk_tokens, 8)
        self.assertIs(adder.chunked_req, old_req)

    def test_chunk_owner_allows_prefill_after_successful_host_load(self):
        self.mock_token_allocator.available_size.return_value = 1000
        old_req = self.create_prefill_req("old", input_len=12)
        adder = self.create_adder(
            self.create_running_batch(),
            rem_input_tokens=1000,
            rem_chunk_tokens=8,
            existing_chunked_req=old_req,
        )
        new_req = self.create_prefill_req("new", input_len=12)
        new_req.host_hit_length = 5
        new_req.prefix_indices = torch.empty(0, dtype=torch.int64)
        new_req.last_host_node = MagicMock()
        new_req.cache_protected_len = 0
        loaded_node = MagicMock()
        self.mock_tree_cache.init_load_back.return_value = (
            torch.arange(5, dtype=torch.int64),
            loaded_node,
        )

        result = adder.add_one_req(new_req, truncation_align_size=None)

        self.assertEqual(result, AddReqResult.CONTINUE)
        self.assertEqual(new_req.extend_input_len, 7)
        self.assertEqual(len(new_req.prefix_indices), 5)
        self.assertEqual(adder.can_run_list, [new_req])
        self.assertEqual(adder.rem_chunk_tokens, 1)
        self.assertIs(adder.chunked_req, old_req)


if __name__ == "__main__":
    unittest.main()
