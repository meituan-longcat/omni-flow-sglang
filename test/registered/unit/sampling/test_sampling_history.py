"""Real CPU penalty state for prior generated tokens across scheduler requests."""

from dataclasses import dataclass
from types import SimpleNamespace

import msgspec
import pytest
import torch

from sglang.srt.sampling.penaltylib.frequency_penalty import BatchedFrequencyPenalizer
from sglang.srt.sampling.penaltylib.min_new_tokens import BatchedMinNewTokensPenalizer
from sglang.srt.sampling.penaltylib.orchestrator import BatchedPenalizerOrchestrator
from sglang.srt.sampling.penaltylib.presence_penalty import BatchedPresencePenalizer
from sglang.srt.sampling.penaltylib.repetition_penalty import BatchedRepetitionPenalizer
from sglang.srt.sampling.sampling_params import (
    MAX_SAMPLING_HISTORY_TOKENS,
    SAMPLING_HISTORY_KEY,
    SamplingParams,
)

VOCAB = 16
PENALTIES = {BatchedFrequencyPenalizer, BatchedPresencePenalizer, BatchedRepetitionPenalizer}


@dataclass
class Batch:
    reqs: list
    device: str = "cpu"


def req(history=None, **options):
    origin = [0, 0, 0] + ([] if history is None else history)
    params = SamplingParams(
        custom_params=None if history is None else {
            SAMPLING_HISTORY_KEY: {"start": 3, "end": len(origin)}
        },
        **options,
    )
    params.verify(VOCAB)
    return SimpleNamespace(
        sampling_params=params,
        origin_input_ids=origin,
        origin_input_ids_unpadded=origin,
        input_embeds=None,
        output_ids=[],
        eos_token_ids={15},
        tokenizer=SimpleNamespace(eos_token_id=15, additional_stop_token_ids=None),
    )


def owner(requests, penalties=PENALTIES):
    batch = Batch(requests)
    return batch, BatchedPenalizerOrchestrator(VOCAB, batch, penalties)


def logits(orch):
    result = torch.arange(-8, 8, dtype=torch.float32).repeat(len(orch.reqs()), 1)
    orch.apply(result)
    return result


@pytest.mark.parametrize("penalty,options", [
    (BatchedRepetitionPenalizer, {"repetition_penalty": 1.5}),
    (BatchedPresencePenalizer, {"presence_penalty": 0.5}),
    (BatchedFrequencyPenalizer, {"frequency_penalty": 0.25}),
])
def test_seed_matches_real_prior_output_and_prepare_is_idempotent(penalty, options):
    _, seeded = owner([req([2, 2, 9], **options)], {penalty})
    # Keep real ScheduleBatch owners alive: orchestrator uses a weak reference.
    batch = seeded.batch
    plain_batch, plain = owner([req(**options)], {penalty})
    for token in [2, 2, 9]:
        plain.cumulate_output_tokens(torch.tensor([token]))
    torch.testing.assert_close(logits(seeded), logits(plain), rtol=0, atol=0)
    before = logits(seeded)
    seeded.penalizers[penalty].prepare()
    seeded.penalizers[penalty].prepare_if_required()
    torch.testing.assert_close(logits(seeded), before, rtol=0, atol=0)
    seeded.cumulate_output_tokens(torch.tensor([9]))
    plain.cumulate_output_tokens(torch.tensor([9]))
    torch.testing.assert_close(logits(seeded), logits(plain), rtol=0, atol=0)
    assert batch.reqs[0].origin_input_ids == [0, 0, 0, 2, 2, 9]
    assert batch.reqs[0].output_ids == []


def test_ragged_duplicate_counts_and_empty_prefix_do_not_penalize_padding():
    options = dict(repetition_penalty=2, presence_penalty=0.5, frequency_penalty=0.25)
    batch, orch = owner([req([2, 2, 9], **options), req([], **options), req([8], **options)])
    frequency = orch.penalizers[BatchedFrequencyPenalizer].cumulated_frequency_penalties
    assert frequency[0, 2] == 0.5 and frequency[0, 9] == 0.25
    assert frequency[1].count_nonzero() == 0
    assert frequency[2, 8] == 0.25
    assert torch.all(frequency[:, 0] == 0)
    repetition = orch.penalizers[BatchedRepetitionPenalizer].cumulated_repetition_penalties
    assert repetition[0, 2] == 2 and repetition[0, 9] == 2
    assert torch.all(repetition[1] == 1)
    # Signed repetition semantics must still multiply negative and divide positive logits.
    result = torch.arange(-8, 8, dtype=torch.float32).repeat(3, 1)
    orch.penalizers[BatchedRepetitionPenalizer].apply(result)
    assert result[0, 2] == -12
    assert result[0, 9] == 0.5


def test_filter_merge_and_lazy_prepare_preserve_each_row_once():
    active = dict(repetition_penalty=2, presence_penalty=0.5, frequency_penalty=0.25)
    left_batch, left = owner([req([2, 2], **active), req([3], **active)])
    right_batch, right = owner([req([4, 4, 4], **active), req([], **active)])
    left_batch.reqs = [left_batch.reqs[1]]
    left.filter(torch.tensor([1]))
    left.merge(right)  # Contract: merge penalty state before updating reqs.
    left_batch.reqs.extend(right_batch.reqs)
    expected_batch, expected = owner([req([3], **active), req([4, 4, 4], **active), req([], **active)])
    torch.testing.assert_close(logits(left), logits(expected), rtol=0, atol=0)
    left.cumulate_output_tokens(torch.tensor([3, 4, 5]))
    expected.cumulate_output_tokens(torch.tensor([3, 4, 5]))
    torch.testing.assert_close(logits(left), logits(expected), rtol=0, atol=0)
    # An inactive original batch gets prepared only when merged with an active one.
    idle_batch, idle = owner([req([6, 6])])
    idle.merge(left)
    idle_batch.reqs.extend(left_batch.reqs)
    assert idle.penalizers[BatchedFrequencyPenalizer].cumulated_frequency_penalties[0].count_nonzero() == 0
    torch.testing.assert_close(logits(idle)[1:], logits(left), rtol=0, atol=0)


def test_history_does_not_seed_min_new_stop_or_generation_budget():
    request = req([15] * 10, min_new_tokens=2, max_new_tokens=3, stop_token_ids=[14])
    batch, orch = owner([request], PENALTIES | {BatchedMinNewTokensPenalizer})
    pen = orch.penalizers[BatchedMinNewTokensPenalizer]
    assert pen.len_output_tokens.item() == 0
    assert torch.isneginf(logits(orch)[0, 14:]).all()
    orch.cumulate_output_tokens(torch.tensor([1]))
    assert pen.len_output_tokens.item() == 1
    orch.cumulate_output_tokens(torch.tensor([1]))
    assert pen.len_output_tokens.item() == 2
    assert torch.isfinite(logits(orch)).all()
    assert request.sampling_params.max_new_tokens == 3
    assert request.sampling_params.stop_token_ids == {14}
    assert request.output_ids == []


@pytest.mark.parametrize("bad", [
    None, True, 1, "2", {}, (1,), [1, 2],
    {"start": 0}, {"start": 0, "end": 1, "other": 0},
    {"start": False, "end": 1}, {"start": 0, "end": True},
    {"start": -1, "end": 1}, {"start": 2, "end": 1},
    {"start": 0.0, "end": 1}, {"start": 0, "end": 2**64},
])
def test_invalid_seed_rejected_even_with_all_penalties_disabled(bad):
    params = SamplingParams(custom_params={SAMPLING_HISTORY_KEY: bad})
    with pytest.raises(ValueError, match=SAMPLING_HISTORY_KEY):
        params.verify(VOCAB)
    batch = Batch([SimpleNamespace(sampling_params=params)])
    with pytest.raises(ValueError, match=SAMPLING_HISTORY_KEY):
        BatchedPenalizerOrchestrator(VOCAB, batch, set())


@pytest.mark.parametrize("tokens,start,end", [
    ([1], 0, 2), ([1], 2, 2), ([-1], 0, 1),
    ([16], 0, 1), ([True], 0, 1), ([1.0], 0, 1),
])
def test_origin_bounds_and_output_vocabulary_rejected_without_active_penalties(tokens, start, end):
    request = req()
    request.sampling_params.custom_params = {SAMPLING_HISTORY_KEY: {"start": start, "end": end}}
    request.sampling_params.verify(VOCAB)  # No Req exists yet; domain validation is later.
    request.origin_input_ids = request.origin_input_ids_unpadded = tokens
    batch = Batch([request])
    with pytest.raises(ValueError, match=SAMPLING_HISTORY_KEY):
        BatchedPenalizerOrchestrator(VOCAB, batch, set())


@pytest.mark.parametrize("transform", ["padding", "truncation", "input_embeds"])
def test_canonical_input_transform_rejected_only_for_explicit_range(transform):
    request = req([2, 2], frequency_penalty=0.25)
    if transform == "padding":
        request.origin_input_ids = [0, 0, 0, 99, 2, 2]
    elif transform == "truncation":
        request.origin_input_ids = request.origin_input_ids[:-1]
    else:
        request.input_embeds = [[1.0]]
    batch = Batch([request])
    with pytest.raises(ValueError, match="sampling history range"):
        BatchedPenalizerOrchestrator(VOCAB, batch, PENALTIES)
    request.sampling_params.custom_params = None
    ordinary = BatchedPenalizerOrchestrator(VOCAB, batch, PENALTIES)
    assert ordinary.is_required


def test_only_selected_generated_domain_is_validated_and_boundary_empty_range_valid():
    request = req([2], frequency_penalty=0.25)
    request.origin_input_ids = request.origin_input_ids_unpadded = [999, -1, 999, 2]
    batch = Batch([request])
    orch = BatchedPenalizerOrchestrator(VOCAB, batch, PENALTIES)
    assert orch.penalizers[BatchedFrequencyPenalizer].cumulated_frequency_penalties[0, 2] == .25
    request.sampling_params.custom_params = {SAMPLING_HISTORY_KEY: {"start": 4, "end": 4}}
    empty = BatchedPenalizerOrchestrator(VOCAB, batch, PENALTIES)
    assert empty.penalizers[BatchedFrequencyPenalizer].cumulated_frequency_penalties.count_nonzero() == 0


def test_transport_capacity_and_wire_roundtrip_do_not_change_sampling_schema():
    assert SamplingParams.sampling_history_version == 2
    assert "sampling_history_version" not in SamplingParams.__struct_fields__
    params = SamplingParams(custom_params={SAMPLING_HISTORY_KEY: {"start": 7, "end": 10}})
    decoded = msgspec.msgpack.decode(msgspec.msgpack.encode(params), type=SamplingParams)
    decoded.verify(VOCAB)
    assert decoded.custom_params[SAMPLING_HISTORY_KEY] == {"start": 7, "end": 10}
    params.custom_params[SAMPLING_HISTORY_KEY] = {"start": 0, "end": MAX_SAMPLING_HISTORY_TOKENS + 1}
    with pytest.raises(ValueError, match=SAMPLING_HISTORY_KEY):
        params.verify(VOCAB)


def test_missing_and_empty_prefix_are_identical_and_unknown_custom_key_preserved():
    options = dict(repetition_penalty=1.5, presence_penalty=-0.5, frequency_penalty=-0.25)
    a_batch, a = owner([req(**options)])
    b_batch, b = owner([req([], **options)])
    torch.testing.assert_close(logits(a), logits(b), rtol=0, atol=0)
    a_batch.reqs[0].sampling_params.custom_params = {"caller_field": [3]}
    a_batch.reqs[0].sampling_params.verify(VOCAB)
    assert a_batch.reqs[0].sampling_params.custom_params == {"caller_field": [3]}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires real CUDA device")
def test_cuda_ragged_duplicate_seed_filter_merge_and_min_new():
    options = dict(repetition_penalty=1.5, presence_penalty=0.5, frequency_penalty=0.25,
                   min_new_tokens=2, max_new_tokens=4, stop_token_ids=[14])
    batch = Batch([req([2, 2, 9], **options), req([], **options)], device="cuda")
    orch = BatchedPenalizerOrchestrator(VOCAB, batch, PENALTIES | {BatchedMinNewTokensPenalizer})
    frequency = orch.penalizers[BatchedFrequencyPenalizer].cumulated_frequency_penalties
    assert frequency.device.type == "cuda" and frequency.dtype == torch.float32
    torch.testing.assert_close(frequency[:, [0, 2, 9]].cpu(), torch.tensor([[0., .5, .25], [0., 0., 0.]]), rtol=0, atol=0)
    for penalizer in orch.penalizers.values():
        penalizer.prepare()
        penalizer.prepare_if_required()
    assert frequency[0, 2].item() == 0.5
    batch.reqs = [batch.reqs[0]]
    orch.filter(torch.tensor([0], device="cuda"))
    other_batch = Batch([req([4, 4, 4], **options)], device="cuda")
    other = BatchedPenalizerOrchestrator(VOCAB, other_batch, PENALTIES | {BatchedMinNewTokensPenalizer})
    orch.merge(other)
    batch.reqs.extend(other_batch.reqs)
    freq = orch.penalizers[BatchedFrequencyPenalizer].cumulated_frequency_penalties
    torch.testing.assert_close(freq[:, [2, 4, 9]].cpu(), torch.tensor([[.5, 0., .25], [0., .75, 0.]]), rtol=0, atol=0)
    minimum = orch.penalizers[BatchedMinNewTokensPenalizer]
    assert minimum.len_output_tokens.sum().item() == 0
    initial = torch.ones((2, VOCAB), device="cuda")
    orch.apply(initial)
    assert torch.isneginf(initial[:, 14:]).all().item()
    for _ in range(2):
        orch.cumulate_output_tokens(torch.tensor([2, 4], device="cuda"))
    assert minimum.len_output_tokens.tolist() == [[2], [2]]
    final = torch.ones((2, VOCAB), device="cuda")
    orch.apply(final)
    assert torch.isfinite(final).all().item()
    assert freq[0, 2].item() == 1 and freq[1, 4].item() == 1.25
    torch.cuda.synchronize()
    orch.release()
    other.release()


def test_real_req_canonical_array_is_seeded_and_later_padding_rejected():
    from array import array

    from sglang.srt.managers.schedule_batch import Req

    ids = array("q", [0, 0, 2, 2, 9])
    params = SamplingParams(
        frequency_penalty=0.25,
        custom_params={SAMPLING_HISTORY_KEY: {"start": 2, "end": 5}},
    )
    params.verify(VOCAB)
    request = Req("history-range-fixture", "", ids, params, vocab_size=VOCAB)
    assert request.origin_input_ids_unpadded is ids
    batch = Batch([request])
    orch = BatchedPenalizerOrchestrator(VOCAB, batch, {BatchedFrequencyPenalizer})
    assert orch.penalizers[BatchedFrequencyPenalizer].cumulated_frequency_penalties[0, 2] == .5
    assert orch.penalizers[BatchedFrequencyPenalizer].cumulated_frequency_penalties[0, 9] == .25
    assert list(request.output_ids) == []
    request.origin_input_ids = array("q", [0, 0, 77, 2, 2, 9])
    with pytest.raises(ValueError, match="unchanged canonical origin IDs"):
        BatchedPenalizerOrchestrator(VOCAB, batch, {BatchedFrequencyPenalizer})


def test_explicit_range_requires_materialized_canonical_ids():
    request = req([])
    request.origin_input_ids = request.origin_input_ids_unpadded = None
    batch = Batch([request])
    with pytest.raises(ValueError, match="requires canonical origin IDs"):
        BatchedPenalizerOrchestrator(VOCAB, batch, set())
