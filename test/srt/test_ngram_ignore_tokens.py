import torch

from sglang.srt.layers.ngram_ignore import (
    compact_token_id_ranges,
    parse_ignore_token_ids,
    token_id_range_mask,
)


def test_parse_ignore_token_ids_supports_ranges_and_singletons():
    assert parse_ignore_token_ids("0:4,36:56,46,133:143") == (
        list(range(4)) + list(range(36, 56)) + list(range(133, 143))
    )


def test_ignored_tokens_use_word_embedding_only():
    input_ids = torch.tensor([46, 1101, 142])
    word = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    oe_mean = torch.tensor([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]])

    ranges = compact_token_id_ranges(parse_ignore_token_ids("0:4,36:56,133:143"))
    actual = torch.where(
        token_id_range_mask(input_ids, ranges).unsqueeze(-1), word, oe_mean
    )

    torch.testing.assert_close(
        actual,
        torch.tensor([[1.0, 2.0], [30.0, 40.0], [5.0, 6.0]]),
    )
