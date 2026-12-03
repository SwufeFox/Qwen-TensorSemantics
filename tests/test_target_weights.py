import pytest

from tensor_semantics.target_weights import answer_token_weights


def tokenizer_for(offsets):
    def encode(text, *, add_special_tokens, return_offsets_mapping):
        assert not add_special_tokens and return_offsets_mapping
        return {"input_ids": list(range(len(offsets))), "offset_mapping": offsets}

    return encode


@pytest.mark.parametrize("value", ["true", "null", "-2.5e1", '"quoted \\"answer\\""'])
def test_weights_exact_top_level_value(value):
    prefix = r'{"evidence":[{"answer":false},"an \"answer\" lookalike"],"status":"ok","answer": '
    text = prefix + value + "  }"
    offsets = [(i, i + 1) for i in range(len(text))]
    ids, weights = answer_token_weights(tokenizer_for(offsets), text, 5.5)
    assert ids == list(range(len(text)))
    assert weights == [1.] * len(prefix) + [5.5] * len(value) + [1.] * 3


def test_token_can_overlap_value_and_punctuation():
    text = '{"answer":true,"evidence":[]}'
    tokenizer = tokenizer_for([(0, 9), (9, 11), (11, 14), (14, 14), (14, len(text))])
    ids, weights = answer_token_weights(tokenizer, text, 2)
    assert ids == [0, 1, 2, 3, 4]
    assert weights == [1., 2., 2., 1., 1.]


@pytest.mark.parametrize("text", [r'{"meta":{"answer":true}}', '{"answer":true,"answer":false}',
                                  '{"answer":[]}', '{"answer":1e999}', '{"answer":true}  null'])
def test_rejects_missing_ambiguous_or_invalid_answer(text):
    with pytest.raises(ValueError):
        answer_token_weights(tokenizer_for([]), text, 2)


def test_rejects_missing_offsets_or_invalid_multiplier():
    with pytest.raises(ValueError, match="offsets"):
        answer_token_weights(tokenizer_for([(0, 0)]), '{"answer":true}', 2)
    with pytest.raises(ValueError, match="positive"):
        answer_token_weights(tokenizer_for([(0, 0)]), '{"answer":true}', float("inf"))
