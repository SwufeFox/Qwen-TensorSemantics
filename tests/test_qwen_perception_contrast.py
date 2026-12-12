import pytest


torch = pytest.importorskip('torch')
pytest.importorskip('transformers')
from transformers import LlamaConfig, LlamaForCausalLM

from scripts.qwen_perception_contrast import paired_decode


def test_correction_reverses_first_token_and_both_caches_follow_it_until_chat_end():
    lm = LlamaForCausalLM(LlamaConfig(vocab_size=8, hidden_size=8, intermediate_size=16,
                                     num_hidden_layers=1, num_attention_heads=1, num_key_value_heads=1,
                                     tie_word_embeddings=False)).eval()
    with torch.inference_mode():
        for parameter in lm.parameters():
            parameter.zero_()
        lm.model.norm.weight.fill_(1)
        lm.get_input_embeddings().weight.copy_(torch.eye(8))
        head = lm.get_output_embeddings().weight
        # Visible prefers 3, but 3 is even more favored by the masked input.
        head[3, 1], head[4, 1], head[3, 2] = 5, 4, 7
        head[6, 3], head[7, 4], head[5, 7] = 5, 5, 5
        prompt = lm.get_input_embeddings()(torch.tensor([[1], [2]]))
        assert paired_decode(lm, prompt, {6, 7}, 4, contrast=False) == ([3, 6], [3, 6])
        assert paired_decode(lm, prompt, {6, 7}, 4, contrast=True) == ([4, 7], [3, 7])
        assert paired_decode(lm, prompt, {6}, 2, contrast=True) == ([4, 7], [3, 7])
        perm = torch.tensor([0, 1, 2, 4, 3, 5, 6, 7])
        assert paired_decode(lm, prompt, {6, 7}, 4, contrast=True, permutation=perm) == ([3, 6], [3, 6])
        identical = prompt[:1].expand(2, -1, -1)
        assert paired_decode(lm, identical, {6, 7}, 4, contrast=True) == ([3, 6], [3, 6])


def test_cached_decisions_match_two_independent_full_recomputations_on_the_shared_history():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(172)
        lm = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                                         num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                                         initializer_range=0.15)).eval()
    inputs = torch.tensor([[3, 12, 6, 4], [3, 1, 8, 4]])
    with torch.inference_mode():
        actual, tops = paired_decode(lm, lm.get_input_embeddings()(inputs), set(), 6, contrast=True)
        expected, native = [], []
        for _ in range(6):
            logits = [lm(input_ids=torch.tensor([prefix + expected]), use_cache=False).logits[0, -1]
                      for prefix in inputs.tolist()]
            expected.append((2 * logits[0] - logits[1]).argmax().item())
            native.append(logits[0].argmax().item())
        assert actual == expected != native
        assert tops == native
