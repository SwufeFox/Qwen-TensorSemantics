import pytest

torch = pytest.importorskip("torch")

from tensor_semantics.tensor_qa import TensorQwen, TensorReader


def test_reader_standardizes_observed_values_and_keeps_missing_masks():
    reader = TensorReader(width=12)
    values = torch.full((2, 60, 2), float("nan"))
    values[0, 1:4, 0] = torch.tensor([3.0, 5.0, 7.0])
    values[0, ::2, 1] = 2.3
    captured = []
    with reader.pointwise.register_forward_pre_hook(lambda module, args: captured.append(args[0])):
        states = reader(values)
    points = captured[0].reshape(2, 60, 5)
    assert states.shape == (2, 7, 12)
    assert states.isfinite().all()
    torch.testing.assert_close(points[..., 2:4], values.isfinite().float())
    assert torch.count_nonzero(points[..., :2][~values.isfinite()]) == 0
    assert torch.count_nonzero(points[..., 1]) == 0
    column = values[0, 1:4, 0]
    torch.testing.assert_close(points[0, 1:4, 0], (column - column.mean()) / column.std(unbiased=False))
    torch.testing.assert_close(states[0], reader(values[:1])[0])


def test_reader_preserves_patch_order_and_auxiliary_gradients():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(714)
        reader = TensorReader(width=16)
        values = torch.randn(2, 60, 2)
    states = reader(values)
    rotated = reader(values.roll(10, dims=1))
    torch.testing.assert_close(states[:, :6].roll(1, dims=1), rotated[:, :6])
    assert not torch.allclose(rotated[:, -1], states[:, -1])
    logits = reader.aux_logits(values)
    assert logits.shape == (2, 2)
    torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.eye(2)).backward()
    for parameter in (reader.aux_head.weight, reader.global_mlp[0].weight, reader.pointwise[0].weight):
        assert parameter.grad.isfinite().all() and parameter.grad.abs().sum() > 0


@pytest.fixture
def tiny_model():
    transformers = pytest.importorskip("transformers", minversion="5.3.0")
    tokenizers = pytest.importorskip("tokenizers")
    words = ("[UNK] [PAD] [USER] [END] [ASSISTANT] true false 60 sessions, oldest first: Column 1: 2: "
             "Steel Gold Oil Coal Answer or false. Rising? Did the first column rise over these sessions?").split()
    vocab = {word: index for index, word in enumerate(words)}
    core = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="[UNK]"))
    core.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=core, unk_token="[UNK]", pad_token="[PAD]")
    tokenizer.chat_template = ("{% for m in messages %}[USER] {{ m.content }} [END] {% endfor %}"
                               "{% if add_generation_prompt %}[ASSISTANT]{% endif %}")
    config = transformers.Qwen3_5TextConfig(vocab_size=len(vocab), hidden_size=32, intermediate_size=48,
                                             head_dim=16, num_attention_heads=2, num_key_value_heads=1,
                                             num_hidden_layers=1, layer_types=["full_attention"])
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(803)
            lm = transformers.Qwen3_5ForCausalLM(config).requires_grad_(False)
            yield_model = TensorQwen(lm, tokenizer, TensorReader(width=16)).eval()
        yield yield_model
    finally:
        torch.set_num_threads(threads)


def test_readout_at_last_chat_token_matches_native_singletons(tiny_model):
    model = tiny_model
    names = [("Steel", "Gold"), ("Oil", "Coal")]
    questions = ["Rising?", "Did the first column rise over these sessions?"]
    values = torch.randn(2, 60, 2)
    seen = []
    with torch.no_grad(), model.lm.lm_head.register_forward_pre_hook(lambda module, args: seen.append(args[0].shape)):
        logits = model(values, names, questions)
    assert seen == [(2, model.lm.config.hidden_size)]
    assert logits.shape == (2, model.lm.config.vocab_size) and logits.dtype == torch.float32
    for i, ((left, right), question) in enumerate(zip(names, questions, strict=True)):
        content = f"60 sessions, oldest first:\n<SLOTS>\nColumn 1: {left}\nColumn 2: {right}\n{question}\nAnswer true or false."
        rendered = model.tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                                       add_generation_prompt=True, enable_thinking=False)
        before, after = rendered.split("<SLOTS>")
        assert after.endswith("[ASSISTANT]")
        prefix, suffix = (torch.tensor([model.tokenizer.encode(text, add_special_tokens=False)])
                          for text in (before, after))
        with torch.no_grad():
            embed = model.lm.get_input_embeddings()
            numeric = model.connector(model.reader(values[i:i + 1]))
            inputs = torch.cat((embed(prefix), numeric, embed(suffix)), dim=1)
            expected = model.lm(inputs_embeds=inputs, use_cache=False).logits[0, -1]
        torch.testing.assert_close(logits[i], expected, atol=1e-6, rtol=1e-5)
    assert model.tokenizer.decode([model.true_id]) == "true"
    assert model.tokenizer.decode([model.false_id]) == "false"


def test_qwen_backpropagates_through_numeric_tokens_and_blank_ignores_values(tiny_model):
    model = tiny_model
    names = [("Steel", "Gold")] * 2
    questions = ["Rising?"] * 2
    values = torch.randn(2, 60, 2, requires_grad=True)
    with torch.no_grad():
        blank = model(values, names, questions, blank=True)
    torch.testing.assert_close(blank[0], blank[1])
    logits = model(values, names, questions)
    assert not torch.allclose(logits[0], logits[1])
    torch.nn.functional.cross_entropy(logits, torch.tensor([model.true_id, model.false_id])).backward()
    for parameter in (model.reader.pointwise[0].weight, model.reader.global_mlp[0].weight, model.connector.weight):
        assert parameter.grad.isfinite().all() and parameter.grad.abs().sum() > 0
    assert values.grad.isfinite().all() and values.grad.abs().sum() > 0
    assert model.reader.aux_head.weight.grad is None
    assert model.lm.lm_head.weight.grad is None
