from datetime import date, timedelta
from decimal import Decimal
from math import exp, log1p
from random import Random
from statistics import correlation

import pytest

torch = pytest.importorskip("torch")
tokenizers = pytest.importorskip("tokenizers")

from scripts.qwen_market_preflight import LOOKBACK, PATCH, average_ranks, catalog_text, prompt_token_counts
from scripts.qwen_market_ranker import MARKET_LAYERS, MarketRanker, encode_window, pairwise_loss
from scripts.qwen_tensor_perception import correlation_pair, evaluate_perception, train_perception
from tensor_semantics.qwen import REVISION, load_qwen


@pytest.fixture
def tokenizer():
    formulas = {line.split()[-1] for line in catalog_text().splitlines()}
    vocab = {word: i for i, word in enumerate(["[UNK]", "@", *sorted(formulas)])}
    tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    return tokenizer


def test_patch_order_missing_mask_and_formula_boundaries(tokenizer):
    start = date(2000, 1, 1)
    assets = [f"S{index}" for index in range(30)]
    window = [(start + timedelta(days=i), [Decimal(100 * asset + i) for asset in range(len(assets))])
              for i in range(LOOKBACK)]
    window[1][1][0] = None
    frame = ("user ", " assistant")
    center, scale = 1.0, 2.0
    counts = prompt_token_counts(tokenizer, frame, window, assets, center, scale)
    text = encode_window(tokenizer, frame, window, assets, center, scale, use_blocks=False)
    blocks = encode_window(tokenizer, frame, window, assets, center, scale, use_blocks=True,
                           candidate_order=tuple(reversed(range(48))))
    assert len(text.ids) == counts["text"]
    assert len(blocks.ids) == counts["block"]
    assert blocks.blocks.shape == (180, 2 * PATCH)
    assert blocks.ids[blocks.block_start:blocks.block_start + len(blocks.blocks)] == [1] * len(blocks.blocks)
    assert blocks.blocks[0, :3].tolist() == [-0.5, 0.0, 0.5]
    assert blocks.blocks[0, PATCH:PATCH + 3].tolist() == [1.0, 0.0, 1.0]
    assert blocks.blocks[LOOKBACK // PATCH, :2].tolist() == [49.5, 50.0]
    formula_ids = [tokenizer.token_to_id(line.split()[-1]) for line in catalog_text().splitlines()]
    assert [text.ids[i] for i in text.positions] == formula_ids
    assert [blocks.ids[i] for i in blocks.positions] == formula_ids
    assert list(blocks.positions) == sorted(blocks.positions, reverse=True)


def test_pairwise_loss_ignores_missing_labels_and_ties():
    scores = torch.tensor([0.1, 100, 0.3, -0.3], requires_grad=True)
    labels = [0.9, None, 0.1, 0.1]
    loss = pairwise_loss(scores, labels)
    loss.backward()
    assert loss.item() == pytest.approx((log1p(exp(0.2)) + log1p(exp(-0.4))) / 2)
    assert scores.grad[0] < 0
    assert scores.grad[1] == 0
    assert torch.all(scores.grad[2:] > 0)


@pytest.fixture(scope="module")
def tiny_qwen(tmp_path_factory):
    transformers = pytest.importorskip("transformers", minversion="5.3.0")
    pytest.importorskip("peft", minversion="0.18.1")
    path = tmp_path_factory.mktemp("tiny-qwen")
    config = transformers.Qwen3_5TextConfig(
        vocab_size=32, hidden_size=16, intermediate_size=24, head_dim=16,
        num_attention_heads=1, num_key_value_heads=1, num_hidden_layers=32,
        layer_types=["full_attention"] * 32,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        transformers.Qwen3_5ForCausalLM(config).save_pretrained(path)
    slots = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield path
    finally:
        torch.set_num_threads(slots)


def market_rows(start):
    return [(start + timedelta(days=i), [Decimal(((15 * a + i * i + a * i) % 113) - 56).scaleb(-2)
                                        for a in range(30)]) for i in range(66)]


@pytest.mark.parametrize("arm", ["text", "trained-block", "random-block"])
def test_one_training_update_and_exact_development_evaluation(arm, tokenizer, tiny_qwen):
    pytest.importorskip("numpy")
    from scripts.qwen_market_train import evaluate_development, train

    device = torch.device("cpu")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(741)
        lm = load_qwen(str(tiny_qwen), REVISION, device, MARKET_LAYERS, False, attention_lora=True)
        model = MarketRanker(lm, tokenizer.token_to_id("@"), arm)
    ranks = lm.tensor_semantics_lora["targets"]
    assert set(ranks.values()) == {16}
    assert {int(name.split(".")[2]) for name in ranks} == set(MARKET_LAYERS)
    assets = [f"S{i}" for i in range(30)]
    frame = ("user ", " assistant")
    trained = market_rows(date(2000, 1, 1))
    dev = market_rows(date(2017, 1, 1))
    projection = [] if model.projector is None else list(model.projector.parameters())
    before = [p.detach().clone() for p in projection]
    train(model, tokenizer, frame, trained, assets, 0.0, 1.0, arm=arm, device=device, steps=1, seed=741)
    assert any(not torch.equal(p, v) for p, v in zip(projection, before, strict=True)) == (arm == "trained-block")
    rows, summary = evaluate_development(model, tokenizer, frame, dev, assets, 0.0, 1.0,
                                         arm=arm, device=device, limit=1)
    assert len(rows) == 1
    assert rows[0]["decision"] == dev[LOOKBACK - 1][0].isoformat()
    assert rows[0]["first_return"] == dev[LOOKBACK + 1][0].isoformat()
    assert summary["scorable_candidate_dates"] == 48
    result = rows[0][arm]
    order = sorted(range(48), key=lambda i: (-result["scores"][i], i))
    assert result["selected"] == [f"C{i:02d}" for i in order[:8]]
    assert result["ranking_metrics"]["ndcg_at_8"] is not None
    if arm == "trained-block":
        first_return = LOOKBACK + 1
        changed = [*dev[:first_return], *((day, values[::-1]) for day, values in dev[first_return:])]
        rescored, _ = evaluate_development(model, tokenizer, frame, changed, assets, 0.0, 1.0,
                                           arm=arm, device=device, limit=1)
        assert rescored[0][arm]["scores"] == result["scores"]
        assert rescored[0]["realized_rank_ic"] != rows[0]["realized_rank_ic"]


def test_tensor_counterfactual_reverses_correlation_with_the_same_marginals(tokenizer):
    assets = [f"S{i}" for i in range(30)]
    window = market_rows(date(2000, 1, 1))[:LOOKBACK]
    for i, (_, values) in enumerate(window):
        values[i % len(assets)] = None
    pair = correlation_pair(window, assets, Random(741))
    anchor, partner = (assets.index(name) for name in pair.anchors)

    def rank_correlation(rows):
        common = [(values[anchor], values[partner]) for _, values in rows
                  if values[anchor] is not None and values[partner] is not None]
        left, right = zip(*common, strict=True)
        return correlation(average_ranks(left), average_ranks(right))

    for member in (pair.positive, pair.negative):
        assert [day for day, _ in member] == [day for day, _ in window]
        for column in range(len(assets)):
            original = [row[column] for _, row in window]
            changed = [row[column] for _, row in member]
            assert [value is None for value in changed] == [value is None for value in original]
            if column == partner:
                assert sorted(v for v in changed if v is not None) == sorted(v for v in original if v is not None)
            else:
                assert changed == original
    assert rank_correlation(pair.positive) > 0 > rank_correlation(pair.negative)
    frame = ("user ", " assistant")
    positive, negative = (encode_window(tokenizer, frame, member, assets, 0.0, 1.0,
                                        use_blocks=True, question=pair.question)
                          for member in (pair.positive, pair.negative))
    assert positive.ids == negative.ids
    assert positive.positions == negative.positions
    assert torch.equal(positive.blocks[:, PATCH:], negative.blocks[:, PATCH:])
    assert not torch.equal(positive.blocks[:, :PATCH], negative.blocks[:, :PATCH])


def test_direct_tensor_perception_updates_the_numeric_encoder(tokenizer):
    transformers = pytest.importorskip("transformers", minversion="4.49.0")
    config = transformers.Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32,
                                      num_hidden_layers=1, num_attention_heads=1, num_key_value_heads=1)
    frame, assets = ("user ", " assistant"), [f"S{i}" for i in range(30)]
    slots = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(741)
            lm = transformers.Qwen2ForCausalLM(config).requires_grad_(False)
            lm.enable_input_require_grads()
            model = MarketRanker(lm, tokenizer.token_to_id("@"), "trained-block")
        opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.001)
        report = train_perception(model, tokenizer, frame, market_rows(date(2000, 1, 1))[:LOOKBACK], assets, 0.0, 1.0,
                                  steps=1, seed=741, optimizer=opt, max_grad_norm=1.0)
        audit, _ = evaluate_perception(model, tokenizer, frame, market_rows(date(2017, 1, 1))[:LOOKBACK], assets, 0.0, 1.0,
                                       seed=741, limit=1)
        assert report["first_numeric_gradient_l1"] > 0
        assert audit[0]["positive_score"] != audit[0]["negative_score"]
    finally:
        torch.set_num_threads(slots)


def test_perception_alignment_preserves_adapters_until_joint_training(tokenizer, tiny_qwen):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(741)
        lm = load_qwen(str(tiny_qwen), REVISION, torch.device("cpu"), MARKET_LAYERS, False, attention_lora=True)
        model = MarketRanker(lm, tokenizer.token_to_id("@"), "trained-block")
    adapters = [parameter for parameter in lm.parameters() if parameter.requires_grad]
    initial = [parameter.detach().clone() for parameter in adapters]
    changed = []
    opt = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=0.001)

    def record_update(_optimizer, _args, _kwargs):
        changed.append(any(not torch.equal(parameter, before)
                           for parameter, before in zip(adapters, initial, strict=True)))

    handle = opt.register_step_post_hook(record_update)
    try:
        rows = market_rows(date(2000, 1, 1))[:LOOKBACK]
        assets = [f"S{i}" for i in range(30)]
        report = train_perception(model, tokenizer, ("user ", " assistant"), rows, assets, 0.0, 1.0,
                                  steps=2, seed=741, optimizer=opt, max_grad_norm=1.0, alignment_steps=1)
    finally:
        handle.remove()
    assert changed == [False, True]
    assert report["first_numeric_gradient_l1"] > 0
    assert [row["stage"] for row in report["history"]] == ["alignment", "joint"]
