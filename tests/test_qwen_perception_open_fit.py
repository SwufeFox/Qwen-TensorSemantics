from collections import Counter
from types import SimpleNamespace

import torch
from torch import nn

from scripts import qwen_perception_open_fit as fit


def test_signed_contrast_on_generated_tokens_and_gradient():
    # Rows are distributions at the empty prefix, [1], and [1, 0]. Token 2 is EOS.
    labels = torch.tensor([1, 0, 2])
    anchor = torch.tensor([[.1, .8, .1], [.2, .3, .5], [.2, .6, .2]])
    other = torch.tensor([[.3, .4, .3], [.4, .2, .4], [.4, .5, .1]])
    ta, tb = (fit.token_log_probs(x.log(), labels) for x in (anchor, other))
    a, b = (torch.zeros_like(anchor, requires_grad=True) for _ in range(2))
    sa, sb = (fit.token_log_probs(x, labels) for x in (a, b))
    loss, sd, td = fit.signed_contrast(sa, sb, ta, tb)
    expected = torch.tensor([2., .5, 2.]).log()
    torch.testing.assert_close(td, expected)
    torch.testing.assert_close(loss, .5 * expected.square().mean())
    swapped, swapped_sd, swapped_td = fit.signed_contrast(sb, sa, tb, ta)
    torch.testing.assert_close((swapped, swapped_sd, swapped_td), (loss, -sd, -td))
    ga, gb = torch.autograd.grad(loss, (a, b))
    updated = fit.token_log_probs(a - ga, labels) - fit.token_log_probs(b - gb, labels)
    assert ((updated - td).abs() < (sd - td).abs()).all()


def test_paired_schedule_preserves_source_rows_and_counterbalances_each_kind():
    pool = {kind: [(start + i, {'kind': kind}) for i in range(11)]
            for kind, start in [('matrix', 1), ('set', 12)]}
    paired = list(fit.paired_schedule(pool, 96, 749))
    assert [(s, r, o) for s, r, o, _, _ in paired] == [x[:3] for x in fit.schedule(pool, 96, 749)]
    counts = Counter((obj['kind'], anchor) for _, _, obj, anchor, _ in paired)
    assert counts == {(kind, anchor): 24 for kind in pool for anchor in ('original', 'shuffled')}
    for first, second in zip(paired[::2], paired[1::2], strict=True):
        assert (first[3], second[3]) == ('original', 'shuffled')
    assert paired == list(fit.paired_schedule(pool, 96, 749))


def test_both_objectives_force_the_same_generated_prefix_in_all_views():
    class Tokenizer:
        eos_token_id = 2

        def __call__(self, text, add_special_tokens):
            return {'input_ids': [3 + ord(c) % 12 for c in text]}

    class Core(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList(nn.Identity() for _ in range(fit.FIT.state_layer + 1))
            self.inputs = []

        def forward(self, inputs_embeds, use_cache):
            self.inputs.append(inputs_embeds.detach().clone())
            h = inputs_embeds.cumsum(dim=1) / inputs_embeds.shape[1] ** .5
            for layer in self.layers:
                h = layer(h)
            return SimpleNamespace(last_hidden_state=h)

    class LM(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Core()
            self.emb = nn.Embedding(16, 4)
            self.head = nn.Linear(4, 16)

        def get_input_embeddings(self):
            return self.emb

        def get_output_embeddings(self):
            return self.head

        def generate(self, input_ids, **kwargs):
            assert kwargs['max_new_tokens'] == 48 and not kwargs['do_sample']
            self.prompt = input_ids
            return torch.cat((input_ids, torch.tensor([[4, 7, 2]])), dim=1)

    class Adapter(nn.Module):
        def __init__(self):
            super().__init__()
            self.slots = nn.Parameter(torch.ones(2, 4))

        def forward(self, raw, observed):
            return raw[:, None, None] * self.slots

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(101)
        lm = LM().requires_grad_(False)
    obj = dict(kind='matrix', dates=['d'], assets=['a', 'b'], values=[[1, 3]], field='f', unit='u')
    tokenizer = Tokenizer()
    suffix = torch.tensor(tokenizer('\n' + fit.PROMPT, False)['input_ids'])
    expected = lm.emb(torch.cat((suffix, torch.tensor([4, 7]))))
    runs = []
    for weight in (0, 1):
        lm.model.inputs.clear()
        adapter = Adapter()
        stats = fit.training_step(lm, adapter, tokenizer, '', suffix, obj, 'shuffled', 1, weight)
        assert stats['teacher_token_ids'] == [4, 7, 2]
        assert len(lm.model.inputs) == 5  # Two teachers, two students and checkpoint recomputation.
        for inputs in lm.model.inputs:
            torch.testing.assert_close(inputs[0, -len(expected):], expected)
        torch.testing.assert_close(lm.model.inputs[0][0, :-2], lm.emb(lm.prompt)[0])
        assert adapter.slots.grad is not None and torch.isfinite(adapter.slots.grad).all()
        runs.append((stats, lm.model.inputs.copy()))
    control, contrast = runs
    torch.testing.assert_close(control[1], contrast[1])
    assert control[0]['loss'] == control[0]['common_loss']
    torch.testing.assert_close(torch.tensor(contrast[0]['loss']),
                               torch.tensor(control[0]['loss'] + control[0]['contrast_loss']))
