import json

import pytest

from scripts.qwen_perception_eval import compare_arms, main, parse_boolean, score_rows, summarize


def case(identity, world, gold, *, scene='first', family='trend', question='Did the series rise?'):
    return dict(id=identity, scene=scene, world=world, family=family, question=question, gold=gold,
                kind='matrix', shape='matrix:3x1')


@pytest.mark.parametrize(('text', 'answer'), [
    (' TRUE\n', True), ('False.', False), ('**No**. The last value is missing.', False),
    ('Yes, no entries are missing.', True), ('The answer is false because the value fell.', False),
    ('{"answer":false}', False), ('{"answer":false,"answer":true}', None),
    ('It might be true.', None), ('True or false', None), ('True, actually false.', None),
    ('No data are available.', None), ('falsehood', None), ('null', None), ('', None),
])
def test_independent_explicit_polarity(text, answer):
    parsed, _ = parse_boolean(text)
    assert parsed is answer


def test_evidence_protocol_reads_the_final_decision_and_keeps_incomplete_answers_invalid():
    text = 'The first series overtook the second.\n\n**Answer:** false.'
    assert parse_boolean(text, 'evidence') == (False, 'final_boolean')
    assert parse_boolean(text, 'direct') == (None, 'invalid')
    assert parse_boolean('One quote is missing.\nAnswer: true or false', 'evidence') == (None, 'invalid')
    assert parse_boolean('Two values fell.\nThe remaining value', 'evidence') == (None, 'invalid')


def test_finish_uses_only_native_final_text_and_never_replaces_an_existing_decision():
    rows = [case('s', 'original', True)]
    prediction = dict(id='s', answer_style='evidence', response='There are two observations.', decision_text='false')
    rescored = score_rows(rows, [prediction], 'soft')
    assert rescored[0]['format'] == 'completed_boolean' and rescored[0]['answer'] is False
    assert summarize(rescored)['final_decision']['correct'] == 0
    prediction['response'] += '\nAnswer: true'
    with pytest.raises(ValueError, match='unanswered'):
        score_rows(rows, [prediction], 'soft')


def test_planned_denominators_include_wrong_invalid_and_missing_predictions():
    cases = [case('a', 'original', True), case('b', 'changed', False), case('c', 'permuted', True),
             case('d', 'original', False, scene='second'),
             case('e', 'changed', False, scene='second'),
             case('f', 'original', None, family='open_followup', question='Explain the gap.'),
             case('g', 'changed', None, family='open_followup', question='Explain the gap.')]
    prose = '  A gap appears on the last date.\nI would check the source.'
    pred = [dict(id='a', response='Yes.'), dict(id='b', response='false'),
            dict(id='c', response='false'), dict(id='d', response='Unknown', stop_reason='length'),
            dict(id='f', response=prose, raw_text=prose, token_ids=[91, 92], stop_reason='length')]
    rows = score_rows(cases, pred, 'soft')
    assert rows[5]['response'] == prose and rows[5]['correct'] is None and rows[5]['token_ids'] == [91, 92]
    assert rows[6]['missing_prediction'] and rows[6]['correct'] is None
    result = summarize(rows)
    assert result['overall'] == dict(total=7, boolean=5, correct=2, accuracy=2/5, invalid=1, wrong_polarity=1,
                                     boolean_missing=1, open=2, open_missing=1, truncated=2, open_truncated=1)
    paired = result['paired']
    assert paired['flip'] == dict(total=2, both_parsed=2, both_correct=1)
    assert paired['invariance'] == dict(total=2, both_parsed=1, both_correct=0)
    assert paired['full_question_groups'] == dict(total=2, all_correct=0, unmatched_singletons=0)
    assert result['full_scenes'] == dict(total=2, all_correct=0)
    assert result['by_family']['open_followup']['accuracy'] is None
    assert result['by_shape']['matrix:3x1']['boolean'] == 5
    paired_worlds = {tuple(x['worlds']): x for x in paired['by_worlds']}
    assert paired_worlds['changed', 'original']['flip']['both_correct'] == 1
    assert paired_worlds['changed', 'original']['invariance']['total'] == 1


def test_cross_arm_table_partitions_reference_failures_and_successes_even_with_missing_target():
    cases = [case('a', 'original', True), case('b', 'changed', False), case('c', 'permuted', True),
             case('d', 'fourth', False), case('e', 'fifth', True),
             case('f', 'original', None, family='open', question='Describe it.')]
    facts = score_rows(cases, [dict(id='a', response='true'), dict(id='b', response='false'),
                               dict(id='c', response='false'), dict(id='d', response='unknown')])
    soft = score_rows(cases, [dict(id='a', response='true'), dict(id='c', response='true'),
                              dict(id='d', response='false'), dict(id='e', response='?')])
    [table] = compare_arms({'facts': facts, 'soft': soft})
    counts = table['overall']
    assert counts['total'] == 5 and counts['reference_invalid'] == counts['reference_missing'] == 1
    assert counts['reference_success'] == dict(total=2, target_correct=1, target_failed=1, target_missing=1, target_invalid=0)
    assert counts['reference_failure'] == dict(total=3, target_correct=2, target_failed=1, target_missing=0, target_invalid=1)
    assert counts == table['by_family']['trend']


def test_rejects_mismatched_duplicate_and_unplanned_rows():
    cases = [case('a', 'original', False)]
    for predictions in ([dict(id='a', world='changed', response='true')],
                        [dict(id='a', response='false'), dict(id='a', response='true')],
                        [dict(id='other', response='true')]):
        with pytest.raises(ValueError):
            score_rows(cases, predictions)


def test_cpu_cli_rescores_raw_text_and_retains_open_and_absent_rows(tmp_path):
    def jsonl(path, rows):
        path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')

    obj = dict(kind='set', dates=['2025-03-10'], assets=['rates'], values=[[[]]], unit='%', field='quoted rate')
    jsonl(tmp_path / 'test.objects.jsonl', [dict(scene=s, world='original', obj=obj, facts='An empty set was reported.')
                                            for s in ('second', 'first')])
    cases = [case('a', 'original', False), case('b', 'original', False, scene='second'),
             case('c', 'original', None, scene='second', family='open', question='Describe the evidence.'),
             case('d', 'original', True, scene='second', family='empty', question='Is the set empty?')]
    jsonl(tmp_path / 'test.cases.jsonl', [{k: v for k, v in c.items() if k not in ('kind', 'shape')} for c in cases])
    source = tmp_path / 'output.jsonl'
    jsonl(source, [dict(id='b', response='true', answer=False, correct=True, token_ids=[10, 9], raw_text='true<end>', stop_reason='eos'),
                   dict(id='c', response='\nEmpty. ', token_ids=[12, 9], raw_text='\nEmpty. <end>', stop_reason='eos')])
    target = tmp_path / 'scores'
    main(['score', '--data', str(tmp_path), '--split', 'test', '--limit-scenes', '1', '--out', str(target),
          '--predictions', f'facts={source}'])
    rows = [json.loads(line) for line in (target / 'facts' / 'scored.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [r['id'] for r in rows] == ['b', 'c', 'd']
    assert rows[0]['answer'] and not rows[0]['correct'] and rows[0]['raw_text'] == 'true<end>'
    assert rows[1]['response'] == '\nEmpty. ' and rows[1]['correct'] is None
    assert rows[2]['missing_prediction'] and not rows[2]['correct']
    summary = json.loads((target / 'facts' / 'scores.json').read_text(encoding='utf-8'))
    assert summary['by_shape']['set:1x1']['accuracy'] == 0


def test_full_generation_budget_tracks_the_actual_prompt_and_context_boundary():
    from types import SimpleNamespace
    from scripts.qwen_perception_eval import generation_budget

    lm = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=262144))
    assert generation_budget(lm, 2278 + 35) == 259831
    assert generation_budget(lm, 262143, 384) == 1
    with pytest.raises(ValueError, match='no native context'):
        generation_budget(lm, 262144)


def test_presence_sampling_and_a_natural_end_past_the_old_limit():
    torch = pytest.importorskip('torch')
    from scripts.qwen_perception_eval import _sample_next, _decode, _prefill, generation_budget
    from transformers import LlamaConfig, LlamaForCausalLM

    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.manual_seed(1)
        # A deterministic chain longer than the old 384-token answer ceiling.
        size = 392
        lm = LlamaForCausalLM(LlamaConfig(vocab_size=size, hidden_size=size, intermediate_size=8,
                              num_hidden_layers=1, num_attention_heads=1, max_position_embeddings=size,
                              eos_token_id=390, tie_word_embeddings=False)).eval()
        for p in lm.parameters():
            p.zero_()
        lm.model.norm.weight.fill_(1)
        lm.get_input_embeddings().weight.copy_(torch.eye(size))
        lm.get_output_embeddings().weight.copy_(torch.eye(size).roll(1, 0) * 10)
        start = lm.get_input_embeddings()(torch.tensor([0]))
        first = _prefill(lm, start, [], True)
        assert _decode(lm, first, [[]], generation_budget(lm, 1), {390}, sample=True)[0] == list(range(1, 391))
        # Presence is binary. A repeated token receives the same penalty on each visit.
        penalty = torch.zeros(1, 2)
        for _ in range(3):
            _sample_next(torch.tensor([[100., 0.]]), penalty)
        assert penalty.tolist() == [[1.5, 0.]]


def test_native_greedy_uses_full_vocabulary_and_ends_each_ragged_branch_at_eos():
    torch = pytest.importorskip('torch')
    pytest.importorskip('transformers')
    from transformers import LlamaConfig, LlamaForCausalLM
    from types import SimpleNamespace
    from scripts.qwen_perception_eval import _decode, _Runner, generation_end_ids, greedy

    lm = LlamaForCausalLM(LlamaConfig(vocab_size=8, hidden_size=8, intermediate_size=16,
                                     num_hidden_layers=1, num_attention_heads=1, num_key_value_heads=1,
                                     eos_token_id=6, tie_word_embeddings=False)).eval()
    with torch.inference_mode():
        for param in lm.parameters():
            param.zero_()
        lm.model.norm.weight.fill_(1)
        lm.get_input_embeddings().weight.copy_(torch.eye(8))
        for current, following in ((4, 7), (7, 6), (6, 5)):
            lm.get_output_embeddings().weight[following, current] = 1
        prefix = lm.get_input_embeddings()(torch.tensor([1, 4]))
        assert greedy(lm, prefix) == [7, 6]
        assert greedy(lm, prefix, [7]) == [6]
        assert greedy(lm, prefix, eos_token_ids=[], max_new_tokens=3) == [7, 6, 5]
        first = lm.model(inputs_embeds=prefix.expand(2, -1, -1), use_cache=True)
        assert _decode(lm, first, [[], [7]], 3, {6}) == [[7, 6], [6]]

        # The native chat delimiter can differ from the model's configured end-of-text ID.
        tokenizer = SimpleNamespace(eos_token_id=7, decode=lambda ids, **_: ''.join(map(str, ids)))
        eos = generation_end_ids(lm, tokenizer)
        assert eos == {6, 7} and greedy(lm, prefix, eos_token_ids=eos) == [7]
        runner = _Runner.__new__(_Runner)
        runner.lm, runner.tok, runner.eos = lm, tokenizer, eos
        runner.open_tokens, runner.batch_size, runner.answer_style, runner.after = 3, 2, 'direct', ''
        runner.thinking = False
        runner.prefix = lambda *_: prefix
        runner.encode = lambda _: []
        runner.now = lambda: 0.
        key = 'first', 'original'
        query = case('open', 'original', None)
        report = dict(batch_fallback='independent native prefill', timings={'input_seconds': 0., 'generation_seconds': 0.})
        [(_, [row])] = runner.grouped_rows({key: {}}, {key: [query]}, 'text', None, report)
        assert (row['token_ids'], row['response'], row['stop_reason']) == ([7], '', 'eos')

        # An unlisted EOS still wins. Scores must use the entire vocabulary denominator.
        runner.first_tokens = {'a': 4, 'b': 5}
        report.update(independent_objects=0, cache_fallback=None)
        [scored] = runner.object_rows({}, [query], 'text', None, report, prefix)
        assert scored['token_ids'] == [7]
        expected = lm(inputs_embeds=prefix[None]).logits[0, -1].log_softmax(-1)
        assert scored['first_token_logps'] == pytest.approx({'a': expected[4].item(), 'b': expected[5].item()})

        # A continuation is conditioned on the actual tokens, including a forced prefix
        # that the greedy decoder would not have chosen on its own.
        from scripts.qwen_perception_continue import continue_rows
        runner.torch, runner.device, runner.embedding = torch, 'cpu', lm.get_input_embeddings()
        runner.head = lm.get_output_embeddings()
        runner.eos = {6}
        runner.suffix = lambda c: [1] if c['id'] == 'long' else []
        prior = dict(open=dict(row, stop_reason='length', token_ids=[7]),
                     long=dict(row, stop_reason='length', token_ids=[4], suffix_tokens=1),
                     ended=dict(row, stop_reason='eos', token_ids=[6]))
        cases = [dict(query, id=k) for k in ('long', 'ended', 'open')]
        resumed = continue_rows(runner, cases, {key: {}}, prior, 'text', None, 1, {})
        assert [z['token_ids'] for z in resumed] == [[4, 7, 6], [6], [7, 6]]
        assert [z['response'] for z in resumed] == ['47', '', '7']
        prior['long']['token_ids'] = [6]
        with pytest.raises(ValueError, match='length boundary'):
            continue_rows(runner, cases, {key: {}}, prior, 'text', None, 1, {})


@pytest.mark.parametrize('ids,expected_start,expected_answer', [
    ([2, 3, 5, 4, 6], 3, '4'), ([5, 4], 1, '4'), ([2, 3, 6], None, ''), ([2, 3], None, ''), ([5, 6], 1, ''),
])
def test_only_delivered_native_final_is_scored(ids, expected_start, expected_answer):
    from types import SimpleNamespace
    from scripts.qwen_perception_eval import _Runner
    from scripts.qwen_perception_report import verify_tokens

    tok = SimpleNamespace(unk_token_id=None, convert_tokens_to_ids=lambda text: {'</think>': 5}[text],
                          decode=lambda tokens, **kwargs: ''.join(map(str, tokens)))
    runner = _Runner.__new__(_Runner)
    runner.tok, runner.eos, runner.thinking, runner.answer_style = tok, {6}, True, 'direct'
    row = runner.prediction({'id': 'open', 'gold': None}, 'soft', ids, 10, 4, 'independent')
    assert (row['thinking_final_start'], row['response'], row['token_ids']) == (expected_start, expected_answer, ids)
    verify_tokens(tok, row, {6})
    with pytest.raises(ValueError, match='boundary'):
        verify_tokens(tok, {**row, 'thinking_final_start': 999}, {6})
    if expected_start is None:
        with pytest.raises(ValueError, match='response'):
            verify_tokens(tok, {**row, 'response': row['raw_text']}, {6})
    boolean = runner.prediction({'id': 'closed', 'gold': True}, 'soft', ids, 10, 4, 'independent')
    assert (boolean['thinking_final_start'], boolean['response']) == (expected_start, expected_answer)
    verify_tokens(tok, boolean, {6})


@pytest.mark.parametrize('ids,offset,answer,expected', [
    ([2, 5, 4, 6], 2, '4', ('natural_eos', [4, 6], [])),
    ([2, 6], None, '', ('natural_eos', [6], [])),
    ([2, 5, 4], 2, '4', ('continue_existing_final', [4], [])),
    ([2, 3], None, '', ('insert_native_boundary', [], [5, 7])),
])
def test_budgeted_reasoning_reuses_only_actual_visible_output(ids, offset, answer, expected):
    from types import SimpleNamespace
    from scripts.qwen_perception_thinking_finish import replay_parts

    tok = SimpleNamespace(unk_token_id=None, convert_tokens_to_ids=lambda text: {'</think>': 5}[text],
                          encode=lambda text, **kwargs: {'</think>\n\n': [5, 7]}[text],
                          decode=lambda tokens, **kwargs: ''.join(map(str, tokens)))
    row = dict(id='open', token_ids=ids, response=answer, raw_text=tok.decode(ids),
               stop_reason='eos' if ids[-1] == 6 else 'length', thinking_final_start=offset)
    assert replay_parts(tok, row, {6}) == expected
    with pytest.raises(ValueError, match='first stop'):
        replay_parts(tok, {**row, 'token_ids': [6, *ids]}, {6})
