from hashlib import sha256
import json
from statistics import mean
import sys

import pytest

from scripts.qwen_perception_human_score import main, score


def jsonl(path, rows):
    path.write_bytes(b''.join((json.dumps(r, ensure_ascii=False) + '\n').encode() for r in rows))


@pytest.fixture
def native(tmp_path):
    # The last caption is true under either ordering. Its human audit cannot choose a source.
    charts = [
        ('rise', 'annual', 'It rose in both years.', 'original', 'relationship', False, 2),
        ('stable', 'annual', 'It was 6 in the middle year.', 'original', 'coordinate', False, 0),
        ('ranking', 'nominal', 'Tea leads, with twice the sales of coffee.', 'original', 'relationship', True, -1),
        ('range', 'nominal', 'The values range from 2 to 7.', 'undetermined', 'none', False, -0.5),
    ]
    sentences, index, audit = [tmp_path / path for path in ('sentences.jsonl', 'source-index.json', 'human-audit.jsonl')]
    specs, sources, audits, rows = [], {}, [], []
    for i, (scene, stratum, text, choice, basis, contradicted, margin) in enumerate(charts):
        specs.append(dict(scene=scene, id=f'c{i}', alternatives=[text]))
        sources[scene] = dict(stratum=stratum, img_id=i, caption_id=i, upstream_id=f't{i}')
        audits.append(dict(scene=scene, choice=choice, basis=basis, original_contradicted=contradicted))
        prior = [-16.0 * (i + 1) - t for t in range(i + 2)]
        for model in ('numeric', 'masked'):
            # Shared caption priors vary by chart and token, but are identical across masked views.
            for world in ('changed', 'original'):
                shift = margin if model == 'numeric' and world == 'original' else 0
                logps = [p + shift for p in prior]
                rows.append(dict(model=model, id=f'c{i}', scene=scene, world=world, option=0, sentence=text,
                                 object_positions=4, suffix_positions=8, token_ids=list(range(len(prior))),
                                 token_logps=logps, mean_logp=mean(logps)))
    jsonl(sentences, specs)
    index.write_text(json.dumps(sources), encoding='utf-8')
    jsonl(audit, reversed(audits))
    likelihoods = tmp_path / 'likelihoods.jsonl'
    jsonl(likelihoods, reversed(rows))
    summary = dict(arms={m: dict(rows=2 * len(charts), numeric_sha256='1' * 64 if m == 'numeric' else None,
                                 language_sha256=None) for m in ('masked', 'numeric')},
                   likelihoods_sha256=sha256(likelihoods.read_bytes()).hexdigest(),
                   sentences_sha256=sha256(sentences.read_bytes()).hexdigest())
    (tmp_path / 'summary.json').write_text(json.dumps(summary), encoding='utf-8')
    return tmp_path, sentences, index, audit


def test_source_preferences_use_both_views_and_keep_ambiguous_charts(native, monkeypatch):
    directory, sentences, index, audit = native
    out = directory / 'result.json'
    monkeypatch.setattr(sys, 'argv', ['score', '--directory', str(directory), '--sentences', str(sentences),
                                      '--index', str(index), '--audit', str(audit), '--out', str(out)])
    main()
    result = json.loads(out.read_bytes())
    masked, numeric = result['arms']['masked'], result['arms']['numeric']
    assert masked['overall'] == dict(charts=4, positive=0, zero=4, negative=0, mean_nats_per_token=0,
                                     median_nats_per_token=0)
    assert numeric['overall'] == dict(charts=4, positive=1, zero=1, negative=2, mean_nats_per_token=0.125,
                                      median_nats_per_token=-0.25)
    assert numeric['by_stratum']['annual']['mean_nats_per_token'] == 1
    assert numeric['by_stratum']['nominal']['negative'] == 2
    assert numeric['relational'] == dict(charts=2, positive=1, zero=0, negative=1, mean_nats_per_token=0.5,
                                         median_nats_per_token=0.5)
    assert numeric['clean_relational_count'] == 1
    charts = {row['scene']: row for row in result['per_chart'] if row['model'] == 'numeric'}
    assert {scene: r['margin_nats_per_token'] for scene, r in charts.items()} == {
        'rise': 2, 'stable': 0, 'ranking': -1, 'range': -0.5}
    assert charts['range']['audit']['choice'] == 'undetermined'

def test_published_papers_keep_their_actual_source_splits(native):
    directory, sentences, index, audit = native
    sources = json.loads(index.read_bytes())
    for row in sources.values():
        row['stratum'] = 'CL' if row['stratum'] == 'annual' else 'Other'
    index.write_text(json.dumps(sources), encoding='utf-8')
    with pytest.raises(ValueError, match='unregistered stratum'):
        score(directory, sentences, index, audit)
    reported = score(directory, sentences, index, audit, strata=('CL', 'Other'))['arms']['numeric']['by_stratum']
    assert reported['CL']['positive'] == 1 and reported['Other']['negative'] == 2



@pytest.mark.parametrize(('defect', 'error'), [
    ('different tokens', 'token sequence'), ('altered caption', 'caption mismatch'), ('wrong option', 'unregistered'),
    ('wrong mean', 'saved native mean'), ('duplicate view', 'duplicate native score'), ('missing view', 'incomplete'),
    ('unregistered model', 'unregistered'), ('missing model', 'incomplete'), ('likelihood digest', 'SHA-256'),
    ('sentence digest', 'SHA-256'), ('missing audit', 'same scenes'), ('duplicate audit', 'duplicate'),
    ('missing index', 'same nonempty set'), ('duplicate index', 'duplicate JSON key'),
])
def test_rejects_invalid_pair_or_registration(native, defect, error):
    directory, sentences, index, audit = native
    likelihoods = directory / 'likelihoods.jsonl'
    rows = [json.loads(line) for line in likelihoods.read_bytes().splitlines()]
    if defect == 'different tokens':
        rows[0]['token_ids'][0] += 3
    elif defect == 'altered caption':
        rows[0]['sentence'] += ' '
    elif defect == 'wrong option':
        rows[0]['option'] = 1
    elif defect == 'wrong mean':
        rows[0]['mean_logp'] += 1
    elif defect == 'duplicate view':
        rows.append(rows[0])
    elif defect == 'missing view':
        rows.pop()
    elif defect == 'unregistered model':
        rows[0]['model'] = 'other'
    elif defect == 'missing model':
        rows = [r for r in rows if r['model'] == 'masked']
    elif defect == 'sentence digest':
        sentences.write_bytes(sentences.read_bytes() + b'\n')
    elif defect in ('missing audit', 'duplicate audit'):
        entries = [json.loads(line) for line in audit.read_bytes().splitlines()]
        jsonl(audit, entries[:-1] if defect == 'missing audit' else entries + entries[:1])
    elif defect == 'missing index':
        entries = json.loads(index.read_bytes())
        entries.pop('range')
        index.write_text(json.dumps(entries), encoding='utf-8')
    elif defect == 'duplicate index':
        index.write_bytes(b'{"range": {},' + index.read_bytes()[1:])
    jsonl(likelihoods, rows)
    summary_path = directory / 'summary.json'
    summary = json.loads(summary_path.read_bytes())
    summary['likelihoods_sha256'] = '0' * 64 if defect == 'likelihood digest' else sha256(likelihoods.read_bytes()).hexdigest()
    summary_path.write_text(json.dumps(summary), encoding='utf-8')
    with pytest.raises(ValueError, match=error):
        score(*native)
