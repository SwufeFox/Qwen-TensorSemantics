"""Compare prior reversible scaling to both unscaled controls. Reconstruct all raw values."""
from decimal import Decimal
import json
from pathlib import Path
import runpy
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
PREV = ROOT.parent / 'perception-open-775'
OUT = ROOT / 'output'
external = runpy.run_path(str(PREV / 'score.py'))
read, digest = external['read'], external['digest']


def verify():
    old, data = external['sources']()
    plan = read(ROOT / 'protocol.json')
    assert all(digest(f) == h for f,h in plan['inputs'].items())
    assert all(old[k] == plan[k] for k in ('question','seed','sampling','context','worlds'))
    summary, rows = external['archive'](OUT)
    assert digest(ROOT / 'protocol.json') == summary['protocol']
    parent = read(PREV/'output/tpu/summary.json')
    assert read(OUT/'calibration.json') == read(PREV/'output/tpu/calibration.json')
    assert summary['suffix'] == parent['suffix'] and summary['eos'] == parent['eos']
    assert summary['checks'] == read(OUT/'inputs.json')['checks']
    frame = runpy.run_path('scripts/qwen_perception_frame.py')['field_frame']
    scene = plan['scene']
    geometry = {}
    for w in plan['worlds']:
        t = summary['checks'][w]
        obj = data[scene][w]
        scaling = frame(obj)
        assert [t[k] for k in ('origin','scale','quantum')] == [scaling.origin,scaling.scale,scaling.quantum]
        assert t['raw_sha256'] == parent['checks'][scene][w]['embedding_sha256']['soft']
        values = [v for row in obj['values'] for v in row]
        assert len(values) == 20 and list(map(Decimal,t['recovered'])) == [Decimal(str(v)) for v in values]
        assert all(scaling.encode(v)[1] is None for v in values)
        assert len(t['token_ids']) == t['positions']['scaled_text']
        assert t['positions']['same_weights'] == t['positions']['prior_training']
        geometry[w] = {}
        for arm, numbers in t['geometry'].items():
            low, high = numbers['knots']
            encoded = values if arm=='raw' else [scaling.encode(v)[0] for v in values]
            assert sum(not low <= z <= high for z in encoded) == numbers['outside']
            lengths, similarities = numbers['pair_norm'], numbers['closest_cosine']
            assert len(lengths) == len(similarities) == len(values)
            # Trace the same two original accuracy rows after the cyclic reassignment.
            index = [i for i,v in enumerate(values) if v in data[scene]['original']['values'][3] + data[scene]['original']['values'][4]]
            assert len(index) == 8
            geometry[w][arm] = dict(outside=numbers['outside'], unique_pairs=numbers['unique_pairs'],
                                    max_norm=max(lengths), median_norm=median(lengths),
                                    nearest_cosine_of_accuracy_values=mean(similarities[i] for i in index))
    expected = [(k,w) for k in plan['conditions'] for w in plan['worlds']]
    for row,(arm,w) in zip(rows,expected,strict=True):
        assert row['id']==f'{arm}/{scene}/{w}/open' and row['world']==w and row['scene']==scene
        assert row['label']==row['arm']==arm and not row['language']
        assert row['object_positions']==summary['checks'][w]['positions'][arm]
        assert row['input_positions']==row['object_positions']+len(summary['suffix'])
        external['token_checks'](row,plan,summary)
    return {'scale|'+row['id']:row for row in rows},geometry


def score():
    observed, geometry = verify()
    result = external['grade'](observed,ROOT)
    result['geometry'] = geometry
    return result


if __name__=='__main__':
    print(json.dumps(score(),indent=2,ensure_ascii=False,allow_nan=False))
