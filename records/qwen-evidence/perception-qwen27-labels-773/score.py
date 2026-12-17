"""Cross presentation order with label identity for the same 27B engine and prompts."""
import json
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parent
REF = ROOT.parent / 'perception-qwen27-771'
checks = runpy.run_path(str(REF / 'score.py'))
read, digest = checks['read'], checks['digest']


def score():
    parent = read(REF / 'protocol.json')
    plan = read(ROOT / 'protocol.json')
    assert digest(REF/'protocol.json') == plan['parent_sha256']
    assert digest(checks['LABELS']/'result.json') == plan['trigger_sha256']
    assert all(plan[k] == parent[k] for k in parent if k not in ('questions', 'selection', 'utc'))
    assert plan['questions'] == [dict(q, titles='BA') for q in parent['questions'] if q['scene']=='next20' and not q['mask']]
    baseline = checks['score']()['records']
    values = checks['verify'](ROOT)
    latest = checks['decisions'](ROOT, values)
    cells = {}
    for row in values:
        w = row['world']
        cells[w] = dict(AB=baseline['next20/' + w + '/AB'], BA=latest[row['id']])
        assert cells[w]['AB']['original_label'] != cells[w]['BA']['original_label']
    unique = [v for pair in cells.values() for v in pair.values()]
    repeated = sorted(set.intersection(*(set(q['supported']) for q in unique)))
    return dict(records=cells, recurring=repeated, whole=sum(v['whole'] for v in unique),
                strict=sum(v['strict'] for v in unique), physical_new=len(values),
                eos=sum(v['stop'] == 'eos' for v in values), generation_seconds=sum(v['seconds'] for v in values))


if __name__ == '__main__':
    print(json.dumps(score(), indent=2, ensure_ascii=False, allow_nan=False))
