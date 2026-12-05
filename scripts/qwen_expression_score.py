"""Grade expression-transfer responses in source percentage points and score matched controls."""
from collections import Counter, defaultdict
from decimal import Decimal
from itertools import product
from statistics import mean

from scripts.chatts_finance_panel import _final_response, _number


def grade(gold: dict, completion: str) -> dict:
    """Grade the complete model-visible response, preserving exact JSON numbers as strings."""
    point = gold['kind'] == 'point'
    obj, form = _final_response(completion, allow_boolean=not point)
    result = dict(id=gold['id'], format_kind=form, parse_errors=[])
    if point:
        value = obj.get('value')
        numeric = _number(value)
        valid = numeric or ('value' in obj and value is None)
        expected = gold['gold']
        numeric_error = None
        if not valid:
            error = 'invalid_answer'
            result['parse_errors'].append('invalid_value')
        elif numeric and expected is None:
            error = 'missing_returned_as_number'
        elif value is None and expected is not None:
            error = 'number_returned_as_missing'
        elif numeric:
            target = Decimal(expected)
            error = None if value == target else 'incorrect_value'
            numeric_error = float(abs(value - target))
        else:
            error = None
        result.update(valid=valid, answer=str(value) if numeric else None, correct=error is None,
                      numeric_error=numeric_error, error=error)
        return result

    answer = obj.get('answer')
    valid = isinstance(answer, bool)
    correct = valid and answer == gold['gold']
    if not valid:
        result['parse_errors'].append('invalid_answer')
    left, right = obj.get('left'), obj.get('right')
    left_valid, right_valid = _number(left), _number(right)
    if not left_valid:
        result['parse_errors'].append('invalid_left')
    if not right_valid:
        result['parse_errors'].append('invalid_right')
    left_exact = left_valid and left == Decimal(gold['left'])
    right_exact = right_valid and right == Decimal(gold['right'])
    evidence_valid = left_valid and right_valid
    both_exact = left_exact and right_exact
    agrees = None
    if valid and evidence_valid:
        if gold['predicate'] == 'gt':
            agrees = answer == (left > right)
        elif gold['predicate'] == 'le':
            agrees = answer == (left <= right)
        else:
            raise ValueError(f"unknown predicate {gold['predicate']!r}")
    error = None
    if not valid:
        error = 'invalid_answer'
    elif not evidence_valid:
        error = 'invalid_evidence'
    elif not both_exact:
        error = 'incorrect_operands' if agrees else 'incorrect_operands_and_operation'
    elif not correct:
        error = 'incorrect_operation'
    result.update(valid=valid, answer=answer if valid else None, correct=correct, error=error,
                  left=str(left) if left_valid else None, right=str(right) if right_valid else None,
                  left_exact=left_exact, right_exact=right_exact, evidence_valid=evidence_valid,
                  both_exact=both_exact, strict=both_exact and correct, agrees_with_written=agrees)
    return result


def _counts(rows):
    counts = dict(total=len(rows), valid=sum(r['valid'] for r in rows),
                  correct=sum(r['correct'] for r in rows),
                  errors=dict(Counter(r['error'] for r in rows if r['error'])),
                  parse_errors=dict(Counter(e for r in rows for e in r['parse_errors'])))
    if rows and 'evidence_valid' in rows[0]:
        for field in ('evidence_valid', 'both_exact', 'strict'):
            counts[field] = sum(r[field] for r in rows)
        counts['agreement_eligible'] = sum(r['agrees_with_written'] is not None for r in rows)
        counts['agrees_with_written'] = sum(r['agrees_with_written'] is True for r in rows)
    return counts


def _pairs(pairs, scores):
    counts = dict(total=0, both_valid=0, both_correct=0, changed=0, stable=0)
    for first, second in pairs:
        a, b = scores[first['id']], scores[second['id']]
        counts['total'] += 1
        counts['both_correct'] += a['correct'] and b['correct']
        if a['valid'] and b['valid']:
            counts['both_valid'] += 1
            counts['changed' if a['answer'] != b['answer'] else 'stable'] += 1
    return counts


_BITS = (0, 1)
_OPS = ('mean', 'delta')


def _core(rows, scores):
    grid = {(r['window'], r['interior'], r['endpoints'], r['op']): r for r in rows}
    windows = sorted({r['window'] for r in rows})
    if (len(windows) != 4 or len(grid) != len(rows)
            or set(grid) != set(product(windows, _BITS, _BITS, _OPS))):
        raise ValueError('incomplete or duplicate core truth table: expected four windows with eight cases each')
    by_op = {op: _counts([scores[r['id']] for r in rows if r['op'] == op]) for op in _OPS}
    axes = {op: {} for op in _OPS}
    for op, axis in product(_OPS, ('interior', 'endpoints')):
        expected_change = (op == 'mean') == (axis == 'interior')
        pairs = []
        for w, fixed in product(windows, _BITS):
            a, b = ((grid[w, x, fixed, op] for x in _BITS) if axis == 'interior'
                    else (grid[w, fixed, x, op] for x in _BITS))
            if (a['gold'] != b['gold']) != expected_change:
                raise ValueError(f'inconsistent core truth table for {w}, {op}, {axis}')
            pairs.append((a, b))
        axes[op][axis] = dict(expected_change=expected_change, **_pairs(pairs, scores))
    expression = {'gold_flips': [], 'gold_same': []}
    for w, i, e in product(windows, _BITS, _BITS):
        a, b = (grid[w, i, e, op] for op in _OPS)
        expression['gold_flips' if a['gold'] != b['gold'] else 'gold_same'].append((a, b))
    complete = dict(total=len(windows), correct_8_of_8=0, strict_8_of_8=0)
    for w in windows:
        world = [scores[grid[w, i, e, op]['id']] for i, e, op in product(_BITS, _BITS, _OPS)]
        complete['correct_8_of_8'] += all(r['correct'] for r in world)
        complete['strict_8_of_8'] += all(r['strict'] for r in world)
    return dict(by_op=by_op, axes=axes, expression_pairs={k: _pairs(v, scores) for k, v in expression.items()},
                windows=complete)


def _permutation(rows, core, scores):
    refs = [r['reference_id'] for r in rows]
    if len(set(refs)) != len(refs) or None in refs:
        raise ValueError('permutations must each reference a distinct core case')
    originals = {r['id']: r for r in core}
    if originals and set(refs) != set(originals):
        raise ValueError('permutations must cover every core case exactly once')
    pairs = []
    if originals:
        for r in rows:
            ref = originals[r['reference_id']]
            if any(ref[k] != r[k] for k in ('window', 'op', 'interior', 'endpoints', 'predicate', 'gold', 'left', 'right')):
                raise ValueError(f"permutation disagrees with reference for {r['id']}")
            pairs.append((ref, r))
    return dict(without_reference=len(rows) - len(pairs), **_pairs(pairs, scores))


def _scalar(rows, scores):
    families = defaultdict(dict)
    for r in rows:
        key = (r['order'], r['predicate'])
        if key in families[r['pair']]:
            raise ValueError(f"duplicate scalar case for {r['pair']}, {key}")
        families[r['pair']][key] = r
    complements, swaps, ties = [], [], []
    for family, grid in families.items():
        first = next(iter(grid.values()))
        tie = Decimal(first['left']) == Decimal(first['right'])
        orders = (0,) if tie else _BITS
        if set(grid) != set(product(orders, ('gt', 'le'))):
            raise ValueError(f'incomplete scalar control family {family}')
        for order in orders:
            gt, le = grid[order, 'gt'], grid[order, 'le']
            if gt['gold'] == le['gold'] or (gt['left'], gt['right']) != (le['left'], le['right']):
                raise ValueError(f'inconsistent scalar complements for {family}')
            complements.append((gt, le))
        if tie:
            ties.extend(scores[r['id']] for r in grid.values())
        else:
            for pred in ('gt', 'le'):
                a, b = grid[0, pred], grid[1, pred]
                if a['gold'] == b['gold'] or (a['left'], a['right']) != (b['right'], b['left']):
                    raise ValueError(f'inconsistent scalar swap for {family}')
                swaps.append((a, b))
    return dict(complements=_pairs(complements, scores), swaps=_pairs(swaps, scores), ties=_counts(ties),
                by_predicate={p: _counts([scores[r['id']] for r in rows if r['predicate'] == p]) for p in ('gt', 'le')})


def _index(rows, label):
    indexed = {r['id']: r for r in rows}
    if len(indexed) != len(rows):
        raise ValueError(f'duplicate {label} id')
    return indexed


def summarize(golds: list[dict], predictions: list[dict]) -> dict:
    """Join on request ID and retain every planned case in its applicable denominators."""
    expected, actual = _index(golds, 'gold'), _index(predictions, 'prediction')
    unexpected = actual.keys() - expected.keys()
    if unexpected:
        raise ValueError(f'unexpected prediction ids: {sorted(unexpected)}')
    by_kind = defaultdict(list)
    scores = {}
    missing = []
    for key, gold in expected.items():
        if gold['kind'] not in ('core', 'point', 'permutation', 'scalar'):
            raise ValueError(f"unknown case kind {gold['kind']!r}")
        by_kind[gold['kind']].append(gold)
        row = grade(gold, actual[key]['completion'] if key in actual else '')
        if key not in actual:
            missing.append(key)
            row.update(error='missing_prediction', format_kind='missing_prediction', parse_errors=[])
        scores[key] = row
    result = dict(by_id=scores, missing_ids=missing,
                  by_kind={k: _counts([scores[r['id']] for r in rows]) for k, rows in by_kind.items()})
    if 'core' in by_kind:
        result['core'] = _core(by_kind['core'], scores)
    if 'permutation' in by_kind:
        result['permutation'] = _permutation(by_kind['permutation'], by_kind.get('core', []), scores)
    if 'scalar' in by_kind:
        result['scalar'] = _scalar(by_kind['scalar'], scores)
    if 'point' in by_kind:
        points = by_kind['point']
        errors = [scores[r['id']]['numeric_error'] for r in points if scores[r['id']]['numeric_error'] is not None]
        result['point'] = dict(**result['by_kind']['point'], numeric_pairs=len(errors), mae=mean(errors) if errors else None,
                               gold_missing=sum(r['gold'] is None for r in points),
                               returned_missing=sum(scores[r['id']]['valid'] and scores[r['id']]['answer'] is None for r in points))
    return result
