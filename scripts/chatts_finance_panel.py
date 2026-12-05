"""Frozen full-panel finance questions and scoring for unprimed ChatTS responses."""
from datetime import date
from decimal import Decimal
import json
from math import isfinite
from pathlib import Path
from random import Random
import re

import numpy as np

from scripts.qwen_cell_binding_data import binding_scenes


def _case(day, task, variant, question_index, question, dates, assets, values, gold, source,
          coords, operands=()):
    return dict(id=f'{day}/{task}/{variant}/{question_index}', day=day, task=task, variant=variant,
                question_index=question_index, question=question, dates=dates, assets=assets,
                values=values, gold=gold, operands=operands, coords=coords, source=source,
                units='percentage points')


def _trend_columns(base, day, seed):
    delta = base[-1] - base[0]
    eligible = np.flatnonzero(np.isfinite(delta) & (delta != 0)).tolist()
    rng = Random(f'{seed}:{day}:endpoint trend')
    rng.shuffle(eligible)
    if eligible:
        first = eligible[0]
        for second in eligible[1:]:
            if (delta[first] > 0) != (delta[second] > 0):
                return first, second
    raise ValueError(f'no naturally observed opposite endpoint directions for {day}')


def _source_return(raw):
    # Read the original percentage-point amount at its published precision, before model scaling.
    return None if np.isnan(raw) else round(float(raw), 2)


def finance_cases(panel_dir, seed=741) -> list[dict]:
    """Build 72 cases with intact date and industry axes. Coordinates and gold are scorer-only."""
    panel_dir = Path(panel_dir)
    # The binding loader verifies the NPZ SHA, units, all axes, dtype, and every observed bit.
    scenes = binding_scenes(panel_dir, seed)[:4]
    groups = json.loads((panel_dir / 'panel.json').read_text(encoding='utf-8'))['groups']
    with np.load(panel_dir / 'panel.npz', allow_pickle=False) as archive:
        values = archive['values']
    values.flags.writeable = False
    levels = {g['day']: i for i, g in enumerate(groups) if g['task'] == 'level'}
    correlations = sorted((g['day'], i) for i, g in enumerate(groups) if g['task'] == 'correlation')
    if len({day for day, _ in correlations}) != len(levels) or len(correlations) != len(levels):
        raise ValueError('expected one archived correlation group per day')

    cases = []
    for day, index in correlations[:4]:
        group = groups[index]
        dates = tuple(map(date.fromisoformat, group['dates']))
        assets = tuple(group['assets'])
        for variant, matrix in enumerate(values[index]):
            for q, question in enumerate(group['questions']):
                cases.append(_case(day, 'correlation', variant, q, question, dates, assets, matrix,
                                   group['gold'][variant][q], 'archived correlation group', {}))

        # Level variant zero preserves the original returns before any counterfactual swaps.
        base = values[levels[day], 0]
        columns = _trend_columns(base, day, seed)
        swapped = base.copy()
        swapped[:, columns] = base[:, columns[::-1]]
        swapped.flags.writeable = False
        for variant, matrix in enumerate((base, swapped)):
            for q, column in enumerate(columns):
                question = f'Did the final trading day return exceed the first trading day return for {assets[column]}?'
                first, last = (0, column), (len(dates) - 1, column)
                cases.append(_case(day, 'trend', variant, q, question, dates, assets, matrix,
                                   bool(matrix[last] > matrix[first]), 'archived level base, whole-column swap',
                                   dict(first=first, last=last)))

    for scene in scenes:
        candidates = scene.targets['compare']
        anchor = scene.targets['anchor']
        for variant, matrix in enumerate(scene.values):
            for q, left in enumerate(candidates):
                cases.append(_case(scene.day, 'compare', variant, q, scene.questions['compare'][q],
                                   scene.dates, scene.assets, matrix, scene.gold['compare'][variant][q],
                                   'archived binding scene', dict(left=left, right=anchor),
                                   (_source_return(matrix[left]), _source_return(matrix[anchor]))))
            for q, cell in enumerate((candidates[0], *scene.targets['missing'])):
                row, column = cell
                question = f'What is the return for {scene.assets[column]} on {scene.dates[row].isoformat()}?'
                cases.append(_case(scene.day, 'readback', variant, q, question, scene.dates, scene.assets,
                                   matrix, _source_return(matrix[cell]), 'archived binding scene', dict(value=cell)))
    return cases


_INVALID = object()


def _unique_fields(pairs):
    fields = {}
    for key, value in pairs:
        fields[key] = _INVALID if key in fields else value
    return fields


def _reject_constant(token):
    raise ValueError(f'{token} is not JSON')


_DECODER = json.JSONDecoder(parse_float=Decimal, parse_int=Decimal, object_pairs_hook=_unique_fields,
                            parse_constant=_reject_constant)
_FINAL_BOOL = re.compile(r'^[ \t]*(?P<wrap>\*\*|`|)(true|false)(?P=wrap)[.]?[ \t]*\Z', re.I | re.M)


def _final_response(text, allow_boolean):
    # Some decoders start inside a thinking block and emit only its closing tag.
    text = re.sub(r'<think>.*?(?:</think>|\Z)', '\n', text, flags=re.I | re.S)
    text = re.split(r'</think>', text, flags=re.I)[-1]
    text = re.sub(r'^[ \t]*```(?:json)?[ \t]*$', '', text, flags=re.I | re.M).rstrip()
    obj, end, kind = {}, 0, 'unparsed'
    stack = []
    # Frame outer containers first. A complete inner object in an unfinished answer is not a reply.
    for token in re.finditer(r'"(?:\\.|[^"\\\n])*"|[][{}]', text):
        char = token.group()
        if char in ('{', '['):
            if not stack:
                start = token.start()
            stack.append('}' if char == '{' else ']')
        elif char in ('}', ']') and stack:
            if char != stack.pop():
                stack.clear()
                continue
            if not stack:
                try:
                    last = _DECODER.decode(text[start:token.end()])
                except (ValueError, ArithmeticError, RecursionError):
                    continue
                end = token.end()
                obj = last if isinstance(last, dict) else {}
                kind = 'json' if isinstance(last, dict) else 'invalid_schema'
    if allow_boolean and not stack and (match := _FINAL_BOOL.search(text)) and match.start() >= end:
        return {'answer': match.group(2).lower() == 'true'}, 'standalone_boolean'
    return obj, kind


def _number(value):
    return isinstance(value, Decimal) and value.is_finite() and isfinite(float(value))


def score_response(case, text):
    """Read the final answer before consulting the source. Boolean and operand scores are independent."""
    task = case['task']
    obj, kind = _final_response(text, allow_boolean=task != 'readback')
    if task == 'readback':
        value = obj.get('value', _INVALID)
        numeric = _number(value)
        valid = numeric or value is None
        gold = case['gold']
        error = None
        numeric_error = None
        if not valid:
            error = 'invalid_answer'
        elif value is None and gold is not None:
            error = 'number_returned_as_missing'
        elif numeric and gold is None:
            error = 'missing_returned_as_number'
        elif numeric:
            expected = Decimal(str(gold))
            numeric_error = float(abs(value - expected))
            if value != expected:
                error = 'incorrect_value'
        return dict(answer=float(value) if numeric else None, valid=valid, correct=error is None,
                    format_kind=kind, numeric_error=numeric_error, error=error)

    answer = obj.get('answer')
    valid = isinstance(answer, bool)
    correct = valid and answer == case['gold']
    error = None if correct else ('incorrect_answer' if valid else 'invalid_answer')
    result = dict(answer=answer if valid else None, valid=valid, correct=correct, format_kind=kind, error=error)
    if task == 'compare':
        left, right = obj.get('left'), obj.get('right')
        left_valid, right_valid = _number(left), _number(right)
        evidence_valid = left_valid and right_valid
        gold_left, gold_right = case['operands']
        both = evidence_valid and left == Decimal(str(gold_left)) and right == Decimal(str(gold_right))
        agrees = answer == (left > right) if valid and evidence_valid else None
        if valid:
            if not evidence_valid:
                error = 'invalid_evidence'
            elif not both:
                error = 'incorrect_operands' if agrees else 'incorrect_operands_and_operation'
            elif not agrees:
                error = 'incorrect_operation'
        result.update(left=float(left) if left_valid else None, right=float(right) if right_valid else None,
                      evidence_valid=evidence_valid, both_exact=both, strict=both and correct,
                      agrees_with_written=agrees, error=error)
    return result
