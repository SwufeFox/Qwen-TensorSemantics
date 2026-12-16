"""Evaluate Qwen responses on frozen perception cases with native thinking by default.

GPU: python -m scripts.qwen_perception_eval --base9 PATH --data DATA --split test
     --arms facts,text,blank,soft --adapter PATH --out OUT
Use --arm NAME for a single run directly in OUT. With --arms, each arm has a
subdirectory and comparison.json joins them. Each predictions.jsonl contains
verbatim responses, decoded raw text (including EOS), IDs and generation stops.
CPU: python -m scripts.qwen_perception_eval score --data DATA --split test
     --predictions facts=PATH soft=PATH --out OUT
CPU scoring uses the complete selected split even with a partial prediction file.
"""
import argparse
from collections import defaultdict
from contextlib import nullcontext
from functools import lru_cache
from hashlib import file_digest
from itertools import combinations
import json
from pathlib import Path
import re
import sys
from time import perf_counter

from tensor_semantics.protocol import panel_axis_labels


ARMS = ('facts', 'text', 'blank', 'soft', 'place', 'coefficients', 'place_blank')
BOOL_TOKENS = 24
# General-task thinking settings from the pinned Qwen3.5-9B model card.
THINKING_SAMPLING = dict(temperature=1.0, top_k=20, top_p=0.95, min_p=0.0,
                         presence_penalty=1.5, repetition_penalty=1.0)
BOOL_INSTRUCTION = '\nAnswer with true or false.'
EVIDENCE_TOKENS = 224
EVIDENCE_INSTRUCTION = ('\nBriefly identify the observations that bear on the question, then reason from them. '
                        'End with a separate line reading Answer: true or Answer: false.')
CASE_FIELDS = ('id', 'scene', 'world', 'family', 'question', 'gold')
BOOL_WORD = re.compile(r'(?:the answer is\s+|answer\s*:\s*)?(true|false|yes|no)\b', re.I)


def _digest(path):
    with Path(path).open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def _jsonl(path):
    with Path(path).open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def _line(stream, value):
    stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')


def _indexed(rows, key, label):
    index = {}
    for row in rows:
        identity = key(row)
        if identity in index:
            raise ValueError(f'duplicate {label}: {identity!r}')
        index[identity] = row
    return index


def load_split(directory, split, limit_scenes=None):
    cases_path = directory / f'{split}.cases.jsonl'
    objects_path = directory / f'{split}.objects.jsonl'
    objects = _indexed(_jsonl(objects_path), lambda r: (r['scene'], r['world']), 'object')
    cases = _jsonl(cases_path)
    _indexed(cases, lambda r: r['id'], 'case id')
    _indexed(cases, lambda r: (r['scene'], r['world'], r['family'], r['question']), 'case')
    if limit_scenes is not None:
        if limit_scenes <= 0:
            raise ValueError('limit-scenes must be positive')
        selected = set(list(dict.fromkeys(scene for scene, _ in objects))[:limit_scenes])
        objects = {k: v for k, v in objects.items() if k[0] in selected}
        cases = [r for r in cases if r['scene'] in selected]
    for case in cases:
        if case['gold'] is not None and type(case['gold']) is not bool:
            raise ValueError(f"expected bool or null gold for {case['id']!r}")
        obj = objects[case['scene'], case['world']]['obj']
        kind = 'fields' if 'fields' in obj else obj['kind']
        field_axis = f"{len(obj['fields'])}x" if kind == 'fields' else ''
        case['kind'] = kind
        row_labels, column_labels = panel_axis_labels(obj)
        case['shape'] = f"{kind}:{field_axis}{len(row_labels)}x{len(column_labels)}"
    hashes = {p.name: _digest(p) for p in (cases_path, objects_path)}
    manifest = directory / 'design.json'
    if manifest.is_file():
        declared = json.loads(manifest.read_text(encoding='utf-8')).get('sha256', {})
        for filename, actual in hashes.items():
            if filename in declared and declared[filename] != actual:
                raise ValueError(f'{filename} does not match the frozen design digest')
        hashes[manifest.name] = _digest(manifest)
    return cases, objects, hashes


def parse_boolean(response, answer_style='direct'):
    """Independent of gold and evidence. Keep abstentions and ambiguous text invalid."""
    text = response.strip()
    if answer_style == 'evidence':
        lines = text.replace('**', '').replace('`', '').splitlines()
        final = re.fullmatch(r'\s*(?:final\s+)?answer\s*:\s*(true|false)\s*[.!]?\s*', lines[-1], re.I) if lines else None
        if final:
            return final[1].lower() == 'true', 'final_boolean'
        if len(lines) > 1:
            return None, 'invalid'
    if re.fullmatch(r'(true|false)', text, re.I):
        return text.lower() == 'true', 'bare_boolean'
    try:
        value = json.loads(text, object_pairs_hook=list) if text.startswith('{') else None
    except ValueError:
        value = None
    if isinstance(value, list) and len(value) == 1 and value[0][0] == 'answer' and type(value[0][1]) is bool:
        return value[0][1], 'json_boolean'
    # Accept explicit answers such as 'Yes.' and 'False. The value fell.'
    # Avoid guessing from an explanation, or resolving conflicting answer words.
    plain = text.replace('**', '').replace('`', '')
    match = BOOL_WORD.match(plain)
    if match:
        tail = plain[match.end():].strip()
        if not tail or tail[0] in '.,!:;—' or re.match(r'(because|since)\b', tail, re.I):
            answer = match[1].lower() in ('true', 'yes')
            opposite = r'\bfalse\b|\bno\s*(?:$|[.,!?;—:])' if answer else r'\btrue\b|\byes\b'
            if not re.search(opposite, tail, re.I):
                return answer, 'explicit_boolean'
    return None, 'invalid'


def score_rows(cases, predictions, arm=None):
    """Join by case ID and rescore response text. Missing predictions stay in order."""
    planned = _indexed(cases, lambda r: r['id'], 'case id')
    actual = _indexed(predictions, lambda r: r['id'], 'prediction id')
    unexpected = actual.keys() - planned.keys()
    if unexpected:
        raise ValueError(f'unexpected prediction ids: {sorted(unexpected)}')
    rows = []
    for case in cases:
        pred = actual.get(case['id'])
        if pred is not None:
            for field in (*CASE_FIELDS, 'kind', 'shape'):
                if field in pred and field in case and (pred[field] != case[field] or type(pred[field]) is not type(case[field])):
                    raise ValueError(f"{field} disagrees for {case['id']!r}")
            if arm is not None and 'arm' in pred and pred['arm'] != arm:
                raise ValueError(f"arm disagrees for {case['id']!r}")
            if not isinstance(pred.get('response'), str):
                raise ValueError(f"missing response string for {case['id']!r}")
        row = dict(pred or {}, **{k: case[k] for k in CASE_FIELDS})
        row.update(kind=case.get('kind'), shape=case.get('shape'), missing_prediction=pred is None)
        if arm is not None:
            row['arm'] = arm
        if pred is None:
            row.update(response=None, raw_text=None, token_ids=None, stop_reason='missing_prediction')
        if case['gold'] is None:
            row.update(answer=None, correct=None, format='missing_prediction' if pred is None else 'open')
        else:
            answer, fmt = ((None, 'missing_prediction') if pred is None else
                           parse_boolean(pred['response'], pred.get('answer_style', 'direct')))
            if pred is not None and 'decision_text' in pred:
                if answer is not None or pred.get('answer_style') != 'evidence':
                    raise ValueError('a final decision can only complete an unanswered evidence response')
                answer, fmt = parse_boolean(pred['decision_text'])
                if answer is not None:
                    fmt = 'completed_boolean'
            row.update(answer=answer, format=fmt, correct=answer is case['gold'])
        rows.append(row)
    return rows


def _counts(rows):
    bools = [r for r in rows if r['gold'] is not None]
    correct = sum(r['correct'] for r in bools)
    return dict(total=len(rows), boolean=len(bools), correct=correct,
                accuracy=correct / len(bools) if bools else None,
                invalid=sum(r['format'] == 'invalid' for r in bools),
                wrong_polarity=sum(r['answer'] is not None and not r['correct'] for r in bools),
                boolean_missing=sum(r['missing_prediction'] for r in bools),
                open=len(rows) - len(bools), open_missing=sum(r['missing_prediction'] for r in rows if r['gold'] is None),
                truncated=sum(r.get('stop_reason') == 'length' for r in rows),
                open_truncated=sum(r.get('stop_reason') == 'length' for r in rows if r['gold'] is None))


def _groups(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    return groups


def _paired(rows):
    groups = _groups((r for r in rows if r['gold'] is not None), lambda r: (r['scene'], r['family'], r['question']))
    def counts():
        return dict(total=0, both_parsed=0, both_correct=0)
    pair_counts = {'flip': counts(), 'invariance': counts()}
    by_worlds = {}
    group_total = group_correct = singletons = 0
    for group in groups.values():
        if len({r['world'] for r in group}) != len(group):
            raise ValueError('duplicate world within a matched question')
        if len(group) < 2:
            singletons += 1
            continue
        group_total += 1
        group_correct += all(r['correct'] for r in group)
        for a, b in combinations(group, 2):
            relation = 'flip' if a['gold'] != b['gold'] else 'invariance'
            worlds = tuple(sorted((a['world'], b['world'])))
            if worlds not in by_worlds:
                by_worlds[worlds] = {'flip': counts(), 'invariance': counts()}
            for bucket in (pair_counts[relation], by_worlds[worlds][relation]):
                bucket['total'] += 1
                bucket['both_parsed'] += a['answer'] is not None and b['answer'] is not None
                bucket['both_correct'] += a['correct'] and b['correct']
    return dict(**pair_counts, by_worlds=[dict(worlds=list(k), **v) for k, v in sorted(by_worlds.items())],
                full_question_groups=dict(total=group_total, all_correct=group_correct, unmatched_singletons=singletons))


def summarize(rows):
    result = dict(overall=_counts(rows), paired=_paired(rows),
                  format_counts={k: len(g) for k, g in _groups(rows, lambda r: r['format']).items()})
    for field in ('family', 'shape'):
        result['by_' + field] = {key: dict(**_counts(group), paired=_paired(group))
                                 for key, group in _groups(rows, lambda r: r[field]).items()}
    bools = [r for r in rows if r['gold'] is not None]
    completed = [r for r in bools if 'decision_text' in r]
    if completed:
        result['final_decision'] = dict(requested=len(completed), valid=sum(r['answer'] is not None for r in completed),
                                        correct=sum(r['correct'] for r in completed),
                                        first_pass_correct=sum(r['correct'] for r in bools if 'decision_text' not in r))
    for field, key in (('full_scenes', lambda r: r['scene']), ('full_objects', lambda r: (r['scene'], r['world']))):
        groups = _groups(bools, key)
        result[field] = dict(total=len(groups), all_correct=sum(all(r['correct'] for r in g) for g in groups.values()))
    return result


def compare_arms(scored):
    """Paired 2x2 tables over every planned Boolean, including missing/invalid answers."""
    indexes = {name: _indexed(rows, lambda r: r['id'], 'scored id') for name, rows in scored.items()}
    tables = []
    for ref in ('facts', 'text'):
        if ref not in indexes:
            continue
        for arm, target in indexes.items():
            if arm == ref:
                continue
            reference = indexes[ref]
            if reference.keys() != target.keys():
                raise ValueError('arm coverage differs: join each arm to the full cases with score_rows first')
            def table(rows):
                yes = [r for r in rows if reference[r['id']]['correct']]
                no = [r for r in rows if not reference[r['id']]['correct']]
                def conditional(g):
                    return dict(total=len(g), target_correct=sum(r['correct'] for r in g),
                                target_failed=sum(not r['correct'] for r in g),
                                target_missing=sum(r['missing_prediction'] for r in g),
                                target_invalid=sum(r['format'] == 'invalid' for r in g))
                return dict(total=len(rows), reference_success=conditional(yes), reference_failure=conditional(no),
                            reference_invalid=sum(reference[r['id']]['format'] == 'invalid' for r in rows),
                            reference_missing=sum(reference[r['id']]['missing_prediction'] for r in rows))
            for identity, row in target.items():
                if any(row[k] != reference[identity][k] for k in CASE_FIELDS):
                    raise ValueError(f'mismatched case in cross-arm comparison: {identity!r}')
            bools = [r for r in target.values() if r['gold'] is not None]
            by_family = {k: table(g) for k, g in _groups(bools, lambda r: r['family']).items()}
            tables.append(dict(reference=ref, target=arm, overall=table(bools), by_family=by_family))
    return tables


def question_suffix(question, is_open, after, answer_style='direct'):
    instruction = EVIDENCE_INSTRUCTION if answer_style == 'evidence' else BOOL_INSTRUCTION
    return '\n' + question + ('' if is_open else instruction) + after


def thinking_final_start(tokenizer, ids):
    """Return the first final-answer position, or None while reasoning is unclosed."""
    close = tokenizer.convert_tokens_to_ids('</think>')
    if close is None or close == tokenizer.unk_token_id:
        raise ValueError('expected a native Qwen thinking delimiter')
    try:
        return ids.index(close) + 1
    except ValueError:
        return None


def _end_tokens(*values):
    result = set()
    for ids in values:
        if ids is not None:
            result.update([ids] if isinstance(ids, int) else ids)
    return result


def generation_end_ids(lm, tokenizer):
    return _end_tokens(tokenizer.eos_token_id, lm.config.eos_token_id, lm.generation_config.eos_token_id)


def _prefill(lm, prefix, suffix_ids, use_cache):
    import torch
    prompt = prefix
    if len(suffix_ids):
        ids = torch.as_tensor(suffix_ids, device=prefix.device, dtype=torch.long)
        prompt = torch.cat((prefix, lm.get_input_embeddings()(ids)))
    return lm.model(inputs_embeds=prompt[None], use_cache=use_cache)


def generation_budget(lm, used, requested=None):
    """Count the complete prompt, including inserted tensor positions and chat markup."""
    room = lm.config.max_position_embeddings - used
    if room <= 0:
        raise ValueError('no native context remains after the complete prompt')
    if requested is not None and requested <= 0:
        raise ValueError('requested generation budget must be positive')
    return room if requested is None else min(room, requested)


def _sample_next(logits, penalties):
    import torch
    scores = logits.float() - penalties
    # Temperature 1, min_p 0 and repetition penalty 1 require no transformations.
    top, indices = scores.topk(min(THINKING_SAMPLING['top_k'], scores.size(-1)), dim=-1)
    probabilities = top.softmax(dim=-1)
    outside = probabilities.cumsum(dim=-1) - probabilities >= THINKING_SAMPLING['top_p']
    selected = torch.multinomial(probabilities.masked_fill_(outside, 0), 1)
    ids = indices.gather(1, selected)
    penalties.scatter_(1, ids, THINKING_SAMPLING['presence_penalty'])
    return ids[:, 0]


def _decode(lm, output, tails, cap, eos, *, on_first=None, sample=False):
    import torch
    state, hidden = output.past_key_values, output.last_hidden_state[:, -1]
    head = lm.get_output_embeddings()
    generated = [[] for _ in tails]
    done = [False] * len(tails)
    if sample and (len(tails) != 1 or tails[0]):
        raise ValueError('native sampling requires one complete prompt per cache')
    penalties = None
    if cap is None:
        used = state.get_seq_length()
        limits = [generation_budget(lm, used + len(tail)) for tail in tails]
    else:
        limits = [cap] * len(tails)
    # Longer branches consume their remaining suffix before recording an answer.
    for step in range(max(len(tail) + limit for tail, limit in zip(tails, limits, strict=True))):
        active = [i for i, tail in enumerate(tails) if step >= len(tail) and not done[i]]
        if active:
            logits = head(hidden if len(active) == len(tails) else hidden[active])
            if step == 0 and on_first is not None:
                on_first(logits)
            if sample:
                if penalties is None:
                    penalties = torch.zeros_like(logits, dtype=torch.float32)
                tokens = _sample_next(logits, penalties)
            else:
                tokens = logits.argmax(dim=-1)
            for i, token in zip(active, tokens.tolist(), strict=True):
                generated[i].append(token)
                done[i] = token in eos or len(generated[i]) == limits[i]
        if all(done):
            break
        inputs = [tail[step] if step < len(tail) else generated[i][-1] for i, tail in enumerate(tails)]
        ids = torch.tensor(inputs, device=hidden.device, dtype=torch.long)[:, None]
        output = lm.model(input_ids=ids, past_key_values=state, use_cache=True)
        state, hidden = output.past_key_values, output.last_hidden_state[:, -1]
    return generated


def greedy(lm, prefix, suffix_ids=(), *, eos_token_ids=None, max_new_tokens=None):
    """Native greedy IDs including EOS. Prefix is [tokens, hidden] on the LM device.

    A complete conversation prompt may be supplied entirely in prefix. Otherwise
    append the given tokenized chat suffix. No answer-format instruction is added.
    """
    import torch
    if prefix.ndim != 2 or not (len(prefix) or len(suffix_ids)):
        raise ValueError('expected a 2-D prefix and at least one input token')
    if max_new_tokens == 0:
        return []
    max_new_tokens = generation_budget(lm, len(prefix) + len(suffix_ids), max_new_tokens)
    eos = (_end_tokens(lm.config.eos_token_id, lm.generation_config.eos_token_id) if eos_token_ids is None
           else _end_tokens(eos_token_ids))
    with torch.inference_mode():
        out = _prefill(lm, prefix, suffix_ids, use_cache=True)
        return _decode(lm, out, [[]], max_new_tokens, eos)[0]


class _CacheUnavailable(Exception):
    pass


def decoder_context(lm, language, numeric_checkpoint):
    if language is None:
        from scripts.qwen_reader_attribution import without_adapters
        return without_adapters(lm)
    from scripts.qwen_perception_grounded import load_language
    expected = _digest(numeric_checkpoint) if numeric_checkpoint is not None else None
    return nullcontext(load_language(lm, language, expected_numeric_sha=expected))


class _Runner:
    def __init__(self, lm, tok, device, batch_size, answer_style, open_tokens, *, thinking=True,
                 record_first_tokens=()):
        import torch
        from tensor_semantics.qwen import chat_frame
        self.torch = torch
        self.lm, self.tok, self.device, self.batch_size = lm, tok, device, batch_size
        self.answer_style = answer_style
        self.bool_tokens = None if thinking else (EVIDENCE_TOKENS if answer_style == 'evidence' else BOOL_TOKENS)
        self.open_tokens = open_tokens
        self.embedding = lm.get_input_embeddings()
        self.head = lm.get_output_embeddings()
        self.thinking = thinking
        self.before, self.after = chat_frame(tok, thinking=thinking)
        self.encode = lru_cache(maxsize=8192)(lambda text: tok.encode(text, add_special_tokens=False))
        self.eos = generation_end_ids(lm, tok)
        self.first_tokens = {}
        for token in record_first_tokens:
            ids = self.encode(token)
            if len(ids) != 1:
                raise ValueError(f'expected a single vocabulary token for {token!r}')
            self.first_tokens[token] = ids[0]

    def suffix(self, case):
        is_open = case['gold'] is None
        return self.encode(question_suffix(case['question'], is_open, self.after, self.answer_style))

    def ids(self, values):
        return self.torch.tensor(values, device=self.device, dtype=self.torch.long)

    def now(self):
        self.torch.cuda.synchronize(self.device)
        return perf_counter()

    def prefix(self, record, arm, adapter):
        if arm == 'facts':
            return self.embedding(self.ids(self.encode(self.before + record['facts'])))
        from scripts.qwen_perception_interface import render_object
        return render_object(record['obj'], self.tok, arm, adapter=adapter, embedding=self.embedding, before=self.before)

    def cached(self, prefix, suffixes, cases, timings):
        from scripts.qwen_cell_binding import branch_cache
        began = self.now()
        state = self.lm.model(inputs_embeds=prefix[None], use_cache=True).past_key_values
        timings['input_seconds'] += self.now() - began
        answers = [None] * len(cases)
        for is_open, members in _groups(range(len(cases)), lambda i: cases[i]['gold'] is None).items():
            members.sort(key=lambda i: len(suffixes[i]))
            for offset in range(0, len(members), self.batch_size):
                chunk = members[offset:offset + self.batch_size]
                began = self.now()
                try:
                    branch = branch_cache(state, len(chunk), self.device)
                except (AttributeError, TypeError, NotImplementedError) as e:
                    raise _CacheUnavailable(str(e)) from e
                width = len(suffixes[chunk[0]])
                inputs = self.ids([suffixes[i][:width] for i in chunk])
                # The pinned hybrid model continues its convolution and recurrent
                # states on single-token steps. A multi-token cached suffix can
                # enter its fresh-prefill path and discard the linear-prefix state.
                for pos in range(width):
                    result = self.lm.model(input_ids=inputs[:, pos:pos + 1], past_key_values=branch, use_cache=True)
                    branch = result.past_key_values
                started_decode = self.now()
                timings['input_seconds'] += started_decode - began
                tails = [suffixes[i][width:] for i in chunk]
                timings['suffix_tokens_interleaved_with_generation'] += sum(map(len, tails))
                tokens = _decode(self.lm, result, tails, self.open_tokens if is_open else self.bool_tokens, self.eos)
                timings['generation_seconds'] += self.now() - started_decode
                for i, ids in zip(chunk, tokens, strict=True):
                    answers[i] = ids
                del result, branch
        return answers

    def independent(self, prefix, suffixes, cases, timings):
        answers = []
        scores = [] if self.first_tokens else None

        def record(logits):
            logps = logits[0].float().log_softmax(-1)
            scores.append(dict(zip(self.first_tokens, logps[list(self.first_tokens.values())].tolist(), strict=True)))

        for suffix, case in zip(suffixes, cases, strict=True):
            began = self.now()
            requested = self.open_tokens if case['gold'] is None else self.bool_tokens
            cap = generation_budget(self.lm, len(prefix) + len(suffix), requested)
            out = _prefill(self.lm, prefix, suffix, use_cache=True)
            started_decode = self.now()
            timings['input_seconds'] += started_decode - began
            answers.extend(_decode(self.lm, out, [[]], cap, self.eos, sample=self.thinking,
                                   on_first=record if self.first_tokens else None))
            timings['generation_seconds'] += self.now() - started_decode
            del out
        return answers, scores

    def compact_batch(self, prefix, suffixes, cases, timings):
        answers = [None] * len(cases)
        for is_open, members in _groups(range(len(cases)), lambda i: cases[i]['gold'] is None).items():
            for start in range(0, len(members), self.batch_size):
                chunk = members[start:start + self.batch_size]
                width = min(len(suffixes[i]) for i in chunk)
                began = self.now()
                suffix = self.embedding(self.ids([suffixes[i][:width] for i in chunk]))
                prompt = self.torch.cat((prefix.expand(len(chunk), -1, -1), suffix), dim=1)
                out = self.lm.model(inputs_embeds=prompt, use_cache=True)
                started_decode = self.now()
                timings['input_seconds'] += started_decode - began
                tails = [suffixes[i][width:] for i in chunk]
                timings['suffix_tokens_interleaved_with_generation'] += sum(map(len, tails))
                generated = _decode(self.lm, out, tails, self.open_tokens if is_open else self.bool_tokens, self.eos)
                timings['generation_seconds'] += self.now() - started_decode
                for i, ids in zip(chunk, generated, strict=True):
                    answers[i] = ids
        return answers

    def object_rows(self, record, cases, arm, adapter, report, prefix=None):
        timings = report['timings']
        began = self.now()
        if prefix is None:
            prefix = self.prefix(record, arm, adapter)
        suffixes = [self.suffix(c) for c in cases]
        timings['input_seconds'] += self.now() - began
        answers = scores = None
        if not self.thinking and not self.first_tokens and len(prefix) >= 2048 and len(cases) > 1 and report['cache_fallback'] is None:
            try:
                answers = self.cached(prefix, suffixes, cases, timings)
                # Spread checks across short, long and open requests when present.
                indexes = sorted(range(len(cases)), key=lambda i: len(suffixes[i]))
                selected = list(dict.fromkeys((indexes[0], indexes[-1], indexes[len(indexes) // 2])))
                began = self.now()
                for i in selected[:max(0, 3 - len(report['cache_checks']))]:
                    result = _prefill(self.lm, prefix, suffixes[i], use_cache=False)
                    top = self.head(result.last_hidden_state[0, -1]).argmax().item()
                    del result
                    cached = answers[i][0]
                    report['cache_checks'].append(dict(id=cases[i]['id'], cached=cached, uncached=top, match=cached == top))
                    if cached != top:
                        report['cache_fallback'] = 'cached and independent first tokens disagree'
                timings['cache_check_seconds'] += self.now() - began
            except (_CacheUnavailable, self.torch.cuda.OutOfMemoryError) as e:
                report['cache_fallback'] = f'{type(e).__name__}: {e}'
        if not self.thinking and not self.first_tokens and len(prefix) < 2048 and self.answer_style == 'evidence' and len(cases) > 1:
            answers = self.compact_batch(prefix, suffixes, cases, timings)
            cache_mode = 'native_batched_prefill'
        elif answers is None or report['cache_fallback'] is not None:
            if report['cache_fallback'] is not None and (answers is not None or report['independent_objects'] == 0):
                self.torch.cuda.empty_cache()
            answers, scores = self.independent(prefix, suffixes, cases, timings)
            report['independent_objects'] += 1
            cache_mode = 'independent'
        else:
            cache_mode = 'shared_object_prefix'
        rows = [self.prediction(case, arm, ids, len(prefix), len(suffix), cache_mode)
                for case, suffix, ids in zip(cases, suffixes, answers, strict=True)]
        if scores is not None:
            for row, logps in zip(rows, scores, strict=True):
                row['first_token_logps'] = logps
        return score_rows(cases, rows, arm)

    def prediction(self, case, arm, ids, prefix_length, suffix_length, cache_mode):
        def decode(tokens):
            return self.tok.decode(tokens, clean_up_tokenization_spaces=False, skip_special_tokens=False)
        stopped = ids[-1] in self.eos
        raw = decode(ids)
        body = ids[:-1] if stopped else ids
        extra = {}
        if self.thinking:
            offset = thinking_final_start(self.tok, body)
            extra['thinking_final_start'] = offset
            response = '' if offset is None else decode(body[offset:])
        else:
            response = decode(body) if stopped else raw
        return dict(id=case['id'], arm=arm, token_ids=ids, raw_text=raw,
                    response=response, stop_reason='eos' if stopped else 'length',
                    answer_style=self.answer_style, prefix_tokens=prefix_length, suffix_tokens=suffix_length,
                    cache_mode=cache_mode, **extra)

    def grouped_rows(self, objects, by_object, arm, adapter, report):
        # Every branch has its own object and recurrent state. Restrict the shared
        # prefill length so that only ordinary question tokens ever remain in a tail.
        pending = defaultdict(list)
        timings = report['timings']
        for key, cases in by_object.items():
            began = self.now()
            prefix = self.prefix(objects[key], arm, adapter)
            timings['input_seconds'] += self.now() - began
            if self.thinking or len(prefix) >= 2048:
                yield key, self.object_rows(objects[key], cases, arm, adapter, report, prefix)
                continue
            for case in cases:
                is_open = case['gold'] is None
                suffix = self.suffix(case)
                pending[is_open].append((len(prefix) + len(suffix), key, prefix, suffix, case))
        for is_open, items in pending.items():
            items.sort(key=lambda entry: entry[0])
            start = 0
            while start < len(items):
                width = items[start][0]
                end = start + 1
                while (end < min(start + self.batch_size, len(items)) and len(items[end][2]) <= width
                       and items[end][0] - width <= 48):
                    end += 1
                chunk = items[start:end]
                start = end
                cap = self.open_tokens if is_open else self.bool_tokens
                mode = 'independent'
                if report['batch_fallback'] is None:
                    began = self.now()
                    prompts, tails = [], []
                    for _, _, prefix, suffix, _ in chunk:
                        cutoff = width - len(prefix)
                        prompts.append(self.torch.cat((prefix, self.embedding(self.ids(suffix[:cutoff])))))
                        tails.append(suffix[cutoff:])
                    result = self.lm.model(inputs_embeds=self.torch.stack(prompts), use_cache=True)
                    began_decode = self.now()
                    timings['input_seconds'] += began_decode - began
                    timings['suffix_tokens_interleaved_with_generation'] += sum(map(len, tails))
                    answers = _decode(self.lm, result, tails, cap, self.eos)
                    timings['generation_seconds'] += self.now() - began_decode
                    del result, prompts
                    for (_, _, prefix, suffix, case), ids in zip(chunk, answers, strict=True):
                        if len(report['batch_checks']) >= 3:
                            break
                        began = self.now()
                        check = _prefill(self.lm, prefix, suffix, use_cache=False)
                        token = self.head(check.last_hidden_state[0, -1]).argmax().item()
                        del check
                        report['batch_checks'].append(dict(id=case['id'], independent=token, batched=ids[0]))
                        if token != ids[0]:
                            report['batch_fallback'] = 'batched and independent first tokens differ'
                        timings['cache_check_seconds'] += self.now() - began
                    mode = 'independent_objects_batched'
                if report['batch_fallback'] is not None:
                    began = self.now()
                    answers = [greedy(self.lm, prefix, suffix, eos_token_ids=self.eos, max_new_tokens=cap)
                               for _, _, prefix, suffix, _ in chunk]
                    timings['generation_seconds'] += self.now() - began
                    mode = 'independent'
                for (_, key, prefix, suffix, case), ids in zip(chunk, answers, strict=True):
                    row = self.prediction(case, arm, ids, len(prefix), len(suffix), mode)
                    yield key, score_rows([case], [row], arm)

    def finish(self, record, rows, arm, adapter):
        pending = [r for r in rows if r['gold'] is not None and parse_boolean(r['response'], 'evidence')[0] is None]
        if not pending:
            return rows
        prefix = self.prefix(record, arm, adapter)
        for row in pending:
            suffix = self.encode(question_suffix(row['question'], False, self.after, 'evidence'))
            body = row['token_ids'][:-1] if row['stop_reason'] == 'eos' else row['token_ids']
            tail = suffix + body + self.encode('\n\nAnswer:')
            started = self.now()
            ids = greedy(self.lm, prefix, tail, eos_token_ids=sorted(self.eos), max_new_tokens=8)
            stopped = ids[-1] in self.eos
            row.update(decision_ids=ids, decision_input_positions=len(prefix) + len(tail),
                       decision_stop='eos' if stopped else 'length', decision_seconds=self.now() - started,
                       decision_text=self.tok.decode(ids[:-1] if stopped else ids, skip_special_tokens=False,
                                                     clean_up_tokenization_spaces=False))
        return score_rows(rows, rows, arm)


def prior_generations(directory, cases, arm, report):
    source = directory / 'predictions.jsonl'
    summary = json.loads((directory / 'summary.json').read_text(encoding='utf-8'))
    keys = ('arm', 'split', 'data_sha256', 'adapter_sha256', 'language_sha256', 'answer_style')
    if (any(summary.get(k) != report.get(k) for k in keys) or summary['predictions_sha256'] != _digest(source)
            or summary.get('scalar_only', False) != report.get('scalar_only', False)
            or summary.get('open_thinking', False) != report.get('open_thinking', False)
            or summary['pretrained']['config_digests'] != report['pretrained']['config_digests']):
        raise ValueError('saved generation identities differ from this experiment')
    matched = score_rows(cases, _jsonl(source), arm)
    if any(r['missing_prediction'] or 'decision_text' in r for r in matched):
        raise ValueError('expected a complete first-pass generation file')
    report.update(first_pass_sha256=summary['predictions_sha256'], first_pass_seconds=summary['arm_seconds'])
    return {r['id']: r for r in matched}


def run_gpu(args):
    import torch
    import transformers
    from scripts.qwen_market_ranker import MARKET_LAYERS
    from scripts.qwen_perception_interface import LITERAL_CHECKPOINT, ObjectAdapter, load_adapter
    from tensor_semantics.qwen import MODEL_9B, REVISIONS, load_qwen, model_runtime, model_source
    arms = [args.arm] if args.arm else args.arms.split(',')
    if len(set(arms)) != len(arms) or any(a not in ARMS for a in arms):
        raise ValueError(f'expected distinct arms from {ARMS}')
    if 'place' in arms and args.codec is None:
        raise ValueError('--arm place requires --codec')
    if args.scalar_only and arms != ['soft']:
        raise ValueError('--scalar-only requires the single soft arm')
    if args.batch_size <= 0 or (args.open_tokens is not None and args.open_tokens <= 0):
        raise ValueError('batch-size and open-tokens must be positive')
    if args.thinking and (args.finish_incomplete or args.replay):
        raise ValueError('historical forced finalization requires --no-thinking')
    if (args.finish_incomplete or args.replay) and args.answer_style != 'evidence':
        raise ValueError('native finalization requires evidence-first answers')
    if args.record_first_token and (args.batch_objects or args.replay):
        raise ValueError('first-token scores require independently generated answers')
    cases, objects, hashes = load_split(args.data, args.split, args.limit_scenes)
    if not cases:
        raise ValueError('no cases selected')
    by_object = _groups(cases, lambda r: (r['scene'], r['world']))
    started = perf_counter()
    device = torch.device('cuda')
    source = model_source(args.base9, MODEL_9B)
    revision = REVISIONS[MODEL_9B]
    tok = transformers.AutoTokenizer.from_pretrained(source, revision=revision, use_fast=True)
    lm = load_qwen(source, revision, device, MARKET_LAYERS, False, attention_lora=True).requires_grad_(False).eval()
    numeric_path = (args.adapter or LITERAL_CHECKPOINT) if 'soft' in arms else None
    language_parent = numeric_path or (args.codec if 'place' in arms or 'place_blank' in arms else None)
    decoder = decoder_context(lm, args.language, language_parent)
    language_sha = _digest(args.language) if args.language is not None else None
    runner = _Runner(lm, tok, device, args.batch_size, args.answer_style, args.open_tokens,
                     thinking=args.thinking, record_first_tokens=args.record_first_token)
    identity = dict(model=MODEL_9B, requested_revision=revision, local_source=str(source),
                    loader_commit=getattr(lm.config, '_commit_hash', None), torch=torch.__version__,
                    transformers=transformers.__version__, gpu=torch.cuda.get_device_name(device),
                    config_digests={p.name: _digest(p) for name in ('config.json', 'model.safetensors.index.json',
                                                                    'tokenizer.json', 'tokenizer_config.json')
                                    if (p := Path(source) / name).is_file()})
    setup_seconds = runner.now() - started
    scored = {}
    args.out.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode(), decoder:
        for arm in arms:
            target = args.out / arm if args.arms else args.out
            torch.manual_seed(args.seed)
            target.mkdir(parents=True, exist_ok=True)
            torch.cuda.reset_peak_memory_stats(device)
            began = runner.now()
            adapter = None
            adapter_path = adapter_sha = None
            if arm == 'soft':
                adapter_path = numeric_path
                adapter_sha = _digest(adapter_path)
                adapter = load_adapter(adapter_path, device).requires_grad_(False).eval()
                if args.scalar_only:
                    if not isinstance(adapter, ObjectAdapter):
                        raise ValueError('this checkpoint has no object-context residual to ablate')
                    adapter = adapter.literal
            elif arm == 'place' or (arm == 'place_blank' and args.codec is not None):
                from scripts.qwen_perception_places import load_places
                codec = load_places(args.codec, device)
                if arm == 'place' or codec.native_notation:
                    adapter = codec
                    adapter_path = args.codec
                    adapter_sha = _digest(adapter_path)
            report = dict(arm=arm, split=args.split, limit_scenes=args.limit_scenes, data_sha256=hashes,
                          pretrained=identity, adapter_sha256=adapter_sha, adapter_path=str(adapter_path) if adapter_path else None,
                          language_sha256=language_sha,
                          scalar_only=args.scalar_only, open_thinking=runner.thinking, seed=args.seed,
                          context_length=lm.config.max_position_embeddings,
                          shared_model_setup_seconds=setup_seconds, cache_checks=[], cache_fallback=None, independent_objects=0,
                          batch_objects=args.batch_objects, batch_checks=[], batch_fallback=None,
                          answer_style=args.answer_style, max_new_tokens=dict(boolean=runner.bool_tokens, open=runner.open_tokens),
                          eos_token_ids=sorted(runner.eos),
                          decoding=THINKING_SAMPLING if runner.thinking else 'greedy',
                          batch_size=1 if runner.thinking else args.batch_size,
                          timings=dict(input_seconds=0., generation_seconds=0., cache_check_seconds=0.,
                                       suffix_tokens_interleaved_with_generation=0))
            if runner.first_tokens:
                report['first_token_ids'] = runner.first_tokens
            path = target / 'predictions.jsonl'
            prior = None
            if args.replay:
                source = args.replay / arm if args.arms else args.replay
                if source.resolve() == target.resolve():
                    raise ValueError('keep the first-pass directory separate from its finalizations')
                prior = prior_generations(source, cases, arm, report)
            rows = []
            if prior is not None:
                batches = ((key, [prior[c['id']] for c in group]) for key, group in by_object.items())
            elif args.batch_objects:
                batches = runner.grouped_rows(objects, by_object, arm, adapter, report)
            else:
                batches = ((key, runner.object_rows(objects[key], group, arm, adapter, report))
                           for key, group in by_object.items())
            with path.open('w', encoding='utf-8') as stream:
                for key, group_rows in batches:
                    if args.finish_incomplete or prior is not None:
                        group_rows = runner.finish(objects[key], group_rows, arm, adapter)
                    for row in group_rows:
                        _line(stream, row)
                    stream.flush()
                    rows.extend(group_rows)
            report.update(**summarize(rows), predictions_sha256=_digest(path), runtime=model_runtime(MODEL_9B, device),
                          arm_seconds=runner.now() - began, objects=len(by_object),
                          total_prompt_tokens=sum(r['prefix_tokens'] + r['suffix_tokens'] for r in rows),
                          total_generated_tokens=sum(len(r['token_ids']) for r in rows),
                          extra_decision_input_positions=sum(r.get('decision_input_positions', 0) for r in rows),
                          extra_decision_generated_tokens=sum(len(r.get('decision_ids', ())) for r in rows))
            _json(target / 'summary.json', report)
            scored[arm] = rows
            print('PERCEPTION_COMPLETE', arm, json.dumps(report['overall']), flush=True)
            del adapter
    if args.arms:
        _json(args.out / 'comparison.json', dict(split=args.split, data_sha256=hashes, comparisons=compare_arms(scored)))


def run_score(args):
    cases, _, hashes = load_split(args.data, args.split, args.limit_scenes)
    scored = {}
    args.out.mkdir(parents=True, exist_ok=True)
    for item in args.predictions:
        arm, sep, filename = item.partition('=')
        if not sep or arm not in ARMS or arm in scored or not filename:
            raise ValueError(f'expected distinct ARM=FILE specifications from {ARMS}')
        source = Path(filename)
        rows = score_rows(cases, _jsonl(source), arm)
        scored[arm] = rows
        target = args.out / arm
        target.mkdir(parents=True, exist_ok=True)
        with (target / 'scored.jsonl').open('w', encoding='utf-8') as stream:
            for row in rows:
                _line(stream, row)
        _json(target / 'scores.json', dict(arm=arm, split=args.split, data_sha256=hashes, limit_scenes=args.limit_scenes,
                                           predictions_sha256=_digest(source), **summarize(rows)))
    _json(args.out / 'comparison.json', dict(split=args.split, data_sha256=hashes, comparisons=compare_arms(scored)))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    score = bool(argv and argv[0] == 'score')
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--split', choices=('dev', 'test'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--limit-scenes', type=int, help='smoke only: first N scenes in frozen object-file order')
    if score:
        parser.add_argument('--predictions', nargs='+', metavar='ARM=FILE', required=True)
        run_score(parser.parse_args(argv[1:]))
    else:
        parser.add_argument('--base9', type=Path, required=True)
        arms = parser.add_mutually_exclusive_group(required=True)
        arms.add_argument('--arm', choices=ARMS)
        arms.add_argument('--arms', help='comma-separated arms sharing one model load; creates an output subdirectory per arm')
        parser.add_argument('--adapter', type=Path)
        parser.add_argument('--scalar-only', action='store_true', help='ablate the trained object-context residual')
        parser.add_argument('--codec', type=Path, help='learned fixed-point digit embedding checkpoint')
        parser.add_argument('--answer-style', choices=('direct', 'evidence'), default='direct')
        parser.add_argument('--open-tokens', type=int, help='explicit diagnostic cap, otherwise all remaining context')
        parser.add_argument('--seed', type=int, default=760)
        parser.add_argument('--record-first-token', action='append', default=[],
                            help='record a single token’s log probability before native decoding, repeatable')
        parser.add_argument('--thinking', action=argparse.BooleanOptionalAction, default=True,
                            help='native reasoning for every answer, disable only for direct baselines')
        parser.add_argument('--language', type=Path, help='optional grounded decoder LoRA checkpoint')
        parser.add_argument('--finish-incomplete', action='store_true', help='ask for a native final token after unparseable rationale')
        parser.add_argument('--replay', type=Path, help='reuse first-pass generations and only complete unparseable rationales')
        parser.add_argument('--batch-size', type=int, default=8, help='maximum number of suffix branches per object')
        parser.add_argument('--batch-objects', action='store_true', help='batch compact whole objects without padding')
        run_gpu(parser.parse_args(argv))


if __name__ == '__main__':
    main()
