"""Frozen ChatTS-8B inference on ordered, date-labelled industry returns."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re
from time import perf_counter

import numpy as np


TS = '<ts><ts/>'
PATCH_SIZE = 8
OFFICIAL_SEED = 741
_PROVIDER_STATS = re.compile(r'\[offset=([^|]+)\|scaling=([^|]+)\|length=(\d+)\|max=[^\]]+\](?=<ts><ts/>)')
_BOOLEAN_RESPONSE = 'Briefly state the evidence, then finish with one JSON object containing the Boolean field "answer".'
_RESPONSE = {
    'correlation': _BOOLEAN_RESPONSE,
    'trend': _BOOLEAN_RESPONSE,
    'compare': ('Return one JSON object with numeric fields "left" and "right" quoting the '
                'two returns in question order, and a boolean field named "answer".'),
    'readback': ('Return one JSON object with a field named "value" containing the quoted '
                 'return as a number, or null for a missing observation.'),
}


def load_chatts(source):
    """Load the model, tokenizer and provider processor from the same verified local snapshot."""
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

    source = Path(source).resolve(strict=True)
    options = dict(trust_remote_code=True, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(source, **options)
    processor = AutoProcessor.from_pretrained(source, tokenizer=tokenizer, **options)
    model = AutoModelForCausalLM.from_pretrained(
        source, **options, torch_dtype=torch.float16, device_map={'': 'cuda:0'},
        attn_implementation='sdpa', weights_only=True,
    )
    return model.eval(), tokenizer, processor


def _quote_lines(name, dates, values):
    # Repeat the industry every ten sessions to keep each date and quote locally labelled.
    for start in range(0, len(dates), 10):
        fields = [f'Industry {name}']
        for day, value in zip(dates[start:start + 10], values[start:start + 10], strict=True):
            quote = 'null' if np.isnan(value) else format(value, '.2f')
            fields.append(f'{day}={quote}')
        yield '|'.join(fields) + '|'


def finance_input(case, arm, processor):
    """Render every date and industry. Only the final response schema depends on the task."""
    if arm not in ('native', 'text', 'summary', 'blank'):
        raise ValueError(f'unknown ChatTS arm {arm!r}')
    dates = tuple(d.isoformat() for d in case['dates'])
    assets = case['assets']
    raw = np.asarray(case['values'], dtype=np.float64)
    if raw.shape != (len(dates), len(assets)) or not len(dates) or not len(assets):
        raise ValueError('nonempty date and industry axes must match the return matrix')
    if np.isinf(raw).any():
        raise ValueError('missing portfolio returns must be null/NaN')
    observed = raw[np.isfinite(raw)]
    if not np.allclose(observed * 100, np.rint(observed * 100), rtol=0, atol=.001):
        raise ValueError('expected source returns published to hundredths of a percentage point')
    # Recover the published decimals from the archived floating-point matrix, including observed zero.
    values = np.rint(raw * 100) / 100
    values[values == 0] = 0.0
    lines = [
        'Daily value-weighted US industry portfolio return r, in percentage points. '
        'Null is missing. Zero is an observed return. Each sample is one trading session.',
        'Trading calendar (zero-based sample index=date, oldest first)\n'
        + ' '.join(f'{i}={day}' for i, day in enumerate(dates)),
        'Industries in series order\n' + ' | '.join(assets),
    ]
    series = []
    routes = {}
    summarized = []
    for name, column in zip(assets, values.T, strict=True):
        if arm == 'blank':
            routes[name] = 'blank'
        elif arm == 'text' or np.isnan(column).any():
            routes[name] = 'text'
            lines.extend(_quote_lines(name, dates, column))
        else:
            lines.append(f'Industry {name}|{TS}')
            series.append(column)
            routes[name] = 'native' if arm == 'native' else 'text'
            if arm == 'summary':
                summarized.append(name)

    payload = '\n'.join(lines)
    if summarized:
        expanded, = processor(text=[payload], timeseries=series, tokenize=False)['text']
        if expanded.count(TS) != len(series):
            raise ValueError('provider summary expansion lost a series placeholder')
        payload = expanded.replace(TS, '')
        series = []
    counts = Counter(routes.values())
    meta = dict(arm=arm, industry_routes=routes,
                route_counts={route: counts[route] for route in ('native', 'text', 'blank')},
                summary_industries=summarized, missing_cells=int(np.isnan(values).sum()))
    return '\n'.join((payload, case['question'], _RESPONSE[case['task']])), series, meta


def _frame(tokenizer, user_text, official):
    if official:
        # Exact whitespace in the pinned model card's example.
        return ('<|im_start|>system\nYou are a helpful assistant.<|im_end|><|im_start|>user\n'
                + user_text + '<|im_end|><|im_start|>assistant\n')
    return tokenizer.apply_chat_template([{'role': 'user', 'content': user_text}],
                                         tokenize=False, add_generation_prompt=True, enable_thinking=False)


def _tensor_sha(tensor):
    return sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _processor_inputs(tokenizer, processor, user_text, series, official):
    if user_text.count(TS) != len(series):
        raise ValueError('each numeric series needs one placeholder')
    prompt = _frame(tokenizer, user_text, official)
    return processor(text=[prompt], timeseries=series, padding=True, return_tensors='pt')


def _wire_metrics(tokenizer, inputs, series):
    ids = inputs['input_ids']
    tensor = inputs.get('timeseries')
    result = dict(text_tokens=int(ids.shape[1]), real_numeric_series=len(series),
                  input_ids_sha256=_tensor_sha(ids),
                  processor_tensor_shape=None if tensor is None else list(tensor.shape),
                  normalized_input_sha256=None, provider_stats_sha256=None,
                  reconstructed_values=0, max_abs_reconstruction_error=None, cent_mismatches=0)
    if tensor is None:
        if len(series):
            raise ValueError('provider returned no numeric tensor')
        return result
    # Decode the actual tokenized prompt to use the four-decimal parameters visible to the model.
    text = tokenizer.decode(ids[0], skip_special_tokens=False, clean_up_tokenization_spaces=False)
    stats = list(_PROVIDER_STATS.finditer(text))
    encoded = tensor.detach().cpu().numpy().reshape(len(series), -1, 2)
    max_error = 0.0
    for source, channels, match in zip(series, encoded, stats, strict=True):
        offset, scale, length = match.groups()
        n = len(source)
        if int(length) != n or not (np.all(channels[:n, 1] == 1) and np.all(channels[n:, 1] == 0)):
            raise ValueError('provider length or valid-prefix mask differs from the source')
        recovered = channels[:n, 0].astype(np.float64) * float(scale) - float(offset)
        original = np.asarray(source, dtype=np.float64)
        max_error = max(max_error, float(np.abs(recovered - original).max()))
        result['cent_mismatches'] += int(np.count_nonzero(np.rint(recovered * 100) != np.rint(original * 100)))
        result['reconstructed_values'] += n
    result.update(normalized_input_sha256=_tensor_sha(tensor), max_abs_reconstruction_error=max_error,
                  provider_stats_sha256=sha256('\n'.join(m[0] for m in stats).encode()).hexdigest())
    return result


def wire_fingerprint(tokenizer, processor, user_text, series_list, *, official=False):
    """Measure the actual CPU-side input IDs, provider statistics and normalized FP16 wire tensor."""
    inputs = _processor_inputs(tokenizer, processor, user_text, series_list, official)
    return _wire_metrics(tokenizer, inputs, series_list)


def generate_answer(model, tokenizer, processor, user_text, series_list, *, max_new_tokens=128, official=False):
    """Generate freely and observe the real encoder, merged prefill length and first-token logits."""
    import torch

    inputs = _processor_inputs(tokenizer, processor, user_text, series_list, official)
    metrics = _wire_metrics(tokenizer, inputs, series_list)
    device = model.device
    inputs = inputs.to(device)
    effective = None
    features = None
    first_logits = None
    encoder_calls = 0

    def observe_prefill(module, args, kwargs):
        nonlocal effective
        if effective is None:
            effective = int(kwargs['inputs_embeds'].shape[1])

    def observe_encoder(module, args, output):
        nonlocal features, encoder_calls
        encoder_calls += 1
        features = output[0].detach()

    def observe_head(module, args, output):
        nonlocal first_logits
        if first_logits is None:
            first_logits = output[0, -1].detach()

    settings = dict(max_new_tokens=max_new_tokens, use_cache=True, logits_to_keep=1)
    if official:
        torch.manual_seed(OFFICIAL_SEED)
    else:
        settings.update(do_sample=False, temperature=1.0, top_p=1.0, top_k=50)
    hooks = [model.model.register_forward_pre_hook(observe_prefill, with_kwargs=True),
             model.ts_encoder.register_forward_hook(observe_encoder),
             model.lm_head.register_forward_hook(observe_head)]
    try:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        with torch.inference_mode():
            outputs = model.generate(**inputs, **settings)
        torch.cuda.synchronize(device)
        elapsed = perf_counter() - start
        peak_alloc = torch.cuda.max_memory_allocated(device) / 2**30
        peak_reserved = torch.cuda.max_memory_reserved(device) / 2**30
    finally:
        for hook in hooks:
            hook.remove()

    expected_patches = sum((len(s) + PATCH_SIZE - 1) // PATCH_SIZE for s in series_list)
    measured_patches = 0 if features is None else int(features.shape[0])
    text_tokens = metrics['text_tokens']
    if (encoder_calls != int(bool(len(series_list))) or measured_patches != expected_patches
            or effective != text_tokens + expected_patches - 2 * len(series_list)):
        raise RuntimeError(f'Unexpected prefill: {encoder_calls} encoder calls, {measured_patches} patches, '
                           f'{effective} decoder positions for {text_tokens} tokens and '
                           f'{expected_patches} expected patches in {len(series_list)} series')
    ids = outputs[0, text_tokens:].tolist()
    eos = model.generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else eos
    ended_eos = bool(ids and ids[-1] in eos)
    metrics.update(
        completion=tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False),
        generated_ids=ids, output_tokens=len(ids), max_new_tokens=max_new_tokens, ended_eos=ended_eos,
        truncated=len(ids) >= max_new_tokens and not ended_eos, official_seed=OFFICIAL_SEED if official else None,
        effective_input_tokens=effective, numeric_patch_count=measured_patches, encoder_called=bool(encoder_calls),
        ts_hidden_sha256=None if features is None else _tensor_sha(features),
        first_token_argmax=int(first_logits.argmax().item()), first_logits_sha256=_tensor_sha(first_logits),
        elapsed_seconds=elapsed, peak_allocated_gib=peak_alloc, peak_reserved_gib=peak_reserved,
    )
    return metrics
