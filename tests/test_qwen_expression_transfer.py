"""Exercise the shipped CPU package and the prompt/scoring entry points without a language model."""
import json
import sys

import numpy as np
import pytest
import torch

from scripts.qwen_expression_pack import PREPARED, checked_files, load_arrays, read_rows, save_rows
from scripts.qwen_expression_transfer import existing_rows, main, planned, prompt_embeddings
from scripts.qwen_market_preflight import digest


def test_saved_inputs_reconstruct_all_displayed_cells_and_exact_question_suffixes():
    checked_files(PREPARED)
    tokens = load_arrays(PREPARED / 'tokens.npz')
    arrays = load_arrays(PREPARED / 'matrices.npz')
    meta = json.loads((PREPARED / 'panel.json').read_text(encoding='utf-8'))
    index = json.loads((PREPARED / 'input-index.json').read_text(encoding='utf-8'))
    requests = read_rows(PREPARED / 'requests.jsonl')
    # Expose token IDs, raw quotes and masks directly at the positions the model would receive.
    max_id = max(a.max() for a in tokens.values())
    embedding = torch.nn.Embedding.from_pretrained(torch.arange(int(max_id) + 1, dtype=torch.float32)[:, None])

    def expose_pair(values, mask):
        return torch.stack((torch.nan_to_num(values), mask.float()), dim=1).unsqueeze(-1)

    def expose_context(values, mask, *, cell_ids, shape):
        assert tuple(shape) == (60, 30)
        return torch.stack((torch.nan_to_num(values), cell_ids.float()), dim=1).unsqueeze(-1)

    for r in requests:
        entry = index[r['id']]
        suffix = tokens[entry['suffix']]
        if r['kind'] == 'scalar':
            actual = prompt_embeddings(r, 'scalar', entry, tokens, arrays, meta, embedding, None)
            np.testing.assert_array_equal(actual[:, 0].numpy(), suffix)
            continue
        key = entry['prefix']
        text = prompt_embeddings(r, 'text', entry, tokens, arrays, meta, embedding, None)[:, 0].numpy()
        np.testing.assert_array_equal(text, np.concatenate((tokens[key + '_text'], suffix)))
        soft = prompt_embeddings(r, 'soft', entry, tokens, arrays, meta, embedding, expose_pair)[:, 0].numpy()
        native = np.concatenate((tokens[key + '_soft'], suffix))
        pos = tokens[key + '_slots']
        is_native = np.ones(len(native), dtype=bool)
        is_native[pos] = is_native[pos + 1] = False
        np.testing.assert_array_equal(soft[is_native], native[is_native])
        w = r['window']
        order = meta['windows'][w]['permutation'] if r['permuted'] else list(range(len(meta['assets'])))
        pp = arrays['cents'][w, r['interior'], r['endpoints']][:, order] / 100
        mask = arrays['observed'][w][:, order]
        cells = tokens['cells']
        np.testing.assert_array_equal(soft[pos], np.where(mask, pp, 0).astype(np.float32).ravel()[cells])
        np.testing.assert_array_equal(soft[pos + 1], mask.ravel()[cells])
        contextual = prompt_embeddings(r, 'context', entry, tokens, arrays, meta, embedding, expose_context)[:, 0].numpy()
        np.testing.assert_array_equal(contextual[is_native], native[is_native])
        np.testing.assert_array_equal(contextual[pos], soft[pos])
        np.testing.assert_array_equal(contextual[pos + 1], cells)


def test_offline_cli_counts_missing_results_and_preserves_matched_comparisons(tmp_path, monkeypatch):
    golds = read_rows(PREPARED / 'gold.jsonl')
    gold = next(r for r in golds if r['kind'] == 'core')
    sha = digest(PREPARED / 'manifest.json')
    # Parser fixtures exist only in this test's temp directory.
    for arm in ('text', 'soft'):
        boolean = gold['gold'] if arm == 'text' else not gold['gold']
        completion = '{"left":%s,"right":%s,"answer":%s}' % (gold['left'], gold['right'], str(boolean).lower())
        save_rows(tmp_path / f'{arm}.predictions.jsonl', [dict(id=gold['id'], arm=arm, package_sha256=sha,
                  completion=completion, input_positions=1, generated_ids=[], seconds=0)])
    monkeypatch.setattr(sys, 'argv', ['transfer', 'score', '--run', str(tmp_path), '--arms', 'text', 'soft'])
    main()
    report = json.loads((tmp_path / 'scores.json').read_text(encoding='utf-8'))
    text = report['arms']['text']
    assert text['by_kind']['core']['strict'] == text['by_kind']['core']['correct'] == 1
    assert text['by_kind']['core']['total'] == 32 and len(text['missing_ids']) == 71
    assert report['arms']['soft']['by_kind']['core']['correct'] == 0
    assert report['paired_correctness']['core'] == dict(total=32, both_correct=0, text_only=1, soft_only=0, neither=31)
    assert [w['holdout'] for w in text['core_by_window']] == ['historical', 'forward', 'forward', 'forward']
    assert sum(w['strict'] for w in text['core_by_window']) == 1
    with pytest.raises(ValueError, match='different arm or input package'):
        existing_rows(tmp_path / 'text.predictions.jsonl', 'text', 'stale', planned(golds, 'text'))
