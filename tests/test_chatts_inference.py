from datetime import date, timedelta

import pytest

np = pytest.importorskip('numpy')

from scripts.chatts_inference import TS, finance_input


class SummaryProcessor:
    """Stand-in only for the provider's string expansion. No model or tokenizer is simulated."""

    def __init__(self):
        self.series = []

    def __call__(self, *, text, timeseries, tokenize):
        assert tokenize is False
        self.series = list(timeseries)
        segments = text[0].split(TS)
        assert len(segments) == len(timeseries) + 1
        expanded = segments[0]
        for i, segment in enumerate(segments[1:]):
            expanded += f'[verbatim provider text {i}:  1.2300 ]' + TS + segment
        return {'text': [expanded]}


def case_of(values):
    rows, columns = values.shape
    return dict(dates=tuple(date(2021, 1, 1) + timedelta(days=i) for i in range(rows)),
                assets=tuple(f'Portfolio{i:02}' for i in range(columns)), values=values,
                question='What is the return at the requested point?', task='readback')


def quoted_cells(prompt):
    # Independently read the locally labelled industry/date grammar of the cached text baseline.
    cells = {}
    for line in prompt.splitlines():
        if line.startswith('Industry ') and line.endswith('|'):
            name, *fields = line[:-1].split('|')
            for field in fields:
                day, value = field.split('=')
                key = (name.removeprefix('Industry '), date.fromisoformat(day))
                assert key not in cells
                cells[key] = value
    return cells


def test_text_recovers_every_labelled_cell_and_calendar():
    values = (np.arange(60 * 30).reshape(60, 30).astype(np.float32) - 500) / 100
    values[11, 2] = np.nan
    case = case_of(values)
    prompt, series, meta = finance_input(case, 'text', None)
    assert not series and TS not in prompt
    assert ' '.join(f'{i}={d.isoformat()}' for i, d in enumerate(case['dates'])) in prompt
    assert ' | '.join(case['assets']) in prompt
    assert 'value-weighted US industry portfolio return' in prompt and 'percentage points' in prompt
    assert quoted_cells(prompt) == {
        (name, day): ('null' if np.isnan(values[r, c]) else format(values[r, c], '.2f'))
        for c, name in enumerate(case['assets']) for r, day in enumerate(case['dates'])
    }
    assert meta['missing_cells'] == 1 and meta['route_counts'] == dict(native=0, text=30, blank=0)


def test_native_fallback_keeps_entire_series_and_distinguishes_zero_from_null():
    values = np.array([[1.02, 0, np.nan, 3], [-1.15, np.nan, 6, 2], [0.01, 3.4, 0, 1]])
    case = case_of(values)
    native, series, meta = finance_input(case, 'native', None)
    assert native.count(TS) == 2
    np.testing.assert_equal(series, values[:, [0, 3]].T)
    assert meta['industry_routes'] == dict(Portfolio00='native', Portfolio01='text',
                                          Portfolio02='text', Portfolio03='native')
    assert meta['missing_cells'] == 2
    assert [line for line in native.splitlines() if TS in line] == [
        f'Industry Portfolio00|{TS}', f'Industry Portfolio03|{TS}']
    assert quoted_cells(native) == {
        ('Portfolio01', case['dates'][0]): '0.00', ('Portfolio01', case['dates'][1]): 'null',
        ('Portfolio01', case['dates'][2]): '3.40', ('Portfolio02', case['dates'][0]): 'null',
        ('Portfolio02', case['dates'][1]): '6.00', ('Portfolio02', case['dates'][2]): '0.00'}

    provider = SummaryProcessor()
    summary, summary_series, summary_meta = finance_input(case, 'summary', provider)
    assert not summary_series and TS not in summary
    np.testing.assert_equal(provider.series, series)
    assert summary == native.replace(TS, '[verbatim provider text 0:  1.2300 ]', 1).replace(
        TS, '[verbatim provider text 1:  1.2300 ]')
    assert summary_meta['summary_industries'] == ['Portfolio00', 'Portfolio03']
    assert summary_meta['route_counts'] == dict(native=0, text=4, blank=0)


def test_blank_payload_independent_of_values_and_missing_locations():
    case = case_of(np.array([[np.nan, 2.39], [0.0, 0.78]]))
    prompt, series, meta = finance_input(case, 'blank', None)
    assert prompt == finance_input(dict(case, values=np.array([[9.91, 4.83], [0.16, 3.35]])),
                                   'blank', None)[0]
    assert not series and TS not in prompt and not quoted_cells(prompt)
    assert all(name in prompt for name in case['assets']) and case['question'] in prompt
    assert all(day.isoformat() in prompt for day in case['dates'])
    assert meta['route_counts'] == dict(native=0, text=0, blank=2) and meta['missing_cells'] == 1


@pytest.mark.parametrize('arm', ('native', 'text', 'summary', 'blank'))
def test_questions_and_scoring_keys_cannot_select_the_payload(arm):
    case = case_of(np.array([[3.99, np.nan], [-1.14, 0], [0.12, 1.21]]))
    provider = SummaryProcessor()
    first, series, metadata = finance_input(case, arm, provider)
    alternate = dict(case, question='Is the second return greater?', task='compare',
                     gold=False, coords={'left': (0, 1)}, operands=(123, 456), variant=1, id='SECRET')
    second, other_series, other_metadata = finance_input(alternate, arm, provider)
    assert first.split(case['question'])[0] == second.split(alternate['question'])[0]
    assert 'SECRET' not in second
    assert all(f'"{key}"' in second for key in ('left', 'right', 'answer'))
    np.testing.assert_equal(series, other_series)
    assert metadata == other_metadata
