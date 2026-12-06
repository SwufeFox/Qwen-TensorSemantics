import pytest

from scripts.qwen_perception_scigen import table
from scripts.qwen_perception_vistext import Ineligible


def test_author_table_keeps_reported_scale_and_moves_only_complete_numeric_rows():
    entry = dict(table_column_names=['[EMPTY]', '[BOLD] Score', 'Coverage'], table_caption='Reported test metrics.',
                 table_content_values=[['Alpha', '−1.50', '25%'], ['Beta', '0', '0%'], ['Gamma', '3.125', '50%']])
    original, changed = table(entry)
    assert [a['labels'] for a in original['axes']] == [['Alpha', 'Beta', 'Gamma'], ['[BOLD] Score', 'Coverage']]
    assert original['values'] == [[-1.5, 25], [0, 0], [3.125, 50]]
    assert changed['values'] == [[3.125, 50], [-1.5, 25], [0, 0]]
    assert {k: v for k, v in original.items() if k != 'values'} == {k: v for k, v in changed.items() if k != 'values'}
    assert original['field'] == entry['table_caption'] and 'Coverage' in original['unit']


@pytest.mark.parametrize('headers,rows', [
    (['Method', 'F', 'G'], [['A', '1', '2'], ['B', '-', '3']]),
    (['Method', 'F', 'G'], [['A', '1', '2'], ['B', '[BOLD] 2', '3']]),
    (['Method', 'F', 'G'], [['A', '1%', '2'], ['B', '5', '3']]),
    (['Method', 'F', '[BOLD] F'], [['A', '1', '2'], ['B', '5', '3']]),
    (['Method', 'F', 'G'], [['A', '1', '2'], ['A', '5', '3']]),
    (['Method', 'F', 'G'], [['A', '1', '2'], ['B', '5']]),
    (['Method', 'F', 'G'], [['A', '1', '2'], ['B', '1', '2']]),
])
def test_unsupported_cell_or_ambiguous_axis_excludes_the_entire_table(headers, rows):
    with pytest.raises(Ineligible):
        table(dict(table_column_names=headers, table_content_values=rows, table_caption='Original caption'))
