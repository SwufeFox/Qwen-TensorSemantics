import pytest

pytest.importorskip('torch')
pytest.importorskip('transformers')
from scripts.qwen_cell_comparison_trace import trace_grade


def test_both_operands_native_judgment_and_self_consistency_are_distinct():
    correct = trace_grade(' -0.21, "right":-0.70, "answer":true}\n', -21, -70)
    assert correct['valid'] and correct['strict'] and correct['agrees_with_written']
    reversed_answer = trace_grade('-0.210, "right":-0.7, "answer":false}', -21, -70)
    assert reversed_answer['both_exact'] and not reversed_answer['correct'] and not reversed_answer['agrees_with_written']
    read_wrong = trace_grade('0.20, "right":0.70, "answer":false}', -21, -70)
    assert read_wrong['agrees_with_written'] and not read_wrong['both_exact'] and not read_wrong['correct']
    lucky = trace_grade('-0.70, "right":0.20, "answer":true}', -21, -70)
    assert lucky['correct'] and not lucky['strict'] and not lucky['agrees_with_written']


@pytest.mark.parametrize('out', ['1,"answer":true,"right":0}', 'true,"right":0,"answer":true}',
                                 '1,"right":NaN,"answer":true}', '1,"right":0,"answer":1}',
                                 '1,"right":0,"right":0,"answer":true}', '1,"right":0,"answer":true',
                                 '1,"right":0,"answer":true} trailing'])
def test_invalid_joint_completion_never_scores(out):
    scored = trace_grade(out, 100, 0)
    assert not scored['valid'] and not scored['correct'] and not scored['strict']
