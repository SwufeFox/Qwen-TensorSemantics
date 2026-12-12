import torch

from scripts.qwen_perception_state_fit import state_errors


def test_alignment_penalizes_reversed_edits_even_when_both_views_have_similar_context():
    teacher = torch.tensor([[[100., -1.]], [[100., 1.]]])
    reversed_pair = teacher.flip(0)
    absolute, difference = state_errors(reversed_pair, teacher)
    assert absolute < 0.001
    torch.testing.assert_close(difference, torch.tensor(2.))
    scaled = teacher * torch.tensor([2., 3.])[:, None, None]
    torch.testing.assert_close(state_errors(scaled, teacher), torch.zeros(2), atol=1e-8, rtol=0.)


def test_collapsed_response_has_gradient_toward_the_correct_change_and_zero_change_is_finite():
    teacher = torch.tensor([[[1., -1.]], [[1., 1.]]])
    student = torch.tensor([[[1., 0.]], [[1., 0.]]], requires_grad=True)
    difference = state_errors(student, teacher)[1]
    torch.testing.assert_close(difference, torch.tensor(1.))
    gradient, = torch.autograd.grad(difference, student)
    assert gradient[0, 0, 1] > 0 > gradient[1, 0, 1]
    assert state_errors(student - .1 * gradient, teacher)[1] < difference
    torch.testing.assert_close(state_errors(student, student.detach()), torch.zeros(2))
