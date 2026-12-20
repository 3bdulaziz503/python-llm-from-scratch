
import pytest
import torch
import torch.nn as nn

from src.training.training_optimization import (
    calculate_gradient_norm,
    clip_gradients,
)


# ============================================================
# calculate_gradient_norm
# ============================================================

def test_calculate_gradient_norm():
    parameter = nn.Parameter(torch.tensor([3.0, 4.0]))
    parameter.grad = torch.tensor([3.0, 4.0])

    result = calculate_gradient_norm([parameter])

    assert result == pytest.approx(5.0)


def test_calculate_gradient_norm_with_multiple_parameters():
    parameter_1 = nn.Parameter(torch.tensor([3.0, 4.0]))
    parameter_2 = nn.Parameter(torch.tensor([0.0, 12.0]))

    parameter_1.grad = torch.tensor([3.0, 4.0])
    parameter_2.grad = torch.tensor([0.0, 12.0])

    result = calculate_gradient_norm([parameter_1, parameter_2])

    assert result == pytest.approx(13.0)


def test_calculate_gradient_norm_without_gradients():
    parameter = nn.Parameter(torch.tensor([1.0, 2.0]))

    result = calculate_gradient_norm([parameter])

    assert result == 0.0


def test_calculate_gradient_norm_with_empty_parameters():
    result = calculate_gradient_norm([])

    assert result == 0.0


def test_calculate_gradient_norm_with_generator():
    parameter = nn.Parameter(torch.tensor([3.0, 4.0]))
    parameter.grad = torch.tensor([3.0, 4.0])

    parameters = (item for item in [parameter])

    result = calculate_gradient_norm(parameters)

    assert result == pytest.approx(5.0)


def test_calculate_gradient_norm_does_not_modify_gradients():
    parameter = nn.Parameter(torch.tensor([3.0, 4.0]))
    parameter.grad = torch.tensor([3.0, 4.0])

    original_gradient = parameter.grad.clone()

    calculate_gradient_norm([parameter])

    assert torch.equal(parameter.grad, original_gradient)


@pytest.mark.parametrize(
    "gradient",
    [
        torch.tensor([float("nan"), 1.0]),
        torch.tensor([float("inf"), 1.0]),
        torch.tensor([-float("inf"), 1.0]),
    ],
)
def test_calculate_gradient_norm_rejects_non_finite_gradients(gradient):
    parameter = nn.Parameter(torch.tensor([1.0, 2.0]))
    parameter.grad = gradient

    with pytest.raises(ValueError, match="Gradient norm must be finite"):
        calculate_gradient_norm([parameter])


def test_calculate_gradient_norm_rejects_invalid_input():
    with pytest.raises(TypeError):
        calculate_gradient_norm("model")


# ============================================================
# clip_gradients
# ============================================================

def test_clip_gradients():
    parameter = nn.Parameter(torch.tensor([3.0, 4.0]))
    parameter.grad = torch.tensor([3.0, 4.0])

    original_norm = clip_gradients(
        [parameter],
        max_norm=1.0
    )

    assert original_norm == pytest.approx(5.0)
    assert torch.norm(parameter.grad).item() == pytest.approx(1.0)


def test_clip_gradients_preserves_gradients_below_max_norm():
    parameter = nn.Parameter(torch.tensor([0.3, 0.4]))
    parameter.grad = torch.tensor([0.3, 0.4])

    original_gradient = parameter.grad.clone()

    original_norm = clip_gradients(
        [parameter],
        max_norm=1.0
    )

    assert original_norm == pytest.approx(0.5)
    assert torch.equal(parameter.grad, original_gradient)


def test_clip_gradients_without_gradients():
    parameter = nn.Parameter(torch.tensor([1.0, 2.0]))

    original_norm = clip_gradients(
        [parameter],
        max_norm=1.0
    )

    assert original_norm == 0.0


def test_clip_gradients_with_empty_parameters():
    original_norm = clip_gradients(
        [],
        max_norm=1.0
    )

    assert original_norm == 0.0


def test_clip_gradients_with_generator():
    parameter = nn.Parameter(torch.tensor([3.0, 4.0]))
    parameter.grad = torch.tensor([3.0, 4.0])

    parameters = (item for item in [parameter])

    original_norm = clip_gradients(
        parameters,
        max_norm=1.0
    )

    assert original_norm == pytest.approx(5.0)
    assert torch.norm(parameter.grad).item() == pytest.approx(1.0)


@pytest.mark.parametrize(
    "gradient",
    [
        torch.tensor([float("nan"), 1.0]),
        torch.tensor([float("inf"), 1.0]),
        torch.tensor([-float("inf"), 1.0]),
    ],
)
def test_clip_gradients_rejects_non_finite_gradients_without_modifying_them(
    gradient,
):
    parameter = nn.Parameter(torch.tensor([1.0, 2.0]))
    parameter.grad = gradient.clone()

    original_gradient = parameter.grad.clone()

    with pytest.raises(RuntimeError):
        clip_gradients([parameter], max_norm=1.0)

    assert torch.all(
        (parameter.grad == original_gradient)
        | (torch.isnan(parameter.grad) & torch.isnan(original_gradient))
    )


@pytest.mark.parametrize("max_norm", [0, -1, -0.5])
def test_clip_gradients_rejects_invalid_max_norm(max_norm):
    parameter = nn.Parameter(torch.tensor([3.0, 4.0]))
    parameter.grad = torch.tensor([3.0, 4.0])

    with pytest.raises(ValueError):
        clip_gradients([parameter], max_norm=max_norm)


@pytest.mark.parametrize(
    "max_norm",
    [
        "1.0",
        None,
        True,
    ]
)
def test_clip_gradients_rejects_invalid_max_norm_types(max_norm):
    parameter = nn.Parameter(torch.tensor([3.0, 4.0]))
    parameter.grad = torch.tensor([3.0, 4.0])

    with pytest.raises(TypeError):
        clip_gradients([parameter], max_norm=max_norm)


@pytest.mark.parametrize(
    "max_norm",
    [
        float("nan"),
        float("inf"),
        -float("inf"),
    ]
)
def test_clip_gradients_rejects_non_finite_max_norm(max_norm):
    parameter = nn.Parameter(torch.tensor([3.0, 4.0]))
    parameter.grad = torch.tensor([3.0, 4.0])

    with pytest.raises(ValueError):
        clip_gradients([parameter], max_norm=max_norm)


def test_clip_gradients_rejects_invalid_parameters():
    with pytest.raises(TypeError):
        clip_gradients("model", max_norm=1.0)