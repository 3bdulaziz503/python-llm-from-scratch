
import pytest
import torch.nn as nn

from src.model.gpt import GPTLanguageModel
from src.training.training_metrics import (
    calculate_elapsed_time,
    calculate_model_parameters,
    calculate_tokens_per_second,
    calculate_tokens_processed,
)


# ============================================================
# calculate_tokens_processed
# ============================================================

def test_calculate_tokens_processed():
    result = calculate_tokens_processed(
        batch_size=16,
        block_size=8,
        training_steps=100
    )

    assert result == 12800


def test_calculate_tokens_processed_with_one_step():
    result = calculate_tokens_processed(
        batch_size=16,
        block_size=8,
        training_steps=1
    )

    assert result == 128


def test_calculate_tokens_processed_with_zero_steps():
    result = calculate_tokens_processed(
        batch_size=16,
        block_size=8,
        training_steps=0
    )

    assert result == 0


@pytest.mark.parametrize("batch_size", [0, -1])
def test_calculate_tokens_processed_rejects_invalid_batch_size(batch_size):
    with pytest.raises(ValueError):
        calculate_tokens_processed(
            batch_size=batch_size,
            block_size=8,
            training_steps=100
        )


@pytest.mark.parametrize("block_size", [0, -1])
def test_calculate_tokens_processed_rejects_invalid_block_size(block_size):
    with pytest.raises(ValueError):
        calculate_tokens_processed(
            batch_size=16,
            block_size=block_size,
            training_steps=100
        )


def test_calculate_tokens_processed_rejects_negative_steps():
    with pytest.raises(ValueError):
        calculate_tokens_processed(
            batch_size=16,
            block_size=8,
            training_steps=-1
        )


@pytest.mark.parametrize(
    "batch_size, block_size, training_steps",
    [
        (16.5, 8, 100),
        (16, 8.5, 100),
        (16, 8, 100.5),
        ("16", 8, 100),
        (16, "8", 100),
        (16, 8, "100"),
        (True, 8, 100),
    ]
)
def test_calculate_tokens_processed_rejects_invalid_types(
    batch_size,
    block_size,
    training_steps
):
    with pytest.raises(TypeError):
        calculate_tokens_processed(
            batch_size=batch_size,
            block_size=block_size,
            training_steps=training_steps
        )


# ============================================================
# calculate_elapsed_time
# ============================================================

def test_calculate_elapsed_time():
    result = calculate_elapsed_time(
        start_time=10.5,
        end_time=14.2
    )

    assert result == pytest.approx(3.7)


def test_calculate_elapsed_time_with_integer_values():
    result = calculate_elapsed_time(
        start_time=10,
        end_time=15
    )

    assert result == 5


def test_calculate_elapsed_time_with_equal_values():
    result = calculate_elapsed_time(
        start_time=10.5,
        end_time=10.5
    )

    assert result == 0


@pytest.mark.parametrize(
    "start_time, end_time",
    [
        ("10", 15),
        (10, "15"),
        (None, 15),
        (10, None),
        (True, 15),
        (10, False),
    ]
)
def test_calculate_elapsed_time_rejects_invalid_types(
    start_time,
    end_time
):
    with pytest.raises(TypeError):
        calculate_elapsed_time(start_time, end_time)


@pytest.mark.parametrize(
    "start_time, end_time",
    [
        (-1, 5),
        (1, -5),
    ]
)
def test_calculate_elapsed_time_rejects_negative_values(
    start_time,
    end_time
):
    with pytest.raises(ValueError):
        calculate_elapsed_time(start_time, end_time)


def test_calculate_elapsed_time_rejects_end_before_start():
    with pytest.raises(ValueError):
        calculate_elapsed_time(
            start_time=15,
            end_time=10
        )


@pytest.mark.parametrize(
    "start_time, end_time",
    [
        (float("nan"), 15),
        (float("inf"), 15),
        (10, float("nan")),
        (10, float("inf")),
    ]
)
def test_calculate_elapsed_time_rejects_non_finite_values(
    start_time,
    end_time
):
    with pytest.raises(ValueError):
        calculate_elapsed_time(start_time, end_time)


# ============================================================
# calculate_tokens_per_second
# ============================================================

def test_calculate_tokens_per_second():
    result = calculate_tokens_per_second(
        total_tokens=12800,
        training_time=20
    )

    assert result == 640


def test_calculate_tokens_per_second_with_decimal_time():
    result = calculate_tokens_per_second(
        total_tokens=12800,
        training_time=12.5
    )

    assert result == 1024


def test_calculate_tokens_per_second_with_zero_tokens():
    result = calculate_tokens_per_second(
        total_tokens=0,
        training_time=10
    )

    assert result == 0


@pytest.mark.parametrize(
    "total_tokens",
    [-1, -100]
)
def test_calculate_tokens_per_second_rejects_negative_tokens(total_tokens):
    with pytest.raises(ValueError):
        calculate_tokens_per_second(total_tokens, 10)


@pytest.mark.parametrize(
    "training_time",
    [0, -1, -10.5]
)
def test_calculate_tokens_per_second_rejects_invalid_time(training_time):
    with pytest.raises(ValueError):
        calculate_tokens_per_second(12800, training_time)


@pytest.mark.parametrize(
    "total_tokens, training_time",
    [
        (12800.5, 20),
        ("12800", 20),
        (True, 20),
        (12800, "20"),
        (12800, True),
        (12800, None),
    ]
)
def test_calculate_tokens_per_second_rejects_invalid_types(
    total_tokens,
    training_time
):
    with pytest.raises(TypeError):
        calculate_tokens_per_second(total_tokens, training_time)


@pytest.mark.parametrize(
    "training_time",
    [
        float("nan"),
        float("inf"),
    ]
)
def test_calculate_tokens_per_second_rejects_non_finite_time(training_time):
    with pytest.raises(ValueError):
        calculate_tokens_per_second(12800, training_time)


# ============================================================
# calculate_model_parameters
# ============================================================

def test_calculate_model_parameters():
    model = nn.Sequential(
        nn.Linear(10, 5),
        nn.Linear(5, 2)
    )

    result = calculate_model_parameters(model)

    assert result == 67


def test_calculate_model_parameters_with_empty_model():
    model = nn.Sequential()

    result = calculate_model_parameters(model)

    assert result == 0


def test_calculate_model_parameters_with_gpt():
    model = GPTLanguageModel(
        vocab_size=100,
        block_size=8,
        embedding_dim=12,
        num_heads=3,
        num_layers=4,
        dropout=0.1
    )

    result = calculate_model_parameters(model)

    assert result == 10012


@pytest.mark.parametrize(
    "invalid_model",
    [
        None,
        "model",
        123,
        [],
    ]
)
def test_calculate_model_parameters_rejects_invalid_model(invalid_model):
    with pytest.raises(TypeError):
        calculate_model_parameters(invalid_model)