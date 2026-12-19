
import math

import torch


def calculate_tokens_processed(batch_size, block_size, training_steps):
    """
    Calculate the total number of input tokens processed during training.

    Args:
        batch_size (int): Number of sequences in each batch.
        block_size (int): Number of input tokens in each sequence.
        training_steps (int): Number of completed training steps.

    Returns:
        int: Total number of input tokens processed.

    Note:
        This calculation counts input tokens only.
        It does not add the target tokens (y) to the input tokens (x).
    """

    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise TypeError("batch_size must be an integer.")

    if isinstance(block_size, bool) or not isinstance(block_size, int):
        raise TypeError("block_size must be an integer.")

    if isinstance(training_steps, bool) or not isinstance(training_steps, int):
        raise TypeError("training_steps must be an integer.")

    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")

    if block_size <= 0:
        raise ValueError("block_size must be greater than zero.")

    if training_steps < 0:
        raise ValueError("training_steps cannot be negative.")

    tokens_per_step = batch_size * block_size

    total_tokens = tokens_per_step * training_steps

    return total_tokens


def calculate_elapsed_time(start_time, end_time):
    """
    Calculate elapsed time between two performance counter readings.

    Args:
        start_time (int | float): Starting time in seconds.
        end_time (int | float): Ending time in seconds.

    Returns:
        float: Elapsed time in seconds.
    """

    if isinstance(start_time, bool) or not isinstance(start_time, (int, float)):
        raise TypeError("start_time must be a number.")

    if isinstance(end_time, bool) or not isinstance(end_time, (int, float)):
        raise TypeError("end_time must be a number.")

    if isinstance(start_time, float) and not math.isfinite(start_time):
        raise ValueError("start_time must be finite.")

    if isinstance(end_time, float) and not math.isfinite(end_time):
        raise ValueError("end_time must be finite.")

    if start_time < 0:
        raise ValueError("start_time cannot be negative.")

    if end_time < 0:
        raise ValueError("end_time cannot be negative.")

    if end_time < start_time:
        raise ValueError("end_time cannot be earlier than start_time.")

    elapsed_time = end_time - start_time

    return elapsed_time


def calculate_tokens_per_second(total_tokens, training_time):
    """
    Calculate the number of input tokens processed per second.

    Args:
        total_tokens (int): Total number of input tokens processed.
        training_time (int | float): Training time in seconds.

    Returns:
        float: Input tokens processed per second.

    Note:
        The training time should measure the training loop only,
        excluding evaluation and checkpoint overhead.
    """

    if isinstance(total_tokens, bool) or not isinstance(total_tokens, int):
        raise TypeError("total_tokens must be an integer.")

    if isinstance(training_time, bool) or not isinstance(training_time, (int, float)):
        raise TypeError("training_time must be a number.")

    if isinstance(training_time, float) and not math.isfinite(training_time):
        raise ValueError("training_time must be finite.")

    if total_tokens < 0:
        raise ValueError("total_tokens cannot be negative.")

    if training_time <= 0:
        raise ValueError("training_time must be greater than zero.")

    tokens_per_second = total_tokens / training_time

    return tokens_per_second


def calculate_model_parameters(model):
    """
    Calculate the total number of parameters in a PyTorch model.

    Args:
        model: A PyTorch model.

    Returns:
        int: Total number of model parameters.
    """

    if not isinstance(model, torch.nn.Module):
        raise TypeError("model must be a PyTorch nn.Module.")

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    return total_parameters