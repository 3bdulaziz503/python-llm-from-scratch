
import math

import torch


def calculate_gradient_norm(parameters):
    """
    Calculate the global L2 norm of model gradients.

    Args:
        parameters: An iterable of PyTorch model parameters.

    Returns:
        float: The global gradient norm.

    Note:
        This function does not modify the original gradients.
        Parameters without gradients are ignored.
    """

    if isinstance(parameters, (str, bytes)):
        raise TypeError("parameters must be an iterable of model parameters.")

    try:
        parameters = list(parameters)
    except TypeError:
        raise TypeError(
            "parameters must be an iterable of model parameters."
        ) from None

    if not all(isinstance(parameter, torch.nn.Parameter) for parameter in parameters):
        raise TypeError(
            "All items must be PyTorch nn.Parameter objects."
        )

    gradients = [
        parameter.grad.detach()
        for parameter in parameters
        if parameter.grad is not None
    ]

    if not gradients:
        return 0.0

    gradient_norm = torch.linalg.vector_norm(
        torch.stack([
            torch.linalg.vector_norm(gradient, ord=2)
            for gradient in gradients
        ]),
        ord=2
    )

    result = gradient_norm.item()

    if not math.isfinite(result):
        raise ValueError("Gradient norm must be finite.")

    return result


def clip_gradients(parameters, max_norm=1.0):
    """
    Apply global gradient norm clipping to model parameters.

    Args:
        parameters: An iterable of PyTorch model parameters.
        max_norm (int | float): Maximum allowed gradient norm.

    Returns:
        float: The original gradient norm before clipping.

    Note:
        Gradient clipping modifies gradients in place.
        The optimizer should be executed after this function.
        Non-finite gradient norms are rejected before clipping.
    """

    if isinstance(max_norm, bool) or not isinstance(max_norm, (int, float)):
        raise TypeError("max_norm must be a number.")

    if not math.isfinite(max_norm):
        raise ValueError("max_norm must be finite.")

    if max_norm <= 0:
        raise ValueError("max_norm must be greater than zero.")

    if isinstance(parameters, (str, bytes)):
        raise TypeError("parameters must be an iterable of model parameters.")

    try:
        parameters = list(parameters)
    except TypeError:
        raise TypeError(
            "parameters must be an iterable of model parameters."
        ) from None

    if not all(isinstance(parameter, torch.nn.Parameter) for parameter in parameters):
        raise TypeError(
            "All items must be PyTorch nn.Parameter objects."
        )

    if not parameters:
        return 0.0

    original_norm = torch.nn.utils.clip_grad_norm_(
        parameters,
        max_norm=max_norm,
        error_if_nonfinite=True,
    )

    return original_norm.item()