
import os
import random
from pathlib import Path

import torch
import torch.nn as nn


# ============================================================
# Validation Helpers
# ============================================================

def _validate_path(path):
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError("Checkpoint path must be a string or PathLike object.")

    if not str(path).strip():
        raise ValueError("Checkpoint path cannot be empty.")


def _validate_training_state(training_state):
    if not isinstance(training_state, dict):
        raise TypeError("Training state must be a dictionary.")


def _validate_config(config):
    if not isinstance(config, dict):
        raise TypeError("Checkpoint config must be a dictionary.")


# ============================================================
# capture_rng_state
# ============================================================

def capture_rng_state(generators=None):
    """
    Capture global and independent random number generator states.

    Args:
        generators: Optional dictionary mapping generator names
            to torch.Generator objects.

    Returns:
        dict: Captured random number generator states.
    """

    if generators is not None and not isinstance(generators, dict):
        raise TypeError("Generators must be provided as a dictionary.")

    generator_states = {}

    if generators is not None:

        for name, generator in generators.items():

            if not isinstance(name, str):
                raise TypeError("Generator names must be strings.")

            if not isinstance(generator, torch.Generator):
                raise TypeError(
                    f"Generator '{name}' must be a torch.Generator."
                )

            generator_states[name] = generator.get_state()

    cuda_state = (
        torch.cuda.get_rng_state_all()
        if torch.cuda.is_available()
        else None
    )

    return {
        "torch": torch.get_rng_state(),
        "cuda": cuda_state,
        "python": random.getstate(),
        "generators": generator_states,
    }


# ============================================================
# restore_rng_state
# ============================================================

def restore_rng_state(state, generators=None):
    """
    Restore global and independent random number generator states.

    Args:
        state: Previously captured RNG state dictionary.
        generators: Optional dictionary mapping generator names
            to torch.Generator objects.
    """

    if not isinstance(state, dict):
        raise TypeError("RNG state must be a dictionary.")

    if "torch" not in state:
        raise ValueError("RNG state is missing the torch state.")

    if not isinstance(state["torch"], torch.Tensor):
        raise TypeError("Torch RNG state must be a tensor.")

    if generators is not None and not isinstance(generators, dict):
        raise TypeError("Generators must be provided as a dictionary.")

    torch.set_rng_state(state["torch"].cpu())

    cuda_state = state.get("cuda")

    if cuda_state is not None and torch.cuda.is_available():

        torch.cuda.set_rng_state_all(cuda_state)

    python_state = state.get("python")

    if python_state is not None:
        random.setstate(python_state)

    saved_generators = state.get("generators", {})

    if not isinstance(saved_generators, dict):
        raise TypeError("Saved generator states must be a dictionary.")

    if generators is not None:

        for name, generator in generators.items():

            if not isinstance(name, str):
                raise TypeError("Generator names must be strings.")

            if not isinstance(generator, torch.Generator):
                raise TypeError(
                    f"Generator '{name}' must be a torch.Generator."
                )

            if name not in saved_generators:
                raise ValueError(
                    f"RNG state is missing generator '{name}'."
                )

            generator_state = saved_generators[name]

            if not isinstance(generator_state, torch.Tensor):
                raise TypeError(
                    f"Generator state '{name}' must be a tensor."
                )

            generator.set_state(generator_state.cpu())


# ============================================================
# save_checkpoint
# ============================================================

def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    training_state,
    config,
    tokenizer,
    generators=None,
):
    """
    Save a complete training checkpoint.

    The checkpoint includes model, optimizer, scheduler,
    training progress, configuration, tokenizer, and RNG states.

    The file is written to a temporary path before replacing
    the destination file to reduce the risk of partial writes.

    Args:
        path: Destination checkpoint path.
        model: Model to save.
        optimizer: Optimizer to save.
        scheduler: Scheduler to save, or None.
        training_state: Current training progress.
        config: Training configuration.
        tokenizer: Tokenizer checkpoint data.
        generators: Optional independent torch.Generator objects.
    """

    _validate_path(path)
    _validate_training_state(training_state)
    _validate_config(config)

    if not isinstance(model, nn.Module):
        raise TypeError("Model must be a torch.nn.Module.")

    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("Optimizer must be a PyTorch optimizer.")

    if scheduler is not None:
        if not hasattr(scheduler, "state_dict"):
            raise TypeError("Scheduler must provide state_dict().")

    if tokenizer is None:
        raise ValueError("Tokenizer checkpoint cannot be None.")

    checkpoint_path = Path(path)

    checkpoint = {
        "format_version": 1,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "scheduler_state_dict": (
            scheduler.state_dict()
            if scheduler is not None
            else None
        ),

        "training_state": training_state,

        "rng_state": capture_rng_state(generators=generators),

        "config": config,

        "tokenizer": tokenizer,
    }

    checkpoint_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = checkpoint_path.with_name(
        checkpoint_path.name + ".tmp"
    )

    try:

        torch.save(
            checkpoint,
            temporary_path,
        )

        os.replace(
            temporary_path,
            checkpoint_path,
        )

    finally:

        if temporary_path.exists():
            temporary_path.unlink()


# ============================================================
# load_checkpoint
# ============================================================

def load_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    map_location="cpu",
    expected_config=None,
    restore_rng=True,
    generators=None,
):
    """
    Load a complete training checkpoint.

    Args:
        path: Checkpoint file path.
        model: Model whose parameters will be restored.
        optimizer: Optimizer whose state will be restored.
        scheduler: Scheduler whose state will be restored,
            or None when the checkpoint has no scheduler.
        map_location: Device used to load checkpoint tensors.
        expected_config: Optional configuration dictionary
            used to validate checkpoint compatibility.
        restore_rng: Whether to restore random number generator states.
        generators: Optional independent torch.Generator objects.

    Returns:
        dict: Loaded checkpoint data.
    """

    _validate_path(path)

    if not isinstance(model, nn.Module):
        raise TypeError("Model must be a torch.nn.Module.")

    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("Optimizer must be a PyTorch optimizer.")

    if not isinstance(restore_rng, bool):
        raise TypeError("restore_rng must be a boolean.")

    if expected_config is not None:
        _validate_config(expected_config)

    if generators is not None and not isinstance(generators, dict):
        raise TypeError("Generators must be provided as a dictionary.")

    checkpoint_path = Path(path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint file not found: {checkpoint_path}"
        )

    if not checkpoint_path.is_file():
        raise ValueError("Checkpoint path must point to a file.")

    checkpoint = torch.load(
        checkpoint_path,
        map_location=map_location,
        weights_only=False,
    )

    if not isinstance(checkpoint, dict):
        raise ValueError("Invalid checkpoint format.")

    required_keys = {
        "model_state_dict",
        "optimizer_state_dict",
        "scheduler_state_dict",
        "training_state",
        "rng_state",
        "config",
        "tokenizer",
    }

    missing_keys = required_keys - checkpoint.keys()

    if missing_keys:
        raise ValueError(
            f"Checkpoint is missing required keys: {sorted(missing_keys)}"
        )

    _validate_training_state(checkpoint["training_state"])
    _validate_config(checkpoint["config"])

    if expected_config is not None:

        for key, expected_value in expected_config.items():

            if key not in checkpoint["config"]:
                raise ValueError(
                    f"Checkpoint config is missing '{key}'."
                )

            actual_value = checkpoint["config"][key]

            if actual_value != expected_value:
                raise ValueError(
                    f"Checkpoint configuration mismatch for '{key}': "
                    f"expected {expected_value!r}, "
                    f"found {actual_value!r}."
                )

    saved_scheduler_state = checkpoint["scheduler_state_dict"]

    if scheduler is None and saved_scheduler_state is not None:
        raise ValueError(
            "Checkpoint contains a scheduler, but no scheduler was provided."
        )

    if scheduler is not None and saved_scheduler_state is None:
        raise ValueError(
            "A scheduler was provided, but the checkpoint has no scheduler state."
        )

    if scheduler is not None:
        if not hasattr(scheduler, "load_state_dict"):
            raise TypeError("Scheduler must provide load_state_dict().")

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    if scheduler is not None:

        scheduler.load_state_dict(
            saved_scheduler_state
        )

    if restore_rng:

        restore_rng_state(
            checkpoint["rng_state"],
            generators=generators,
        )

    return checkpoint