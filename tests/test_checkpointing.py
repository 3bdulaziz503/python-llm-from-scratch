
import pytest
import torch
import torch.nn as nn

from src.training.checkpointing import (
    capture_rng_state,
    restore_rng_state,
    save_checkpoint,
    load_checkpoint,
)


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def model():
    return nn.Linear(4, 2)


@pytest.fixture
def optimizer(model):
    return torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
    )


@pytest.fixture
def scheduler(optimizer):
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=10,
    )


@pytest.fixture
def training_state():
    return {
        "next_iteration": 5,
        "training_steps": 5,
        "training_history": [
            {
                "iteration": 0,
                "train_loss": 2.5,
                "validation_loss": 2.7,
                "learning_rate": 0.001,
            },
            {
                "iteration": 4,
                "train_loss": 2.1,
                "validation_loss": 2.3,
                "learning_rate": 0.0008,
            },
        ],
        "best_val_loss": 2.3,
        "best_iteration": 4,
        "patience_counter": 0,
        "early_stopping_triggered": False,
        "total_gradient_norm": 12.5,
        "max_gradient_norm": 4.5,
        "training_elapsed_time": 15.2,
    }


@pytest.fixture
def checkpoint_config():
    return {
        "language": "english",
        "tokenizer": "character",
        "vocab_size": 66,
        "block_size": 8,
        "batch_size": 16,
        "learning_rate": 0.001,
        "dropout": 0.1,
        "weight_decay": 0.01,
        "scheduler_enabled": True,
        "scheduler_t_max": 10,
    }


@pytest.fixture
def generators():
    return {
        "train": torch.Generator(device="cpu").manual_seed(42),
        "eval_train": torch.Generator(device="cpu").manual_seed(43),
        "eval_val": torch.Generator(device="cpu").manual_seed(44),
    }


# ============================================================
# Helper Functions
# ============================================================

def assert_optimizer_states_equal(actual_state, expected_state):
    assert actual_state.keys() == expected_state.keys()

    for parameter_id in expected_state:
        actual_parameter_state = actual_state[parameter_id]
        expected_parameter_state = expected_state[parameter_id]

        assert actual_parameter_state.keys() == expected_parameter_state.keys()

        for key, expected_value in expected_parameter_state.items():
            actual_value = actual_parameter_state[key]

            if isinstance(expected_value, torch.Tensor):
                assert isinstance(actual_value, torch.Tensor)
                assert torch.equal(actual_value, expected_value)
            else:
                assert actual_value == expected_value


# ============================================================
# capture_rng_state
# ============================================================

def test_capture_rng_state_returns_expected_keys():
    state = capture_rng_state()

    assert "torch" in state
    assert "cuda" in state


def test_capture_rng_state_contains_torch_tensor():
    state = capture_rng_state()

    assert isinstance(state["torch"], torch.Tensor)


def test_capture_rng_state_preserves_random_sequence():
    torch.manual_seed(42)

    state = capture_rng_state()

    expected = torch.rand(5)

    restore_rng_state(state)

    actual = torch.rand(5)

    assert torch.equal(actual, expected)


def test_capture_rng_state_preserves_independent_generator_states(generators):
    state = capture_rng_state(generators=generators)

    assert "generators" in state
    assert set(state["generators"].keys()) == set(generators.keys())

    for name in generators:
        assert isinstance(state["generators"][name], torch.Tensor)


# ============================================================
# restore_rng_state
# ============================================================

def test_restore_rng_state_rejects_invalid_state():
    with pytest.raises(TypeError):
        restore_rng_state("invalid")


def test_restore_rng_state_rejects_missing_torch_state():
    with pytest.raises(ValueError):
        restore_rng_state({})


def test_restore_rng_state_preserves_independent_generator_sequences(generators):
    state = capture_rng_state(generators=generators)

    expected_sequences = {
        name: torch.rand(5, generator=generator)
        for name, generator in generators.items()
    }

    for generator in generators.values():
        torch.rand(10, generator=generator)

    restore_rng_state(
        state,
        generators=generators,
    )

    for name, generator in generators.items():
        actual = torch.rand(5, generator=generator)

        assert torch.equal(
            actual,
            expected_sequences[name],
        )


# ============================================================
# save_checkpoint
# ============================================================

def test_save_checkpoint_creates_file(
    tmp_path,
    model,
    optimizer,
    scheduler,
    training_state,
    checkpoint_config,
):
    checkpoint_path = tmp_path / "latest.pt"

    save_checkpoint(
        path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        training_state=training_state,
        config=checkpoint_config,
        tokenizer={"type": "character"},
    )

    assert checkpoint_path.exists()


def test_save_checkpoint_preserves_required_sections(
    tmp_path,
    model,
    optimizer,
    scheduler,
    training_state,
    checkpoint_config,
):
    checkpoint_path = tmp_path / "latest.pt"

    save_checkpoint(
        path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        training_state=training_state,
        config=checkpoint_config,
        tokenizer={"type": "character"},
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    assert "model_state_dict" in checkpoint
    assert "optimizer_state_dict" in checkpoint
    assert "scheduler_state_dict" in checkpoint
    assert "training_state" in checkpoint
    assert "rng_state" in checkpoint
    assert "config" in checkpoint
    assert "tokenizer" in checkpoint


def test_save_checkpoint_without_scheduler(
    tmp_path,
    model,
    optimizer,
    training_state,
    checkpoint_config,
):
    checkpoint_path = tmp_path / "latest.pt"

    save_checkpoint(
        path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        scheduler=None,
        training_state=training_state,
        config=checkpoint_config,
        tokenizer={"type": "character"},
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    assert checkpoint["scheduler_state_dict"] is None


def test_save_checkpoint_preserves_independent_generators(
    tmp_path,
    model,
    optimizer,
    scheduler,
    training_state,
    checkpoint_config,
    generators,
):
    checkpoint_path = tmp_path / "latest.pt"

    save_checkpoint(
        path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        training_state=training_state,
        config=checkpoint_config,
        tokenizer={"type": "character"},
        generators=generators,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    saved_generators = checkpoint["rng_state"]["generators"]

    assert set(saved_generators.keys()) == set(generators.keys())

    for name in generators:
        assert isinstance(saved_generators[name], torch.Tensor)


# ============================================================
# load_checkpoint
# ============================================================

def test_load_checkpoint_restores_model(
    tmp_path,
    model,
    optimizer,
    scheduler,
    training_state,
    checkpoint_config,
):
    checkpoint_path = tmp_path / "latest.pt"

    save_checkpoint(
        path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        training_state=training_state,
        config=checkpoint_config,
        tokenizer={"type": "character"},
    )

    expected_parameters = [
        parameter.detach().clone()
        for parameter in model.parameters()
    ]

    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(10.0)

    load_checkpoint(
        path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
    )

    for actual, expected in zip(
        model.parameters(),
        expected_parameters,
    ):
        assert torch.equal(actual, expected)


def test_load_checkpoint_returns_training_state(
    tmp_path,
    model,
    optimizer,
    scheduler,
    training_state,
    checkpoint_config,
):
    checkpoint_path = tmp_path / "latest.pt"

    save_checkpoint(
        path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        training_state=training_state,
        config=checkpoint_config,
        tokenizer={"type": "character"},
    )

    result = load_checkpoint(
        path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
    )

    assert result["training_state"] == training_state
    assert result["config"] == checkpoint_config
    assert result["tokenizer"] == {"type": "character"}


def test_load_checkpoint_restores_optimizer_state(
    tmp_path,
    model,
    optimizer,
    scheduler,
    training_state,
    checkpoint_config,
):
    loss = model(torch.ones(2, 4)).sum()

    loss.backward()
    optimizer.step()

    checkpoint_path = tmp_path / "latest.pt"

    save_checkpoint(
        path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        training_state=training_state,
        config=checkpoint_config,
        tokenizer={"type": "character"},
    )

    expected_optimizer_state = optimizer.state_dict()

    for parameter in model.parameters():
        parameter.grad = None

    optimizer.state.clear()

    load_checkpoint(
        path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
    )

    actual_optimizer_state = optimizer.state_dict()

    assert_optimizer_states_equal(
        actual_optimizer_state["state"],
        expected_optimizer_state["state"],
    )


def test_load_checkpoint_restores_scheduler_state(
    tmp_path,
    model,
    optimizer,
    scheduler,
    training_state,
    checkpoint_config,
):
    loss = model(torch.ones(2, 4)).sum()

    loss.backward()
    optimizer.step()
    scheduler.step()

    checkpoint_path = tmp_path / "latest.pt"

    save_checkpoint(
        path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        training_state=training_state,
        config=checkpoint_config,
        tokenizer={"type": "character"},
    )

    expected_scheduler_state = scheduler.state_dict()

    optimizer.zero_grad(set_to_none=True)
    loss = model(torch.ones(2, 4)).sum()
    loss.backward()
    optimizer.step()
    scheduler.step()

    load_checkpoint(
        path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
    )

    assert scheduler.state_dict() == expected_scheduler_state


def test_load_checkpoint_restores_independent_generators(
    tmp_path,
    model,
    optimizer,
    scheduler,
    training_state,
    checkpoint_config,
    generators,
):
    checkpoint_path = tmp_path / "latest.pt"

    save_checkpoint(
        path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        training_state=training_state,
        config=checkpoint_config,
        tokenizer={"type": "character"},
        generators=generators,
    )

    expected_sequences = {
        name: torch.rand(5, generator=generator)
        for name, generator in generators.items()
    }

    for generator in generators.values():
        torch.rand(10, generator=generator)

    load_checkpoint(
        path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        generators=generators,
    )

    for name, generator in generators.items():
        actual = torch.rand(5, generator=generator)

        assert torch.equal(
            actual,
            expected_sequences[name],
        )


def test_load_checkpoint_rejects_missing_file(
    tmp_path,
    model,
    optimizer,
    scheduler,
):
    checkpoint_path = tmp_path / "missing.pt"

    with pytest.raises(FileNotFoundError):
        load_checkpoint(
            path=checkpoint_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
        )


def test_load_checkpoint_rejects_invalid_path_type(
    model,
    optimizer,
    scheduler,
):
    with pytest.raises(TypeError):
        load_checkpoint(
            path=123,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
        )