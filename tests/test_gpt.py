
# ==========================================
# 1. Imports
# ==========================================

import torch
import pytest

from src.model.gpt import GPTLanguageModel


# ==========================================
# 2. Model Configuration
# ==========================================

@pytest.fixture
def model():

    model = GPTLanguageModel(
        vocab_size=100,
        block_size=8,
        embedding_dim=12,
        num_heads=3,
        num_layers=4,
        dropout=0.1
    )

    model.eval()

    return model


# ==========================================
# 3. Test Model Output Shape
# ==========================================

def test_gpt_output_shape(model):

    idx = torch.randint(0, 100, (2, 4))

    logits = model(idx)

    assert logits.shape == (2, 4, 100)


# ==========================================
# 4. Test Transformer Blocks
# ==========================================

def test_gpt_number_of_blocks(model):

    assert len(model.blocks) == 4


# ==========================================
# 5. Test Model Parameters
# ==========================================

def test_gpt_parameter_count(model):

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    assert total_parameters == 10012


# ==========================================
# 6. Test Input Longer Than Block Size
# ==========================================

def test_gpt_rejects_input_longer_than_block_size(model):

    idx = torch.randint(0, 100, (1, 9))

    with pytest.raises(ValueError):
        model(idx)


# ==========================================
# 7. Test Generation Output Shape
# ==========================================

def test_gpt_generation_shape(model):

    prompt = torch.randint(0, 100, (1, 4))

    generated = model.generate(
        prompt,
        max_new_tokens=10
    )

    assert generated.shape == (1, 14)


# ==========================================
# 8. Test Generated Tokens Are Appended
# ==========================================

def test_gpt_generation_preserves_prompt(model):

    prompt = torch.randint(0, 100, (1, 4))

    generated = model.generate(
        prompt,
        max_new_tokens=3
    )

    assert torch.equal(
        generated[:, :4],
        prompt
    )


# ==========================================
# 9. Test Generation With Long Prompt
# ==========================================

def test_gpt_generation_with_long_prompt(model):

    prompt = torch.randint(0, 100, (1, 10))

    generated = model.generate(
        prompt,
        max_new_tokens=2
    )

    assert generated.shape == (1, 12)

    assert torch.equal(
        generated[:, :10],
        prompt
    )


# ==========================================
# 10. Test Generation Does Not Calculate Gradients
# ==========================================

def test_gpt_generation_without_gradients(model):

    prompt = torch.randint(0, 100, (1, 4))

    generated = model.generate(
        prompt,
        max_new_tokens=2
    )

    assert not generated.requires_grad


# ==========================================
# 11. Test Dropout During Training
# ==========================================

def test_gpt_dropout_active_during_training(model):

    model.train()

    idx = torch.randint(0, 100, (2, 4))

    logits_first = model(idx)

    logits_second = model(idx)

    assert not torch.equal(
        logits_first,
        logits_second
    )


# ==========================================
# 12. Test Dropout Disabled During Evaluation
# ==========================================

def test_gpt_dropout_disabled_during_evaluation(model):

    model.eval()

    idx = torch.randint(0, 100, (2, 4))

    logits_first = model(idx)

    logits_second = model(idx)

    assert torch.equal(
        logits_first,
        logits_second
    )