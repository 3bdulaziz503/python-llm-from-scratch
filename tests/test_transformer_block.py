
import pytest
import torch

from src.model.transformer_block import TransformerBlock


# ==========================================
# Helper Function
# ==========================================

def create_transformer_block():

    return TransformerBlock(
        n_embd=12,
        num_heads=3,
        head_size=4,
        block_size=8,
        dropout=0.2
    )


# ==========================================
# Test 1: Output Shape
# ==========================================

def test_transformer_block_output_shape():

    model = create_transformer_block()

    x = torch.randn(2, 4, 12)

    output = model(x)

    assert output.shape == x.shape


# ==========================================
# Test 2: Different Sequence Lengths
# ==========================================

@pytest.mark.parametrize(
    "batch_size, sequence_length",
    [
        (1, 1),
        (2, 4),
        (3, 8)
    ]
)
def test_transformer_block_different_shapes(
    batch_size,
    sequence_length
):

    model = create_transformer_block()

    x = torch.randn(batch_size, sequence_length, 12)

    output = model(x)

    assert output.shape == x.shape


# ==========================================
# Test 3: No NaN or Infinite Values
# ==========================================

def test_transformer_block_finite_output():

    model = create_transformer_block()

    x = torch.randn(2, 4, 12)

    output = model(x)

    assert torch.isfinite(output).all()


# ==========================================
# Test 4: Evaluation Determinism
# ==========================================

def test_transformer_block_eval_deterministic():

    model = create_transformer_block()

    model.eval()

    x = torch.randn(2, 4, 12)

    with torch.no_grad():

        output_1 = model(x)
        output_2 = model(x)

    assert torch.allclose(output_1, output_2)
