
import torch

from src.model.multi_head import Head, MultiHeadAttention


# ==========================================
# SHARED TEST CONFIGURATION
# ==========================================

BATCH_SIZE = 2
BLOCK_SIZE = 4
N_EMBD = 12
NUM_HEADS = 3
HEAD_SIZE = N_EMBD // NUM_HEADS
DROPOUT = 0.2


def create_model():
    return MultiHeadAttention(
        NUM_HEADS,
        N_EMBD,
        HEAD_SIZE,
        BLOCK_SIZE,
        DROPOUT
    )


# ==========================================
# TEST 1: OUTPUT SHAPE
# ==========================================

def test_output_shape():
    model = create_model()
    x = torch.randn(BATCH_SIZE, BLOCK_SIZE, N_EMBD)

    output = model(x)

    assert output.shape == (BATCH_SIZE, BLOCK_SIZE, N_EMBD)


# ==========================================
# TEST 2: HEAD INDEPENDENCE
# ==========================================

def test_heads_have_independent_parameters():
    model = create_model()

    for layer_name in ("query", "key", "value"):
        weights = [
            getattr(head, layer_name).weight
            for head in model.heads
        ]

        for i in range(len(weights)):
            for j in range(i + 1, len(weights)):
                assert weights[i].data_ptr() != weights[j].data_ptr()


# ==========================================
# TEST 3: SINGLE HEAD OUTPUT SHAPE
# ==========================================

def test_each_head_output_shape():
    head = Head(N_EMBD, HEAD_SIZE, BLOCK_SIZE, DROPOUT)
    x = torch.randn(BATCH_SIZE, BLOCK_SIZE, N_EMBD)

    output = head(x)

    assert output.shape == (BATCH_SIZE, BLOCK_SIZE, HEAD_SIZE)


# ==========================================
# TEST 4: CAUSAL MASK STRUCTURE
# ==========================================

def test_causal_mask():
    head = Head(N_EMBD, HEAD_SIZE, BLOCK_SIZE, DROPOUT)

    expected_mask = torch.tensor([
        [1, 0, 0, 0],
        [1, 1, 0, 0],
        [1, 1, 1, 0],
        [1, 1, 1, 1]
    ], dtype=torch.float32)

    assert torch.equal(head.tril, expected_mask)


# ==========================================
# TEST 5: CAUSAL MASK BEHAVIOR
# ==========================================

def test_future_tokens_do_not_affect_past_outputs():
    torch.manual_seed(42)

    head = Head(N_EMBD, HEAD_SIZE, BLOCK_SIZE, DROPOUT)
    head.eval()

    x = torch.randn(BATCH_SIZE, BLOCK_SIZE, N_EMBD)
    changed_x = x.clone()

    # Change a future token
    changed_x[:, 2, :] += 10

    with torch.no_grad():
        original_output = head(x)
        changed_output = head(changed_x)

    # Earlier positions must remain unchanged
    assert torch.allclose(
        original_output[:, :2, :],
        changed_output[:, :2, :],
        atol=1e-6
    )


# ==========================================
# TEST 6: DROPOUT
# ==========================================

def test_dropout_training_and_evaluation():
    model = create_model()
    x = torch.randn(BATCH_SIZE, BLOCK_SIZE, N_EMBD)

    model.train()

    output_1 = model(x)
    output_2 = model(x)

    assert not torch.equal(output_1, output_2)

    model.eval()

    output_3 = model(x)
    output_4 = model(x)

    assert torch.equal(output_3, output_4)


# ==========================================
# TEST 7: GRADIENT FLOW
# ==========================================

def test_gradient_flow():
    torch.manual_seed(42)

    model = create_model()
    x = torch.randn(BATCH_SIZE, BLOCK_SIZE, N_EMBD)

    model.train()

    output = model(x)
    loss = output.square().mean()

    loss.backward()

    for head in model.heads:
        for layer in (head.query, head.key, head.value):
            grad = layer.weight.grad

            assert grad is not None
            assert torch.isfinite(grad).all()
            assert torch.count_nonzero(grad).item() > 0

    projection_grad = model.proj.weight.grad

    assert projection_grad is not None
    assert torch.isfinite(projection_grad).all()
    assert torch.count_nonzero(projection_grad).item() > 0

