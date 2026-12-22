
import torch

from src.data.batching import load_datasets, get_batch


# ==========================================
# 1. Character Tokenizer Dataset Tests
# ==========================================

def test_load_english_datasets():

    train_data, val_data, tokenizer = load_datasets(
        language="english"
    )

    assert isinstance(train_data, torch.Tensor)
    assert isinstance(val_data, torch.Tensor)

    assert train_data.dtype == torch.long
    assert val_data.dtype == torch.long

    assert tokenizer.vocab_size == 66

    assert train_data.min() >= 0
    assert train_data.max() < tokenizer.vocab_size

    assert val_data.min() >= 0
    assert val_data.max() < tokenizer.vocab_size


def test_load_arabic_datasets():

    train_data, val_data, tokenizer = load_datasets(
        language="arabic"
    )

    assert isinstance(train_data, torch.Tensor)
    assert isinstance(val_data, torch.Tensor)

    assert train_data.dtype == torch.long
    assert val_data.dtype == torch.long

    assert tokenizer.vocab_size == 657

    assert train_data.min() >= 0
    assert train_data.max() < tokenizer.vocab_size

    assert val_data.min() >= 0
    assert val_data.max() < tokenizer.vocab_size


# ==========================================
# 2. BPE Tokenizer Dataset Tests
# ==========================================

def test_load_english_datasets_with_bpe():

    train_data, val_data, tokenizer = load_datasets(
        language="english",
        tokenizer_type="bpe",
        num_merges=100
    )

    assert isinstance(train_data, torch.Tensor)
    assert isinstance(val_data, torch.Tensor)

    assert train_data.dtype == torch.long
    assert val_data.dtype == torch.long

    assert tokenizer.__class__.__name__ == "BPETokenizer"

    assert len(tokenizer.merges) == 100

    assert train_data.min() >= 0
    assert train_data.max() < tokenizer.vocab_size

    assert val_data.min() >= 0
    assert val_data.max() < tokenizer.vocab_size


def test_load_arabic_datasets_with_bpe():

    train_data, val_data, tokenizer = load_datasets(
        language="arabic",
        tokenizer_type="bpe",
        num_merges=100
    )

    assert isinstance(train_data, torch.Tensor)
    assert isinstance(val_data, torch.Tensor)

    assert train_data.dtype == torch.long
    assert val_data.dtype == torch.long

    assert tokenizer.__class__.__name__ == "BPETokenizer"

    assert len(tokenizer.merges) == 100

    assert train_data.min() >= 0
    assert train_data.max() < tokenizer.vocab_size

    assert val_data.min() >= 0
    assert val_data.max() < tokenizer.vocab_size


# ==========================================
# 3. Batch Generation Tests
# ==========================================

def test_get_batch_shapes():

    data = torch.arange(100)

    batch_size = 4
    block_size = 8

    x, y = get_batch(
        data,
        batch_size,
        block_size
    )

    assert x.shape == (batch_size, block_size)
    assert y.shape == (batch_size, block_size)


def test_get_batch_target_shift():

    data = torch.arange(100)

    x, y = get_batch(
        data,
        batch_size=4,
        block_size=8
    )

    assert torch.equal(x[:, 1:], y[:, :-1])


def test_get_batch_reproducibility_with_generator():

    data = torch.arange(100)

    generator_1 = torch.Generator().manual_seed(42)
    generator_2 = torch.Generator().manual_seed(42)

    x1, y1 = get_batch(
        data,
        batch_size=4,
        block_size=8,
        generator=generator_1
    )

    # Change the global random state.
    torch.manual_seed(999)

    x2, y2 = get_batch(
        data,
        batch_size=4,
        block_size=8,
        generator=generator_2
    )

    assert torch.equal(x1, x2)
    assert torch.equal(y1, y2)