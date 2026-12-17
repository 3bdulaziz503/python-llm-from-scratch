
# ==========================================
# Lesson 15: Integrating BPE into GPT
# Tokenizer Factory Tests
# ==========================================


# 1. Import Libraries

import pytest

from src.tokenizer.tokenizer_factory import (
    create_tokenizer,
    tokenizer_to_checkpoint,
    restore_tokenizer
)


# ==========================================
# 2. Define Test Data
# ==========================================

TRAINING_TEXT = (
    "hello world "
    "hello python "
    "hello world "
    "machine learning"
)


# ==========================================
# 3. Test Character Tokenizer Checkpoint
# ==========================================

def test_character_tokenizer_checkpoint_round_trip():

    tokenizer = create_tokenizer(
        TRAINING_TEXT,
        tokenizer_type="character"
    )

    checkpoint = tokenizer_to_checkpoint(tokenizer)

    checkpoint["config"] = {
        "vocab_size": tokenizer.vocab_size
    }

    restored_tokenizer = restore_tokenizer(checkpoint)

    # Validate Tokenizer Type

    assert checkpoint["tokenizer_type"] == "character"

    # Validate Vocabulary

    assert (
        restored_tokenizer.vocabulary
        == tokenizer.vocabulary
    )

    assert restored_tokenizer.vocab_size == tokenizer.vocab_size

    # Validate Token IDs

    assert restored_tokenizer.stoi == tokenizer.stoi

    assert restored_tokenizer.itos == tokenizer.itos

    # Validate Unknown Token

    assert restored_tokenizer.unk_token == tokenizer.unk_token

    assert restored_tokenizer.unk_token_id == tokenizer.unk_token_id

    # Validate Encoding and Decoding

    encoded_original = tokenizer.encode(TRAINING_TEXT)

    encoded_restored = restored_tokenizer.encode(TRAINING_TEXT)

    assert encoded_restored == encoded_original

    assert (
        restored_tokenizer.decode(encoded_restored)
        == tokenizer.decode(encoded_original)
    )


# ==========================================
# 4. Test BPE Tokenizer Checkpoint
# ==========================================

def test_bpe_tokenizer_checkpoint_round_trip():

    tokenizer = create_tokenizer(
        TRAINING_TEXT,
        tokenizer_type="bpe",
        num_merges=20
    )

    checkpoint = tokenizer_to_checkpoint(tokenizer)

    checkpoint["config"] = {
        "vocab_size": tokenizer.vocab_size,
        "num_merges": tokenizer.num_merges
    }

    restored_tokenizer = restore_tokenizer(checkpoint)

    # Validate Tokenizer Type

    assert checkpoint["tokenizer_type"] == "bpe"

    # Validate Token Ordering

    assert restored_tokenizer.tokens == tokenizer.tokens

    assert restored_tokenizer.token_to_id == tokenizer.token_to_id

    assert restored_tokenizer.id_to_token == tokenizer.id_to_token

    # Validate Vocabulary

    assert restored_tokenizer.vocabulary == tokenizer.vocabulary

    assert restored_tokenizer.vocab_size == tokenizer.vocab_size

    # Validate Merge Operations

    assert restored_tokenizer.merges == tokenizer.merges

    assert restored_tokenizer.num_merges == tokenizer.num_merges

    # Validate Unknown Token

    assert restored_tokenizer.unk_token == tokenizer.unk_token

    assert restored_tokenizer.unk_token_id == tokenizer.unk_token_id

    # Validate Encoding and Decoding

    encoded_original = tokenizer.encode(TRAINING_TEXT)

    encoded_restored = restored_tokenizer.encode(TRAINING_TEXT)

    assert encoded_restored == encoded_original

    assert (
        restored_tokenizer.decode(encoded_restored)
        == tokenizer.decode(encoded_original)
    )


# ==========================================
# 5. Test Legacy Character Checkpoint
# ==========================================

def test_legacy_character_checkpoint_restoration():

    tokenizer = create_tokenizer(
        TRAINING_TEXT,
        tokenizer_type="character"
    )

    checkpoint = tokenizer_to_checkpoint(tokenizer)

    # Simulate an older checkpoint that only
    # contains tokenizer_vocabulary and UNK data.

    checkpoint.pop("tokenizer_type")

    checkpoint.pop("tokenizer_tokens")

    checkpoint.pop("tokenizer_merges")

    checkpoint.pop("tokenizer_config")

    restored_tokenizer = restore_tokenizer(checkpoint)

    # Validate Legacy Restoration

    assert restored_tokenizer.vocabulary == tokenizer.vocabulary

    assert restored_tokenizer.vocab_size == tokenizer.vocab_size

    assert restored_tokenizer.stoi == tokenizer.stoi

    assert restored_tokenizer.itos == tokenizer.itos

    assert restored_tokenizer.unk_token == tokenizer.unk_token

    assert restored_tokenizer.unk_token_id == tokenizer.unk_token_id

    # Validate Encoding and Decoding

    encoded_original = tokenizer.encode(TRAINING_TEXT)

    encoded_restored = restored_tokenizer.encode(TRAINING_TEXT)

    assert encoded_restored == encoded_original

    assert (
        restored_tokenizer.decode(encoded_restored)
        == tokenizer.decode(encoded_original)
    )


# ==========================================
# 6. Test Unsupported Tokenizer Type
# ==========================================

def test_create_tokenizer_with_unsupported_type():

    with pytest.raises(ValueError, match="Unsupported tokenizer type"):

        create_tokenizer(
            TRAINING_TEXT,
            tokenizer_type="unsupported"
        )


# ==========================================
# 7. Test Invalid BPE Checkpoint
# ==========================================

def test_bpe_checkpoint_missing_merge_data():

    tokenizer = create_tokenizer(
        TRAINING_TEXT,
        tokenizer_type="bpe",
        num_merges=10
    )

    checkpoint = tokenizer_to_checkpoint(tokenizer)

    checkpoint.pop("tokenizer_merges")

    with pytest.raises(
        ValueError,
        match="tokenizer_tokens and tokenizer_merges"
    ):

        restore_tokenizer(checkpoint)