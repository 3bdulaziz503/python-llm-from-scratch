
from pathlib import Path

from src.tokenizer.tokenizer import CharacterTokenizer
from src.tokenizer.bpe_tokenizer import BPETokenizer


# Load a sample from the Arabic training dataset.
training_path = Path("data/processed/arabic_train.txt")

training_text = training_path.read_text(
    encoding="utf-8"
)

# Use the same sample for both tokenizers.
sample_size = 50_000
sample_text = training_text[:sample_size]

print("=" * 50)
print("TOKENIZER COMPARISON")
print("=" * 50)

print(f"\nSample characters: {len(sample_text):,}")


# ----------------------------------------
# 1. Character-Level Tokenizer
# ----------------------------------------

character_tokenizer = CharacterTokenizer(sample_text)

character_encoded = character_tokenizer.encode(sample_text)

character_vocab_size = character_tokenizer.vocab_size
character_token_count = len(character_encoded)


# ----------------------------------------
# 2. BPE Tokenizer
# ----------------------------------------

bpe_tokenizer = BPETokenizer(
    training_text=sample_text,
    num_merges=100
)

bpe_encoded = bpe_tokenizer.encode(sample_text)

bpe_vocab_size = bpe_tokenizer.vocab_size
bpe_token_count = len(bpe_encoded)


# ----------------------------------------
# 3. Compare Results
# ----------------------------------------

token_reduction = (
    (character_token_count - bpe_token_count)
    / character_token_count
) * 100

print("\nCHARACTER TOKENIZER")
print(f"Vocabulary size: {character_vocab_size:,}")
print(f"Token count: {character_token_count:,}")

print("\nBPE TOKENIZER")
print(f"Vocabulary size: {bpe_vocab_size:,}")
print(f"Learned merges: {len(bpe_tokenizer.merges):,}")
print(f"Token count: {bpe_token_count:,}")

print("\nCOMPARISON")
print(
    f"Token reduction: {token_reduction:.2f}%"
)

print(
    f"Character average: "
    f"{len(sample_text) / character_token_count:.3f} characters/token"
)

print(
    f"BPE average: "
    f"{len(sample_text) / bpe_token_count:.3f} characters/token"
)


# ----------------------------------------
# 4. Verify Reconstruction
# ----------------------------------------

character_decoded = character_tokenizer.decode(
    character_encoded
)

bpe_decoded = bpe_tokenizer.decode(
    bpe_encoded
)

print("\nRECONSTRUCTION TESTS")
print(
    f"Character Tokenizer: "
    f"{character_decoded == sample_text}"
)

print(
    f"BPE Tokenizer: "
    f"{bpe_decoded == sample_text}"
)