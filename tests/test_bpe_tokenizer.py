
import pytest

from src.tokenizer.bpe_tokenizer import BPETokenizer


def test_tokenizer_learns_merges():

    text = "low lower lowest low lower"

    tokenizer = BPETokenizer(
        training_text=text,
        num_merges=10
    )

    assert len(tokenizer.merges) > 0
    assert tokenizer.merges[0] == ("l", "o")


def test_tie_breaking_preserves_first_occurrence():

    text = "ab ac"

    tokenizer = BPETokenizer(
        training_text=text,
        num_merges=1
    )

    # Both pairs have the same frequency.
    # The pair appearing first in the text must be selected.
    assert tokenizer.merges[0] == ("a", "b")


def test_merge_pair():

    tokens = ["a", "a", "a"]

    merged = BPETokenizer._merge_pair(
        tokens,
        ("a", "a")
    )

    assert merged == ["aa", "a"]


def test_encode_decode_english():

    text = "low lower lowest"

    tokenizer = BPETokenizer(
        training_text=text,
        num_merges=10
    )

    encoded = tokenizer.encode(text)
    decoded = tokenizer.decode(encoded)

    assert decoded == text


def test_encode_decode_arabic():

    text = "السلام عليكم السلام عليكم"

    tokenizer = BPETokenizer(
        training_text=text,
        num_merges=20
    )

    encoded = tokenizer.encode(text)
    decoded = tokenizer.decode(encoded)

    assert decoded == text


def test_vocabulary_size():

    text = "banana band banana"

    tokenizer = BPETokenizer(
        training_text=text,
        num_merges=10
    )

    assert tokenizer.vocab_size == len(tokenizer.tokens)
    assert len(tokenizer) == tokenizer.vocab_size


def test_unknown_character_uses_unk_token():

    tokenizer = BPETokenizer(
        training_text="hello",
        num_merges=10
    )

    encoded = tokenizer.encode("hello🙂")

    assert encoded[-1] == tokenizer.unk_token_id

    assert tokenizer.decode(encoded) == "hello<UNK>"


def test_empty_training_text_raises_error():

    with pytest.raises(ValueError, match="cannot be empty"):
        BPETokenizer(training_text="")


def test_negative_num_merges_raises_error():

    with pytest.raises(ValueError, match="cannot be negative"):
        BPETokenizer(
            training_text="hello",
            num_merges=-1
        )


def test_invalid_training_text_type():

    with pytest.raises(TypeError, match="must be a string"):
        BPETokenizer(training_text=123)


def test_invalid_num_merges_type():

    with pytest.raises(TypeError, match="must be an integer"):
        BPETokenizer(
            training_text="hello",
            num_merges=1.5
        )


def test_invalid_token_id_raises_error():

    tokenizer = BPETokenizer(
        training_text="hello",
        num_merges=5
    )

    with pytest.raises(ValueError, match="Unknown token ID"):
        tokenizer.decode([9999])