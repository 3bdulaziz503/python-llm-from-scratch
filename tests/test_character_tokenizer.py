from pathlib import Path

from src.tokenizer.tokenizer import CharacterTokenizer


def test_vocabulary_creation():
    tokenizer = CharacterTokenizer("hello")

    assert tokenizer.vocab_size == 5
    assert "<UNK>" not in tokenizer.vocabulary


def test_encode():
    tokenizer = CharacterTokenizer("abc")

    encoded = tokenizer.encode("abc")

    assert encoded == [
        tokenizer.stoi["a"],
        tokenizer.stoi["b"],
        tokenizer.stoi["c"]
    ]


def test_decode():
    tokenizer = CharacterTokenizer("abc")

    encoded = tokenizer.encode("abc")
    decoded = tokenizer.decode(encoded)

    assert decoded == "abc"


def test_unknown_character():
    tokenizer = CharacterTokenizer("abc")

    encoded = tokenizer.encode("a🙂")

    assert encoded[-1] == tokenizer.unk_token_id


def test_unknown_decode():
    tokenizer = CharacterTokenizer("abc")

    encoded = tokenizer.encode("a🙂")
    decoded = tokenizer.decode(encoded)

    assert decoded == "a<UNK>"


def test_empty_text():
    tokenizer = CharacterTokenizer("abc")

    assert tokenizer.encode("") == []
    assert tokenizer.decode([]) == ""


def test_tokenizer_independence():
    english_tokenizer = CharacterTokenizer("hello")
    arabic_tokenizer = CharacterTokenizer("مرحبا")

    assert english_tokenizer.vocabulary != arabic_tokenizer.vocabulary

    assert english_tokenizer.decode(
        english_tokenizer.encode("hello")
    ) == "hello"

    assert arabic_tokenizer.decode(
        arabic_tokenizer.encode("مرحبا")
    ) == "مرحبا"

def test_real_english_training_data():
    project_root = Path(__file__).resolve().parents[1]

    train_path = (
        project_root / "data" / "processed" / "train.txt"
    )

    with open(train_path, "r", encoding="utf-8") as file:
        training_text = file.read()

    tokenizer = CharacterTokenizer(training_text)

    sample = "Hello, Shakespeare!"

    encoded = tokenizer.encode(sample)
    decoded = tokenizer.decode(encoded)

    assert decoded == sample
    assert tokenizer.vocab_size == 66

def test_real_arabic_training_data():
    project_root = Path(__file__).resolve().parents[1]

    train_path = (
        project_root / "data" / "processed" / "arabic_train.txt"
    )

    with open(train_path, "r", encoding="utf-8") as file:
        training_text = file.read()

    tokenizer = CharacterTokenizer(training_text)

    sample = "اللغة العربية جميلة"

    encoded = tokenizer.encode(sample)
    decoded = tokenizer.decode(encoded)

    assert decoded == sample
    assert tokenizer.vocab_size == 657

def test_unknown_character_with_real_arabic_data():
    project_root = Path(__file__).resolve().parents[1]

    train_path = (
        project_root / "data" / "processed" / "arabic_train.txt"
    )

    with open(train_path, "r", encoding="utf-8") as file:
        training_text = file.read()

    tokenizer = CharacterTokenizer(training_text)

    encoded = tokenizer.encode("مرحبا🙂")

    assert encoded[-1] == tokenizer.unk_token_id

    decoded = tokenizer.decode(encoded)

    assert decoded == "مرحبا<UNK>"