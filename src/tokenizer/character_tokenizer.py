
# ==========================================
# Character-Level Tokenizer
# ==========================================

# 1. Import libraries

from pathlib import Path


# ==========================================
# 2. Locate Project Directory
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = (
    PROJECT_ROOT / "data" / "processed" / "train.txt"
)

VALIDATION_PATH = (
    PROJECT_ROOT / "data" / "processed" / "validation.txt"
)


# ==========================================
# 3. Load Training Data
# ==========================================

with open(TRAIN_PATH, "r", encoding="utf-8") as file:
    text = file.read()


# ==========================================
# 4. Build Vocabulary
# ==========================================

vocabulary = sorted(list(set(text)))

vocab_size = len(vocabulary)


# ==========================================
# 5. Create Character-to-Integer Mapping
# ==========================================

stoi = {
    character: index
    for index, character in enumerate(vocabulary)
}


# ==========================================
# 6. Create Integer-to-Character Mapping
# ==========================================

itos = {
    index: character
    for index, character in enumerate(vocabulary)
}


# ==========================================
# 7. Encoding Function
# ==========================================

def encode(input_text):

    return [
        stoi[character]
        for character in input_text
    ]


# ==========================================
# 8. Decoding Function
# ==========================================

def decode(token_ids):

    return "".join([
        itos[index]
        for index in token_ids
    ])


# ==========================================
# 9. Tokenizer Demo
# ==========================================

def run_demo():

    # Read validation data
    with open(
        VALIDATION_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        validation_text = file.read()

    # Check unknown characters
    unknown_characters = sorted(
        set(validation_text) - set(vocabulary)
    )

    print("\nUnknown Characters in Validation:")
    print(unknown_characters)

    print(
        f"Unknown Characters Count: "
        f"{len(unknown_characters)}"
    )

    # Sample text
    sample_text = "Hello, Shakespeare!"

    # Encode and decode
    encoded_text = encode(sample_text)

    decoded_text = decode(encoded_text)

    # Display results
    print("\n" + "=" * 50)
    print("CHARACTER-LEVEL TOKENIZER")
    print("=" * 50)

    print(f"Vocabulary Size: {vocab_size}")

    print("\nVocabulary:")
    print(vocabulary)

    print("\nOriginal Text:")
    print(sample_text)

    print("\nEncoded Text:")
    print(encoded_text)

    print("\nDecoded Text:")
    print(decoded_text)

    print("\nEncoding and Decoding Test:")

    print(
        f"Successful: "
        f"{sample_text == decoded_text}"
    )


# ==========================================
# 10. Run Demo Only When Executed Directly
# ==========================================

if __name__ == "__main__":

    run_demo()
