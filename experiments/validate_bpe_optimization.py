
import re
from collections import Counter
from pathlib import Path

from src.tokenizer.bpe_tokenizer import BPETokenizer


def reference_bpe(training_text, num_merges):

    segments = [
        segment
        for segment in re.findall(r"\s+|\S+", training_text)
        if not segment.isspace()
    ]

    word_frequencies = Counter(segments)

    word_tokens = {
        word: list(word)
        for word in word_frequencies
    }

    merges = []

    for _ in range(num_merges):

        pair_frequencies = Counter()

        for word, tokens in word_tokens.items():

            frequency = word_frequencies[word]

            for index in range(len(tokens) - 1):

                pair = (tokens[index], tokens[index + 1])

                pair_frequencies[pair] += frequency

        if not pair_frequencies:
            break

        best_pair = pair_frequencies.most_common(1)[0][0]

        merges.append(best_pair)

        for word in word_tokens:

            word_tokens[word] = BPETokenizer._merge_pair(
                word_tokens[word],
                best_pair
            )

    return merges


def main():

    training_path = Path("data/processed/arabic_train.txt")

    training_text = training_path.read_text(encoding="utf-8")

    sample_text = training_text[:50_000]

    num_merges = 100

    print("=" * 60)
    print("BPE OPTIMIZATION CORRECTNESS VALIDATION")
    print("=" * 60)

    reference_merges = reference_bpe(
        sample_text,
        num_merges
    )

    optimized_tokenizer = BPETokenizer(
        training_text=sample_text,
        num_merges=num_merges
    )

    optimized_merges = optimized_tokenizer.merges

    matching_merges = sum(
        old == new
        for old, new in zip(reference_merges, optimized_merges)
    )

    identical = reference_merges == optimized_merges

    print(f"\nReference merges: {len(reference_merges)}")
    print(f"Optimized merges: {len(optimized_merges)}")

    print(f"Matching merge positions: {matching_merges}")
    print(f"Merge sequences identical: {identical}")

    if not identical:

        for index, (old, new) in enumerate(
            zip(reference_merges, optimized_merges)
        ):

            if old != new:

                print(f"\nFirst difference at merge #{index + 1}")
                print("Reference:", old)
                print("Optimized:", new)
                break

    else:

        print("\nAll merge operations match perfectly.")


if __name__ == "__main__":
    main()