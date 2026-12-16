
import time
from pathlib import Path

from src.tokenizer.bpe_tokenizer import BPETokenizer


def main():

    training_path = Path("data/processed/arabic_train.txt")

    training_text = training_path.read_text(encoding="utf-8")

    sample_sizes = [50_000, 100_000, 200_000]

    print("=" * 60)
    print("BPE TRAINING PERFORMANCE BENCHMARK")
    print("=" * 60)

    print("\nPython process ready.")
    print("Training measurements exclude file reading time.")

    for size in sample_sizes:

        sample_text = training_text[:size]

        start_time = time.perf_counter()

        tokenizer = BPETokenizer(
            training_text=sample_text,
            num_merges=100
        )

        elapsed_time = time.perf_counter() - start_time

        print(f"\nSample size: {size:,} characters")
        print(f"Training time: {elapsed_time:.3f} seconds")
        print(f"Vocabulary size: {tokenizer.vocab_size}")
        print(f"Learned merges: {len(tokenizer.merges)}")


if __name__ == "__main__":
    main()