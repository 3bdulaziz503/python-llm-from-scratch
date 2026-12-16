
import re
from collections import Counter, defaultdict


class BPETokenizer:
    """
    A simple Byte Pair Encoding (BPE) tokenizer
    implemented from scratch using Python's standard library.
    """

    def __init__(self, training_text, num_merges=100):

        if not isinstance(training_text, str):
            raise TypeError("training_text must be a string.")

        if not training_text:
            raise ValueError("training_text cannot be empty.")

        if not isinstance(num_merges, int) or isinstance(num_merges, bool):
            raise TypeError("num_merges must be an integer.")

        if num_merges < 0:
            raise ValueError("num_merges cannot be negative.")

        self.num_merges = num_merges
        self.merges = []
        self.vocabulary = set()

        self.unk_token = "<UNK>"

        # Split text into words and whitespace segments.
        segments = re.findall(r"\s+|\S+", training_text)

        # Count word frequencies.
        word_frequencies = Counter(
            segment
            for segment in segments
            if not segment.isspace()
        )

        # Store words as individual characters.
        word_tokens = {
            word: list(word)
            for word in word_frequencies
        }

        # Add initial characters to vocabulary.
        for character in training_text:
            self.vocabulary.add(character)

        # Learn BPE merges.
        self._learn_merges(word_tokens, word_frequencies)

        # Add an unknown token.
        self.vocabulary.add(self.unk_token)

        # Assign IDs to vocabulary tokens.
        self.tokens = sorted(self.vocabulary)

        self.token_to_id = {
            token: index
            for index, token in enumerate(self.tokens)
        }

        self.id_to_token = {
            index: token
            for token, index in self.token_to_id.items()
        }

        self.unk_token_id = self.token_to_id[self.unk_token]

    @staticmethod
    def _get_pair_frequencies(word_tokens, word_frequencies):

        pair_frequencies = Counter()

        for word, tokens in word_tokens.items():

            frequency = word_frequencies[word]

            for index in range(len(tokens) - 1):

                pair = (tokens[index], tokens[index + 1])

                pair_frequencies[pair] += frequency

        return pair_frequencies

    @staticmethod
    def _merge_pair(tokens, pair):

        merged_tokens = []
        index = 0

        while index < len(tokens):

            if (
                index < len(tokens) - 1
                and tokens[index] == pair[0]
                and tokens[index + 1] == pair[1]
            ):

                merged_tokens.append(pair[0] + pair[1])
                index += 2

            else:

                merged_tokens.append(tokens[index])
                index += 1

        return merged_tokens

    def _build_pair_index(
        self,
        word_tokens,
        word_frequencies,
        word_order
    ):

        pair_frequencies = Counter()
        pair_to_words = defaultdict(set)
        pair_first_positions = {}

        for word_index, (word, tokens) in enumerate(word_tokens.items()):

            word_order[word] = word_index

            frequency = word_frequencies[word]

            word_pairs = Counter(
                zip(tokens, tokens[1:])
            )

            for pair, count in word_pairs.items():

                pair_frequencies[pair] += count * frequency

                pair_to_words[pair].add(word)

                if pair not in pair_first_positions:

                    first_index = next(
                        index
                        for index in range(len(tokens) - 1)
                        if (
                            tokens[index],
                            tokens[index + 1]
                        ) == pair
                    )

                    pair_first_positions[pair] = (
                        word_index,
                        first_index
                    )

        return (
            pair_frequencies,
            pair_to_words,
            pair_first_positions
        )

    @staticmethod
    def _find_first_pair_position(
        pair,
        pair_to_words,
        word_tokens,
        word_order
    ):

        first_position = None

        for word in pair_to_words[pair]:

            tokens = word_tokens[word]

            for index in range(len(tokens) - 1):

                if (
                    tokens[index],
                    tokens[index + 1]
                ) == pair:

                    position = (
                        word_order[word],
                        index
                    )

                    if (
                        first_position is None
                        or position < first_position
                    ):

                        first_position = position

                    break

        return first_position

    def _learn_merges(self, word_tokens, word_frequencies):

        word_order = {}

        # Build pair indexes once.
        (
            pair_frequencies,
            pair_to_words,
            pair_first_positions
        ) = self._build_pair_index(
            word_tokens,
            word_frequencies,
            word_order
        )

        for _ in range(self.num_merges):

            if not pair_frequencies:
                break

            # Find the maximum pair frequency.
            max_frequency = max(pair_frequencies.values())

            # Preserve the reference algorithm's tie-breaking rule.
            best_pair = min(
                (
                    pair
                    for pair, frequency in pair_frequencies.items()
                    if frequency == max_frequency
                ),
                key=lambda pair: pair_first_positions[pair]
            )

            # Create a new token.
            new_token = best_pair[0] + best_pair[1]

            # Save the merge operation.
            self.merges.append(best_pair)

            # Add the new token to the vocabulary.
            self.vocabulary.add(new_token)

            # Find only words containing the selected pair.
            affected_words = list(
                pair_to_words.get(best_pair, set())
            )

            # Track pairs whose first positions may change.
            changed_pairs = set()

            for word in affected_words:

                frequency = word_frequencies[word]

                old_tokens = word_tokens[word]

                # Count pairs before applying the merge.
                old_pairs = Counter(
                    zip(old_tokens, old_tokens[1:])
                )

                changed_pairs.update(old_pairs)

                # Remove old pair contributions.
                for pair, count in old_pairs.items():

                    pair_frequencies[pair] -= count * frequency

                    pair_to_words[pair].discard(word)

                    if pair_frequencies[pair] <= 0:

                        del pair_frequencies[pair]

                # Apply the selected merge.
                new_tokens = self._merge_pair(
                    old_tokens,
                    best_pair
                )

                word_tokens[word] = new_tokens

                # Count pairs after applying the merge.
                new_pairs = Counter(
                    zip(new_tokens, new_tokens[1:])
                )

                changed_pairs.update(new_pairs)

                # Add new pair contributions.
                for pair, count in new_pairs.items():

                    pair_frequencies[pair] += count * frequency

                    pair_to_words[pair].add(word)

            # Update first positions only for affected pairs.
            for pair in changed_pairs:

                if pair in pair_to_words and pair_to_words[pair]:

                    pair_first_positions[pair] = (
                        self._find_first_pair_position(
                            pair,
                            pair_to_words,
                            word_tokens,
                            word_order
                        )
                    )

                else:

                    pair_to_words.pop(pair, None)
                    pair_first_positions.pop(pair, None)

    def encode(self, text):

        if not isinstance(text, str):
            raise TypeError("text must be a string.")

        encoded_tokens = []

        # Preserve whitespace and word boundaries.
        segments = re.findall(r"\s+|\S+", text)

        for segment in segments:

            if segment.isspace():

                tokens = list(segment)

            else:

                tokens = list(segment)

                # Apply learned merges in their original order.
                for pair in self.merges:

                    tokens = self._merge_pair(tokens, pair)

            encoded_tokens.extend(tokens)

        return [
            self.token_to_id.get(token, self.unk_token_id)
            for token in encoded_tokens
        ]

    def decode(self, token_ids):

        decoded_tokens = []

        for token_id in token_ids:

            if token_id not in self.id_to_token:
                raise ValueError(
                    f"Unknown token ID: {token_id}"
                )

            decoded_tokens.append(
                self.id_to_token[token_id]
            )

        return "".join(decoded_tokens)

    @property
    def vocab_size(self):

        return len(self.vocabulary)

    def __len__(self):

        return self.vocab_size