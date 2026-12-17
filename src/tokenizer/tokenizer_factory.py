
from src.tokenizer.tokenizer import CharacterTokenizer
from src.tokenizer.bpe_tokenizer import BPETokenizer


# ==========================================
# 1. Create Tokenizer
# ==========================================

def create_tokenizer(
    training_text,
    tokenizer_type="character",
    num_merges=100
):
    """
    Create a Character or BPE tokenizer.

    Args:
        training_text: Text used to build the tokenizer.
        tokenizer_type: "character" or "bpe".
        num_merges: Number of BPE merge operations.

    Returns:
        An initialized tokenizer.
    """

    if tokenizer_type == "character":

        return CharacterTokenizer(training_text)

    elif tokenizer_type == "bpe":

        return BPETokenizer(
            training_text,
            num_merges=num_merges
        )

    else:

        raise ValueError(
            f"Unsupported tokenizer type: {tokenizer_type}. "
            "Choose 'character' or 'bpe'."
        )


# ==========================================
# 2. Convert Tokenizer to Checkpoint Data
# ==========================================

def tokenizer_to_checkpoint(tokenizer):
    """
    Convert tokenizer information into a dictionary
    that can be stored inside a model checkpoint.
    """

    if isinstance(tokenizer, CharacterTokenizer):

        tokenizer_type = "character"

        tokens = [
            tokenizer.itos[index]
            for index in range(tokenizer.vocab_size)
        ]

        vocabulary = list(tokenizer.vocabulary)

        merges = []

        tokenizer_config = {}

    elif isinstance(tokenizer, BPETokenizer):

        tokenizer_type = "bpe"

        # Preserve the exact token ID order.
        tokens = list(tokenizer.tokens)

        vocabulary = list(tokenizer.tokens)

        # Preserve merge order.
        merges = [
            list(pair)
            for pair in tokenizer.merges
        ]

        tokenizer_config = {
            "num_merges": tokenizer.num_merges
        }

    else:

        raise TypeError(
            "Unsupported tokenizer object."
        )

    return {
        "tokenizer_type": tokenizer_type,
        "tokenizer_vocabulary": vocabulary,
        "tokenizer_tokens": tokens,
        "tokenizer_merges": merges,
        "tokenizer_config": tokenizer_config,
        "unk_token": tokenizer.unk_token,
        "unk_token_id": tokenizer.unk_token_id
    }


# ==========================================
# 3. Restore Tokenizer from Checkpoint
# ==========================================

def restore_tokenizer(checkpoint):
    """
    Restore a tokenizer from checkpoint data.

    Supports:
        - New Character checkpoints
        - New BPE checkpoints
        - Legacy Character checkpoints
    """

    tokenizer_type = checkpoint.get(
        "tokenizer_type",
        "character"
    )

    # --------------------------------------
    # Restore Character Tokenizer
    # --------------------------------------

    if tokenizer_type == "character":

        tokens = checkpoint.get("tokenizer_tokens")

        if tokens is None:

            # Support older checkpoints that only
            # contain tokenizer_vocabulary.
            vocabulary = checkpoint.get(
                "tokenizer_vocabulary"
            )

            if vocabulary is None:

                raise ValueError(
                    "Checkpoint does not contain "
                    "tokenizer vocabulary."
                )

            unk_token = checkpoint.get(
                "unk_token",
                "<UNK>"
            )

            tokens = list(vocabulary) + [unk_token]

        unk_token = checkpoint.get(
            "unk_token",
            "<UNK>"
        )

        if not tokens or tokens[-1] != unk_token:

            raise ValueError(
                "Invalid Character tokenizer tokens."
            )

        vocabulary = tokens[:-1]

        tokenizer = CharacterTokenizer.__new__(
            CharacterTokenizer
        )

        tokenizer.vocabulary = list(vocabulary)

        tokenizer.unk_token = unk_token

        tokenizer.unk_token_id = len(vocabulary)

        tokenizer.stoi = {
            character: index
            for index, character in enumerate(vocabulary)
        }

        tokenizer.stoi[unk_token] = tokenizer.unk_token_id

        tokenizer.itos = {
            index: character
            for index, character in enumerate(vocabulary)
        }

        tokenizer.itos[tokenizer.unk_token_id] = unk_token

        tokenizer.vocab_size = len(tokens)

        if (
            tokenizer.unk_token_id
            != checkpoint.get(
                "unk_token_id",
                tokenizer.unk_token_id
            )
        ):

            raise ValueError(
                "Character tokenizer UNK ID mismatch."
            )

        return tokenizer

    # --------------------------------------
    # Restore BPE Tokenizer
    # --------------------------------------

    elif tokenizer_type == "bpe":

        tokens = checkpoint.get("tokenizer_tokens")

        merges = checkpoint.get("tokenizer_merges")

        tokenizer_config = checkpoint.get(
            "tokenizer_config",
            {}
        )

        if tokens is None or merges is None:

            raise ValueError(
                "BPE checkpoint must contain "
                "tokenizer_tokens and tokenizer_merges."
            )

        unk_token = checkpoint.get(
            "unk_token",
            "<UNK>"
        )

        if unk_token not in tokens:

            raise ValueError(
                "BPE vocabulary does not contain UNK token."
            )

        tokenizer = BPETokenizer.__new__(
            BPETokenizer
        )

        tokenizer.num_merges = tokenizer_config.get(
            "num_merges",
            len(merges)
        )

        tokenizer.merges = [
            tuple(pair)
            for pair in merges
        ]

        tokenizer.vocabulary = set(tokens)

        # Preserve the exact original token ordering.
        tokenizer.tokens = list(tokens)

        tokenizer.token_to_id = {
            token: index
            for index, token in enumerate(tokens)
        }

        tokenizer.id_to_token = {
            index: token
            for index, token in enumerate(tokens)
        }

        tokenizer.unk_token = unk_token

        tokenizer.unk_token_id = tokenizer.token_to_id[
            unk_token
        ]

        if (
            tokenizer.unk_token_id
            != checkpoint.get(
                "unk_token_id",
                tokenizer.unk_token_id
            )
        ):

            raise ValueError(
                "BPE tokenizer UNK ID mismatch."
            )

        return tokenizer

    else:

        raise ValueError(
            f"Unsupported tokenizer type in checkpoint: "
            f"{tokenizer_type}"
        )