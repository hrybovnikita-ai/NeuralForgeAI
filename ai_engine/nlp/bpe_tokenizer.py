from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder


class NeuralForgeBPETokenizer:

    SPECIAL_TOKENS = [
        "<PAD>",
        "<UNK>",
        "<BOS>",
        "<EOS>"
    ]

    def __init__(self):

        self.tokenizer = Tokenizer(
            BPE(unk_token="<UNK>")
        )

        self.tokenizer.pre_tokenizer = ByteLevel(
            add_prefix_space=False
        )

        self.tokenizer.decoder = ByteLevelDecoder()

    def train(self, files, vocab_size=4096):

        trainer = BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=2,
            special_tokens=self.SPECIAL_TOKENS,
            initial_alphabet=ByteLevel.alphabet(),
            show_progress=True
        )

        self.tokenizer.train(
            [str(file) for file in files],
            trainer
        )

    def encode(self, text, add_special=False):

        ids = self.tokenizer.encode(
            text,
            add_special_tokens=False
        ).ids

        if add_special:
            ids = [self.bos_id] + ids + [self.eos_id]

        return ids

    def decode(self, ids, skip_special=True):

        return self.tokenizer.decode(
            ids,
            skip_special_tokens=skip_special
        )

    @property
    def vocab_size(self):
        return self.tokenizer.get_vocab_size()

    @property
    def pad_id(self):
        return self.tokenizer.token_to_id("<PAD>")

    @property
    def bos_id(self):
        return self.tokenizer.token_to_id("<BOS>")

    @property
    def eos_id(self):
        return self.tokenizer.token_to_id("<EOS>")

    def save(self, path):

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.tokenizer.save(str(path))

    def load(self, path):

        self.tokenizer = Tokenizer.from_file(
            str(path)
        )


if __name__ == "__main__":

    root = Path(__file__).resolve().parents[2]

    tokenizer = NeuralForgeBPETokenizer()

    tokenizer.train([
        root / "datasets/text/train.txt"
    ])

    tokenizer.save(
        root / "models/llm_v2_tokenizer.json"
    )

    text = "NeuralForge Artificial Intelligence"

    ids = tokenizer.encode(text)

    print("Vocabulary:", tokenizer.vocab_size)
    print("Original:", text)
    print("Tokens:", ids)
    print("Decoded:", tokenizer.decode(ids))

    assert tokenizer.decode(ids) == text

    print("Tokenizer test passed!")