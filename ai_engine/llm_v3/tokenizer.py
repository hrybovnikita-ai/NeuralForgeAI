
import json
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "datasets" / "llm_v3"
MODEL_DIR = ROOT / "models" / "llm_v3"

SPECIAL_TOKENS = [
    "<PAD>",
    "<UNK>",
    "<BOS>",
    "<EOS>",
    "<SYSTEM>",
    "<USER>",
    "<ASSISTANT>"
]


class NeuralForgeTokenizerV3:
    def __init__(self):
        self.tokenizer = Tokenizer(
            BPE(unk_token="<UNK>")
        )

        self.tokenizer.pre_tokenizer = ByteLevel(
            add_prefix_space=False
        )

        self.tokenizer.decoder = ByteLevelDecoder()

    def text_iterator(self, path):
        with open(path, encoding="utf-8") as file:
            for line in file:
                yield json.loads(line)["text"]

    def train(self, path, vocab_size=16384):
        trainer = BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=2,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=ByteLevel.alphabet(),
            show_progress=True
        )

        self.tokenizer.train_from_iterator(
            self.text_iterator(path),
            trainer=trainer
        )

    def encode(self, text):
        return self.tokenizer.encode(text).ids

    def decode(self, ids):
        return self.tokenizer.decode(ids)

    @property
    def vocab_size(self):
        return self.tokenizer.get_vocab_size()

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        if path.exists():
            raise FileExistsError(path)

        self.tokenizer.save(str(path))

    @classmethod
    def load(cls, path):
        instance = cls()
        instance.tokenizer = Tokenizer.from_file(str(path))
        return instance


if __name__ == "__main__":
    tokenizer = NeuralForgeTokenizerV3()

    tokenizer.train(DATA_DIR / "train.jsonl")

    tokenizer.save(MODEL_DIR / "tokenizer.json")

    print("Vocabulary:", tokenizer.vocab_size)

    samples = [
        "Artificial intelligence is amazing.",
        "Что такое искусственный интеллект?",
        "Що таке штучний інтелект?",
        "def hello():\n    print('Hello World')"
    ]

    for text in samples:
        ids = tokenizer.encode(text)
        decoded = tokenizer.decode(ids)

        print("\nOriginal:", text)
        print("Tokens:", ids)
        print("Decoded:", decoded)

        assert decoded == text

    print("\nTokenizer tests passed!")
