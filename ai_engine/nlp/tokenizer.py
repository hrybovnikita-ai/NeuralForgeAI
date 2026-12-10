import json
from pathlib import Path


class NeuralForgeTokenizer:

    def __init__(self):

        self.token_to_id = {}
        self.id_to_token = {}

        self.special_tokens = [
            "<PAD>",
            "<UNK>",
            "<BOS>",
            "<EOS>"
        ]

    def fit(self, text: str):

        characters = sorted(set(text))

        vocabulary = self.special_tokens + characters

        self.token_to_id = {
            token: index
            for index, token in enumerate(vocabulary)
        }

        self.id_to_token = {
            index: token
            for token, index in self.token_to_id.items()
        }

    def encode(self, text: str, add_special=False):

        unknown_id = self.token_to_id["<UNK>"]

        tokens = [
            self.token_to_id.get(char, unknown_id)
            for char in text
        ]

        if add_special:
            tokens = (
                [self.token_to_id["<BOS>"]]
                + tokens
                + [self.token_to_id["<EOS>"]]
            )

        return tokens

    def decode(self, tokens, skip_special=True):

        result = []

        for token_id in tokens:

            token = self.id_to_token.get(
                int(token_id),
                "<UNK>"
            )

            if skip_special and token in self.special_tokens:
                continue

            result.append(token)

        return "".join(result)

    @property
    def vocab_size(self):

        return len(self.token_to_id)

    def save(self, path):

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        path.write_text(
            json.dumps(
                self.token_to_id,
                ensure_ascii=False,
                indent=2
            ),
            encoding="utf-8"
        )

    def load(self, path):

        self.token_to_id = json.loads(
            Path(path).read_text(encoding="utf-8")
        )

        self.id_to_token = {
            index: token
            for token, index in self.token_to_id.items()
        }