import argparse
import hashlib
from pathlib import Path

import torch
from torch.nn import functional as F

from ai_engine.nlp.llm_v2 import NeuralForgeLLMV2
from ai_engine.nlp.bpe_tokenizer import NeuralForgeBPETokenizer


ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "models/llm_v2_model.pt"
TOKENIZER_PATH = ROOT / "models/llm_v2_tokenizer.json"


class NeuralForgeGeneratorV2:
    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        checkpoint = torch.load(
            MODEL_PATH,
            map_location="cpu",
            weights_only=True
        )

        fingerprint = hashlib.sha256(
            TOKENIZER_PATH.read_bytes()
        ).hexdigest()

        expected = checkpoint["fingerprints"][
            TOKENIZER_PATH.name
        ]

        if fingerprint != expected:
            raise ValueError("Tokenizer checkpoint mismatch")

        self.tokenizer = NeuralForgeBPETokenizer()
        self.tokenizer.load(TOKENIZER_PATH)

        self.model = NeuralForgeLLMV2(
            **checkpoint["config"]
        ).to(self.device)

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.eval()

        print(f"Device: {self.device}")
        print(f"Parameters: {self.model.count_parameters()}")
        print(f"Checkpoint step: {checkpoint['step']}")

    @torch.inference_mode()
    def generate(
        self,
        prompt,
        max_new_tokens=100,
        temperature=0.8,
        top_k=40,
        top_p=0.9
    ):

        if not prompt:
            raise ValueError("Prompt cannot be empty")

        if temperature <= 0:
            raise ValueError("Temperature must be positive")

        if top_k < 0 or not 0 < top_p <= 1:
            raise ValueError("Invalid sampling settings")

        if max_new_tokens < 1:
            raise ValueError("Invalid token count")

        tokens = self.tokenizer.encode(prompt)

        x = torch.tensor(
            [tokens],
            dtype=torch.long,
            device=self.device
        )

        for _ in range(max_new_tokens):

            context = x[
                :, -self.model.max_seq_len:
            ]

            logits = self.model(context)[:, -1, :]

            logits = logits / temperature
            for token in self.tokenizer.SPECIAL_TOKENS:
                token_id = self.tokenizer.tokenizer.token_to_id(
                    token
                )
                logits[:, token_id] = float("-inf")

            if top_k > 0:
                k = min(top_k, logits.size(-1))
                values, _ = torch.topk(logits, k)
                logits = logits.masked_fill(
                    logits < values[:, -1:],
                    float("-inf")
                )

            # Top-P Sampling
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(
                    logits, descending=True
                )
                cumulative_probs = torch.cumsum(
                    F.softmax(sorted_logits, dim=-1),
                    dim=-1
                )
                remove = cumulative_probs > top_p
                remove[:, 1:] = remove[:, :-1].clone()
                remove[:, 0] = False
                sorted_logits = sorted_logits.masked_fill(
                    remove,
                    float("-inf")
                )

                logits = torch.full_like(
                    logits, float("-inf")
                ).scatter(
                    1,
                    sorted_indices,
                    sorted_logits
                )

            probabilities = F.softmax(
                logits, dim=-1
            )

            next_token = torch.multinomial(
                probabilities, num_samples=1
            )

            x = torch.cat(
                (x, next_token), dim=1
            )

        return self.tokenizer.decode(
            x[0].tolist()
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--prompt", default="ROMEO:"
    )
    parser.add_argument(
        "--tokens", type=int, default=100
    )
    parser.add_argument(
        "--temperature", type=float, default=0.8
    )
    parser.add_argument(
        "--top-k", type=int, default=40
    )
    parser.add_argument(
        "--top-p", type=float, default=0.9
    )
    args = parser.parse_args()
    generator = NeuralForgeGeneratorV2()
    result = generator.generate(
        prompt=args.prompt,
        max_new_tokens=args.tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p
    )

    print("\nNeuralForge LLM v2:\n")
    print(result)