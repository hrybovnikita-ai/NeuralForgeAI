import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from ai_engine.nlp.tokenizer import NeuralForgeTokenizer
from ai_engine.nlp.llm_model import NeuralForgeLLM


ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "models/llm_model.pt"
TOKENIZER_PATH = ROOT / "models/llm_tokenizer.json"


class NeuralForgeGenerator:

    def __init__(self):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.tokenizer = NeuralForgeTokenizer()
        self.tokenizer.load(TOKENIZER_PATH)

        checkpoint = torch.load(
            MODEL_PATH,
            map_location=self.device,
            weights_only=True
        )

        self.model = NeuralForgeLLM(
            **checkpoint["config"]
        ).to(self.device)

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.eval()

    @torch.inference_mode()
    def generate(
        self,
        prompt,
        max_new_tokens=150,
        temperature=0.8,
        top_k=10,
        top_p=0.9
    ):

        if not prompt:
            raise ValueError("Prompt cannot be empty")

        if temperature <= 0:
            raise ValueError("Temperature must be positive")

        if top_k < 0 or not 0 < top_p <= 1:
            raise ValueError("Invalid sampling settings")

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

            logits = self.model(context)

            logits = logits[:, -1, :] / temperature

            # Exclude untrained special tokens
            for token in self.tokenizer.special_tokens:
                token_id = self.tokenizer.token_to_id[token]
                logits[:, token_id] = float("-inf")

            # Top-K sampling
            if top_k > 0:

                k = min(top_k, logits.size(-1))

                values, _ = torch.topk(logits, k)

                logits = logits.masked_fill(
                    logits < values[:, -1:],
                    float("-inf")
                )

            # Top-P sampling
            if top_p < 1.0:

                sorted_logits, sorted_indices = torch.sort(
                    logits,
                    descending=True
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
                probabilities,
                num_samples=1
            )

            x = torch.cat(
                (x, next_token),
                dim=1
            )

        continuation = self.tokenizer.decode(
            x[0, len(tokens):].tolist()
        )

        return prompt + continuation


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--prompt", type=str, default="NeuralForge"
    )

    parser.add_argument(
        "--tokens", type=int, default=150
    )

    parser.add_argument(
        "--temperature", type=float, default=0.8
    )

    parser.add_argument(
        "--top-k", type=int, default=10
    )

    parser.add_argument(
        "--top-p", type=float, default=0.9
    )

    args = parser.parse_args()

    generator = NeuralForgeGenerator()

    result = generator.generate(
        prompt=args.prompt,
        max_new_tokens=args.tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p
    )

    print("\nNeuralForge LLM:\n")
    print(result)