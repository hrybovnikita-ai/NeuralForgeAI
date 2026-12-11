import argparse
import hashlib
from pathlib import Path

import torch
from torch.nn import functional as F

from ai_engine.nlp.llm_v2 import NeuralForgeLLMV2
from ai_engine.nlp.bpe_tokenizer import NeuralForgeBPETokenizer
from ai_engine.nlp.chat_template import ChatTemplate


ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = ROOT / "models"

TOKENIZER_PATH = MODEL_DIR / "llm_v2_tokenizer.json"


class NeuralForgeChat:
    def __init__(self, smoke=False, checkpoint=None, tokenizer_path=TOKENIZER_PATH):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        model_path = Path(checkpoint) if checkpoint else MODEL_DIR / (
            "llm_v2_sft_smoke_model.pt"
            if smoke else "llm_v2_sft_model.pt"
        )
        checkpoint = torch.load(
            model_path,
            map_location="cpu",
            weights_only=True
        )
        fingerprint = hashlib.sha256(
            Path(tokenizer_path).read_bytes()
        ).hexdigest()

        expected = checkpoint["fingerprints"][
            Path(tokenizer_path).name
        ]

        if fingerprint != expected:
            raise ValueError("Tokenizer checkpoint mismatch")

        self.tokenizer = NeuralForgeBPETokenizer()
        self.tokenizer.load(tokenizer_path)
        self.checkpoint_path = model_path

        self.model = NeuralForgeLLMV2(
            **checkpoint["config"]
        ).to(self.device)

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.eval()

        self.context_length = min(
            checkpoint.get("seq_len", 128),
            self.model.max_seq_len
        )

        print("Device:", self.device)
        print("Parameters:", self.model.count_parameters())
        print("SFT epoch:", checkpoint["epoch"])
        print("Context length:", self.context_length)

    def generate(
        self,
        prompt,
        max_new_tokens=80,
        temperature=0.7,
        top_k=40,
        top_p=0.9,
        system=None
    ):
        response = ""
        for response in self.stream(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            system=system,
        ):
            pass
        return response

    def stream(
        self,
        prompt,
        max_new_tokens=80,
        temperature=0.7,
        top_k=40,
        top_p=0.9,
        system=None
    ):
        if not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        if temperature <= 0:
            raise ValueError("Temperature must be positive")

        if max_new_tokens < 1:
            raise ValueError("Invalid token count")

        if top_k < 0 or not 0 < top_p <= 1:
            raise ValueError("Invalid sampling settings")

        formatted = ChatTemplate.format_prompt(prompt, system=system)

        tokens = [
            self.tokenizer.bos_id
        ] + self.tokenizer.encode(formatted)

        if len(tokens) >= self.context_length:
            raise ValueError("Prompt is too long")

        x = torch.tensor(
            [tokens],
            dtype=torch.long,
            device=self.device
        )

        generated = []
        token_limit = min(
            max_new_tokens,
            self.context_length - len(tokens)
        )

        previous = ""
        with torch.inference_mode():
            for _ in range(token_limit):
                logits = self.model(x)[:, -1, :]
                logits = logits / temperature
                for token in ["<PAD>", "<BOS>", "<UNK>"]:
                    token_id = self.tokenizer.tokenizer.token_to_id(token)
                    if token_id is not None:
                        logits[:, token_id] = float("-inf")

                if top_k > 0:
                    k = min(top_k, logits.size(-1))
                    values, _ = torch.topk(logits, k)
                    logits = logits.masked_fill(
                        logits < values[:, -1:],
                        float("-inf")
                    )

                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(
                        logits, descending=True
                    )
                    cumulative = torch.cumsum(
                        F.softmax(sorted_logits, dim=-1),
                        dim=-1
                    )
                    remove = cumulative > top_p
                    remove[:, 1:] = remove[:, :-1].clone()
                    remove[:, 0] = False
                    sorted_logits = sorted_logits.masked_fill(
                        remove, float("-inf")
                    )
                    logits = torch.full_like(
                        logits, float("-inf")
                    ).scatter(1, sorted_indices, sorted_logits)

                probabilities = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probabilities, num_samples=1)
                token_id = next_token.item()
                if token_id == self.tokenizer.eos_id:
                    break

                generated.append(token_id)
                x = torch.cat((x, next_token), dim=1)
                response = self.tokenizer.decode(generated).strip()
                if response != previous:
                    yield response
                    previous = response


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", type=str)
    parser.add_argument("--tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER_PATH)
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()

    torch.set_num_threads(args.cpu_threads)
    chat = NeuralForgeChat(smoke=args.smoke, checkpoint=args.checkpoint, tokenizer_path=args.tokenizer)

    if args.prompt:
        response = chat.generate(
            args.prompt,
            max_new_tokens=args.tokens,
            temperature=args.temperature
        )

        print("\nNeuralForge AI:", response)

    else:
        print("\nNeuralForge AI Chat")
        print("Type 'exit' to quit.\n")
        while True:
            try:
                prompt = input("You: ").strip()
                if prompt.lower() in ["exit", "quit"]:
                    break

                if not prompt:
                    continue

                response = chat.generate(
                    prompt,
                    max_new_tokens=args.tokens,
                    temperature=args.temperature
                )

                print("NeuralForge AI:", response)
                print()

            except (KeyboardInterrupt, EOFError):
                break

            except ValueError as error:
                print("Error:", error)
