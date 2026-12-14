"""Local chat wrapper for NeuralForge LLM v3 checkpoints."""

from __future__ import annotations

from pathlib import Path

import torch
from tokenizers import Tokenizer

from ai_engine.llm_v3.chat_template import ChatTemplateV3
from ai_engine.llm_v3.config import ModelConfig
from ai_engine.llm_v3.dataset import MODEL_DIR, ROOT
from ai_engine.llm_v3.generation import generate_tokens
from ai_engine.llm_v3.model import NeuralForgeLLMV3
from ai_engine.local_device import pick_local_device


class NeuralForgeChatV3:
    def __init__(
        self,
        checkpoint: str | Path,
        tokenizer_path: str | Path | None = None,
        device: str = "auto",
    ):
        path = Path(checkpoint)
        if not path.is_absolute():
            path = ROOT / path
        if not path.is_file():
            raise FileNotFoundError(path)

        self.checkpoint_path = path
        self.device = torch.device(pick_local_device(device))
        tok_path = Path(tokenizer_path) if tokenizer_path else MODEL_DIR / "tokenizer.json"
        if not tok_path.is_absolute():
            tok_path = ROOT / tok_path
        self.tokenizer = Tokenizer.from_file(str(tok_path))
        self.bos_id = self.tokenizer.token_to_id("<BOS>")
        self.eos_id = self.tokenizer.token_to_id("<EOS>")
        if self.bos_id is None or self.eos_id is None:
            raise ValueError("Tokenizer missing BOS/EOS")

        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        cfg_dict = ckpt.get("model_config") or {}
        self.model_cfg = ModelConfig(**cfg_dict) if cfg_dict else ModelConfig()
        if self.tokenizer.get_vocab_size() != self.model_cfg.vocab_size:
            raise ValueError("Tokenizer vocabulary size does not match the checkpoint")
        ckpt_tok = ckpt.get("tokenizer_fingerprint")
        if ckpt_tok:
            from ai_engine.llm_v3.integrity import tokenizer_fingerprint

            current = tokenizer_fingerprint(tok_path)
            if current != ckpt_tok:
                raise ValueError(
                    "Tokenizer fingerprint mismatch between checkpoint and "
                    f"{tok_path}. Restore the matching tokenizer.json."
                )
        self.model = NeuralForgeLLMV3(self.model_cfg)
        # Use the exact snapshot whose tokenizer and configuration we checked.
        self.model.load_state_dict(ckpt["model_state"])
        del ckpt
        self.model.to(self.device)
        self.model.eval()

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
        system: str | None = None,
    ) -> str:
        text = ""
        for text in self.stream(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            system=system,
        ):
            pass
        return text

    def stream(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
        system: str | None = None,
    ):
        formatted = ChatTemplateV3.format_prompt(prompt, system=system)
        ids = [self.bos_id] + self.tokenizer.encode(formatted).ids
        input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
        acc: list[int] = []
        for token_id in generate_tokens(
            self.model,
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            eos_id=self.eos_id,
        ):
            if token_id == self.eos_id:
                break
            acc.append(token_id)
            yield self.tokenizer.decode(acc)
