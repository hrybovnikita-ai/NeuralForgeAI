from __future__ import annotations

import torch
import torch.nn.functional as F

from ai_engine.llm_v3.model import NeuralForgeLLMV3


def top_k_top_p_filtering(
    logits: torch.Tensor,
    top_k: int = 0,
    top_p: float = 1.0,
) -> torch.Tensor:
    filtered = logits.clone()

    if top_k > 0:
        top_k = min(top_k, filtered.size(-1))
        threshold = torch.topk(filtered, top_k)[0][..., -1, None]
        filtered = torch.where(
            filtered < threshold,
            torch.full_like(filtered, float("-inf")),
            filtered,
        )

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(filtered, descending=True)
        cumulative = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        mask = cumulative - F.softmax(sorted_logits, dim=-1) >= top_p
        sorted_logits = sorted_logits.masked_fill(mask, float("-inf"))
        filtered = torch.full_like(filtered, float("-inf")).scatter(
            -1, sorted_indices, sorted_logits
        )

    return filtered


@torch.no_grad()
def generate_tokens(
    model: NeuralForgeLLMV3,
    input_ids: torch.Tensor,
    max_new_tokens: int = 64,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.9,
    eos_id: int | None = None,
):
    """Yield newly generated token ids one at a time (true streaming)."""
    model.eval()
    device = next(model.parameters()).device
    tokens = input_ids.to(device)

    if tokens.dim() == 1:
        tokens = tokens.unsqueeze(0)

    max_seq = model.config.max_seq_len

    for _ in range(max_new_tokens):
        context = tokens[:, -max_seq:]
        logits = model(context)["logits"][:, -1, :]

        if temperature <= 0:
            next_id = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            logits = top_k_top_p_filtering(logits, top_k=top_k, top_p=top_p)
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)

        tokens = torch.cat([tokens, next_id], dim=1)
        yield int(next_id.item())

        if eos_id is not None and bool((next_id == eos_id).all()):
            break


@torch.no_grad()
def generate(
    model: NeuralForgeLLMV3,
    input_ids: torch.Tensor,
    max_new_tokens: int = 64,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.9,
    eos_id: int | None = None,
) -> torch.Tensor:
    device = next(model.parameters()).device
    tokens = input_ids.to(device)
    if tokens.dim() == 1:
        tokens = tokens.unsqueeze(0)
    for token_id in generate_tokens(
        model,
        tokens,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        eos_id=eos_id,
    ):
        tokens = torch.cat(
            [tokens, torch.tensor([[token_id]], device=tokens.device, dtype=tokens.dtype)],
            dim=1,
        )
    return tokens
