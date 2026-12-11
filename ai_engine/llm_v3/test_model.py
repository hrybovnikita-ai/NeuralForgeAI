from __future__ import annotations

import torch

from ai_engine.llm_v3.attention import GroupedQueryAttention, RotaryEmbedding, repeat_kv
from ai_engine.llm_v3.config import ModelConfig, TrainingConfig
from ai_engine.llm_v3.generation import generate
from ai_engine.llm_v3.model import NeuralForgeLLMV3
from ai_engine.llm_v3.transformer import RMSNorm, SwiGLU, TransformerBlock


def test_config_geometry() -> None:
    cfg = ModelConfig()
    assert cfg.vocab_size == 16384
    assert cfg.d_model == 512
    assert cfg.num_layers == 12
    assert cfg.num_heads == 8
    assert cfg.num_kv_heads == 4
    assert cfg.max_seq_len == 1024
    assert cfg.head_dim == 64
    assert cfg.num_heads % cfg.num_kv_heads == 0
    TrainingConfig()  # defaults construct cleanly
    print("config geometry OK")


def test_rope_and_gqa_shapes() -> None:
    cfg = ModelConfig()
    rope = RotaryEmbedding(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
    cos, sin = rope(32, torch.device("cpu"), torch.float32)
    assert cos.shape[-1] == cfg.head_dim
    assert sin.shape[-2] == 32

    x = torch.randn(2, 16, cfg.d_model)
    attn = GroupedQueryAttention(cfg)
    cos16, sin16 = rope(16, x.device, x.dtype)
    y = attn(x, cos16, sin16)
    assert y.shape == x.shape

    kv = torch.randn(2, cfg.num_kv_heads, 16, cfg.head_dim)
    repeated = repeat_kv(kv, cfg.num_heads // cfg.num_kv_heads)
    assert repeated.shape == (2, cfg.num_heads, 16, cfg.head_dim)
    print("RoPE + GQA shapes OK")


def test_rmsnorm_swiglu_block() -> None:
    cfg = ModelConfig()
    x = torch.randn(2, 8, cfg.d_model)
    y = RMSNorm(cfg.d_model)(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()

    ffn = SwiGLU(cfg)
    assert ffn(x).shape == x.shape

    rope = RotaryEmbedding(cfg.head_dim, cfg.max_seq_len)
    cos, sin = rope(8, x.device, x.dtype)
    block = TransformerBlock(cfg)
    out = block(x, cos, sin)
    assert out.shape == x.shape
    print("RMSNorm / SwiGLU / block OK")


def test_model_forward_weight_tying_checkpointing() -> None:
    cfg = ModelConfig()
    model = NeuralForgeLLMV3(cfg)
    assert model.lm_head.weight.data_ptr() == model.tok_embeddings.weight.data_ptr()

    counts = model.param_count()
    assert counts["unique"] > 0
    # Embedding + lm_head share storage; naive module weight sum must exceed unique.
    naive = (
        model.tok_embeddings.weight.numel()
        + model.lm_head.weight.numel()
        + sum(p.numel() for n, p in model.named_parameters() if "tok_embeddings" not in n and "lm_head" not in n)
    )
    assert counts["unique"] < naive

    x = torch.randint(0, cfg.vocab_size, (2, 32))
    y = torch.randint(0, cfg.vocab_size, (2, 32))
    out = model(x, labels=y)
    assert out["logits"].shape == (2, 32, cfg.vocab_size)
    assert torch.isfinite(out["loss"]).all()

    model.enable_gradient_checkpointing(True)
    model.train()
    out2 = model(x, labels=y)
    out2["loss"].backward()
    print(f"model forward OK | unique_params={counts['unique']:,}")


def test_generation_filters() -> None:
    cfg = ModelConfig()
    model = NeuralForgeLLMV3(cfg)
    prompt = torch.randint(0, cfg.vocab_size, (1, 8))
    out = generate(
        model,
        prompt,
        max_new_tokens=4,
        temperature=0.9,
        top_k=20,
        top_p=0.95,
    )
    assert out.shape[1] == prompt.shape[1] + 4
    print("generation OK")


@torch.no_grad()
def test_gpu_smoke_forward() -> None:
    if not torch.cuda.is_available():
        print("GPU smoke skipped: CUDA unavailable")
        return

    device = torch.device("cuda")
    cfg = ModelConfig()
    model = NeuralForgeLLMV3(cfg).to(device)
    model.enable_gradient_checkpointing(True)

    x = torch.randint(0, cfg.vocab_size, (1, 128), device=device)
    y = torch.randint(0, cfg.vocab_size, (1, 128), device=device)

    torch.cuda.reset_peak_memory_stats(device)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = model(x, labels=y)
        assert torch.isfinite(out["loss"]).all()

    peak = torch.cuda.max_memory_allocated(device) / (1024**3)
    print(
        f"GPU smoke OK | device={torch.cuda.get_device_name(device)} "
        f"| bf16={torch.cuda.is_bf16_supported()} | peak_vram={peak:.2f}GB "
        f"| loss={float(out['loss']):.4f}"
    )


def run_all() -> None:
    test_config_geometry()
    test_rope_and_gqa_shapes()
    test_rmsnorm_swiglu_block()
    test_model_forward_weight_tying_checkpointing()
    test_generation_filters()
    test_gpu_smoke_forward()
    print("\nAll architecture tests passed!")


if __name__ == "__main__":
    run_all()
