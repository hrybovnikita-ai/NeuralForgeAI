"""Local chat for base Qwen2.5-1.5B-Instruct and optional LoRA adapters."""

from __future__ import annotations

import threading
from queue import Empty
from pathlib import Path

import torch

from ai_engine.local_device import pick_local_device
from ai_engine.qwen_lora.config import ROOT, QwenLoraConfig


class QwenChat:
    def __init__(
        self,
        model_id: str | None = None,
        adapter_path: str | Path | None = None,
        device: str = "auto",
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        cfg = QwenLoraConfig()
        self.model_id = model_id or cfg.model_id
        self.adapter_path = Path(adapter_path) if adapter_path else None
        if self.adapter_path and not self.adapter_path.is_absolute():
            self.adapter_path = ROOT / self.adapter_path

        self.device_str = pick_local_device(device)
        self.device = torch.device(self.device_str)
        dtype = torch.float32
        if self.device.type == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id, trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # A CUDA device_map preallocates one model-sized block. Small long-lived
        # CUDA allocations can pin that entire block after unloading the model.
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            trust_remote_code=True,
            dtype=dtype,
            use_kernels=False,
        ).to(self.device)
        if self.adapter_path and self.adapter_path.is_dir():
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, str(self.adapter_path))
        self.model.eval()
        self.checkpoint_path = self.adapter_path or Path(self.model_id)

    def _prompt_ids(self, prompt: str, system: str | None = None) -> torch.Tensor:
        messages = [
            {
                "role": "system",
                "content": system
                or "You are NeuralForge AI, a helpful multilingual assistant.",
            },
            {"role": "user", "content": prompt},
        ]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        return self.tokenizer(text, return_tensors="pt").input_ids.to(self.device)

    @torch.inference_mode()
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

    @torch.inference_mode()
    def stream(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
        system: str | None = None,
    ):
        from transformers import TextIteratorStreamer

        input_ids = self._prompt_ids(prompt, system=system)
        do_sample = temperature is not None and temperature > 0
        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
            timeout=1.0,
        )
        gen_kwargs = {
            "input_ids": input_ids,
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "temperature": max(temperature, 1e-5) if do_sample else None,
            "top_k": top_k if do_sample else None,
            "top_p": top_p if do_sample else None,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "streamer": streamer,
        }

        from transformers import StoppingCriteria, StoppingCriteriaList

        stopped = threading.Event()
        errors: list[Exception] = []

        class StopWhenClosed(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return stopped.is_set()

        gen_kwargs["stopping_criteria"] = StoppingCriteriaList([StopWhenClosed()])

        def generate_worker():
            try:
                # Inference mode is thread-local; the generator decorator does
                # not apply to the worker that actually executes the model.
                with torch.inference_mode():
                    self.model.generate(**gen_kwargs)
            except Exception as error:
                errors.append(error)
                streamer.on_finalized_text("", stream_end=True)

        thread = threading.Thread(target=generate_worker, daemon=True)
        thread.start()
        acc = ""
        try:
            while True:
                try:
                    piece = next(streamer)
                except Empty:
                    if errors:
                        raise RuntimeError("Qwen generation failed") from errors[0]
                    if not thread.is_alive():
                        raise RuntimeError("Qwen generation ended without completing the stream")
                    continue
                except StopIteration:
                    break
                acc += piece
                yield acc
            if errors:
                raise RuntimeError("Qwen generation failed") from errors[0]
        finally:
            stopped.set()
            thread.join(timeout=2.0)
