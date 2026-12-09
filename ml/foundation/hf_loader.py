#!/usr/bin/env python3
"""Hugging Face foundation backend (lazy, safetensors-only).

Implements the real integration path: when the user has downloaded a
compatible checkpoint locally (or on a machine with HF access), this
loads it with ``transformers`` using safetensors weights and its own
tokenizer/chat template, and generates through the same interface as
the native backend. In environments without the weights (including
this $0 sandbox, which cannot reach huggingface.co) it raises
``FoundationUnavailable`` with the exact reason — it never fabricates
a generation.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional


class FoundationUnavailable(RuntimeError):
    pass


class HuggingFaceBackend:
    def __init__(self, model_id_or_path: str, *, revision: str = "main",
                 quantization: Optional[str] = None, device_map: str = "auto"):
        self.model_id_or_path = model_id_or_path
        self.revision = revision
        self.quantization = quantization
        self.device_map = device_map
        self._model = None
        self._tokenizer = None
        self.loaded = False

    def _is_local(self) -> bool:
        return Path(self.model_id_or_path).exists()

    def load(self) -> None:
        if self.loaded:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise FoundationUnavailable(
                "transformers is not installed; install the optional foundation "
                "stack (pip install transformers) on the target machine") from exc
        if not self._is_local():
            # Remote hub ids require network + (for gated models) a token.
            if not os.getenv("HF_TOKEN") and not os.getenv("HUGGING_FACE_HUB_TOKEN"):
                available = self._check_cache()
                if not available:
                    raise FoundationUnavailable(
                        f"model {self.model_id_or_path!r} is not present locally and no "
                        "HF_TOKEN/HF access is available in this environment; download it "
                        "on the target machine first (see docs/FOUNDATION_MODEL_COMPARISON.md)")
        kwargs: Dict[str, Any] = {"trust_remote_code": False, "revision": self.revision}
        if self.quantization in ("4bit", "8bit"):
            try:
                from transformers import BitsAndBytesConfig
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=self.quantization == "4bit",
                    load_in_8bit=self.quantization == "8bit")
            except ImportError as exc:
                raise FoundationUnavailable("bitsandbytes is required for quantized loading") from exc
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_id_or_path, **{
                k: v for k, v in kwargs.items() if k != "quantization_config"})
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_id_or_path, device_map=self.device_map, **kwargs)
        except Exception as exc:
            raise FoundationUnavailable(f"failed to load {self.model_id_or_path}: {exc}") from exc
        self.loaded = True

    def _check_cache(self) -> bool:
        cache = Path(os.getenv("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
        if not cache.exists():
            return False
        slug = "models--" + self.model_id_or_path.replace("/", "--")
        return (cache / slug).exists()

    def unload(self) -> None:
        self._model = None
        self._tokenizer = None
        self.loaded = False

    def generate(self, prompt: str, *, max_new_tokens: int = 128, temperature: float = 0.7,
                 seed: Optional[int] = None, system: Optional[str] = None) -> Dict[str, Any]:
        self.load()
        assert self._model is not None and self._tokenizer is not None
        import torch
        messages: List[Dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        if getattr(self._tokenizer, "chat_template", None):
            text = self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            text = prompt  # base models without a template: raw prompt, honestly
        inputs = self._tokenizer(text, return_tensors="pt")
        inputs = {k: v.to(self._model.device) for k, v in inputs.items()}
        gen = torch.Generator(device=self._model.device)
        if seed is not None:
            gen.manual_seed(int(seed))
        with torch.no_grad():
            out = self._model.generate(
                **inputs, max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=temperature if temperature > 0 else None,
                generator=gen, pad_token_id=self._tokenizer.eos_token_id)
        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        return {"output": self._tokenizer.decode(new_tokens, skip_special_tokens=True),
                "model_id": self.model_id_or_path, "revision": self.revision,
                "provenance": f"third-party foundation ({self.model_id_or_path}@{self.revision})",
                "settings": {"max_new_tokens": max_new_tokens, "temperature": temperature, "seed": seed}}
