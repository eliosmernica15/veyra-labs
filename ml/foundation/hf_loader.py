"""Local-only Hugging Face causal-LM backend with explicit provenance.

No download is performed. Remote repository identifiers must specify a full
40-character revision and already be in the local Hugging Face cache. Local
weight files must be safetensors, are hashed before loading, and are never
silently replaced with a native/random model. Tokenizer templates are required
for chat unless the caller explicitly opts in to raw prompting.

No third-party checkpoint was available in the development sandbox, so this
is an integration path, not a claim that any particular model has been loaded
or evaluated. Remote custom model/tokenizer code is deliberately disabled.
"""
from __future__ import annotations

import contextlib
import gc
import hashlib
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


class FoundationUnavailable(RuntimeError):
    pass


_GENERATION_LOCK = threading.Lock()


def _hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class HuggingFaceBackend:
    def __init__(self, model_id_or_path: str, *, revision: str = "main",
                 quantization: Optional[str] = None, device_map: str = "auto",
                 source_model_id: Optional[str] = None, allow_raw_prompt: bool = False,
                 expected_hashes: Optional[Dict[str, str]] = None):
        if quantization not in (None, "4bit", "8bit"):
            raise ValueError("quantization must be None, 4bit, or 8bit")
        self.model_id_or_path = model_id_or_path
        self.source_model_id = source_model_id or (None if Path(model_id_or_path).is_dir() else model_id_or_path)
        self.revision = revision
        self.quantization = quantization
        self.device_map = device_map
        self.allow_raw_prompt = allow_raw_prompt
        self.expected_hashes = dict(expected_hashes or {})
        self.artifact_hashes: Dict[str, str] = {}
        self._model = None
        self._tokenizer = None
        self.loaded = False

    def _resolve_local_snapshot(self) -> Path:
        path = Path(self.model_id_or_path)
        if path.is_dir():
            return path.resolve()
        if not re.fullmatch(r"[0-9a-fA-F]{40}", self.revision):
            raise FoundationUnavailable("cached hub IDs require a full 40-character commit revision; no downloads are performed")
        try:
            from huggingface_hub import snapshot_download
            resolved = snapshot_download(repo_id=self.model_id_or_path, revision=self.revision, local_files_only=True)
        except Exception as exc:
            raise FoundationUnavailable(f"pinned snapshot is not in the local cache; no download was attempted: {exc}") from exc
        return Path(resolved).resolve()

    def _manifest(self, path: Path) -> Dict[str, str]:
        weights = sorted(path.glob("*.safetensors"))
        if not weights:
            raise FoundationUnavailable("local snapshot has no safetensors weights; pickle weights are not accepted")
        # Hash all regular files, not just one shard/config: model-specific
        # tokenizers can depend on additional files. HF's cache uses file
        # symlinks into immutable blobs, which are hashed by content here.
        files = sorted(p for p in path.rglob("*") if p.is_file())
        if len(files) > 10_000 or any(".git" in p.relative_to(path).parts for p in files):
            raise FoundationUnavailable("snapshot has too many files or contains a Git repository")
        out = {p.relative_to(path).as_posix(): _hash(p) for p in files}
        for name, expected in self.expected_hashes.items():
            if not re.fullmatch(r"[0-9a-fA-F]{64}", expected) or out.get(name, "").lower() != expected.lower():
                raise FoundationUnavailable(f"artifact checksum mismatch or missing file: {name}")
        return out

    def inspect_artifacts(self) -> Dict[str, str]:
        """Hash local artifacts and perform a conservative memory preflight.

        The 70% guard applies to *free* RAM, but when this backend is
        re-inspected after its weights were already loaded (or co-resident
        with another model), already-resident weights must not count twice:
        a 1.5 GB specialist co-resident with a 0.5 GB native model on a
        14 GB machine was refused ("exceeds 70% of available") even though
        total RAM was ample. Already-loaded weights are excluded; a fresh
        load still needs weights <= 70% of *total* RAM and <= free RAM.
        """
        path = self._resolve_local_snapshot()
        weights = sorted(path.glob("*.safetensors"))
        total = sum(p.stat().st_size for p in weights)
        from ml.hardware.inspector import _mem_available_bytes, detect_hardware

        available = _mem_available_bytes()
        if available is None:
            raise FoundationUnavailable("currently available system RAM is unknown; refusing load")
        already_resident = total if self.loaded else 0
        needed = total - already_resident
        hardware = detect_hardware()
        total_ram = int(hardware.get("mem_total_bytes") or 0)
        if total_ram > 0 and needed > total_ram * .7:
            raise FoundationUnavailable("local weights exceed 70% of total system RAM; refusing load")
        if needed > available:
            raise FoundationUnavailable("local weights exceed currently available system RAM; refusing load")
        return self._manifest(path)

    def load(self) -> None:
        if self.loaded:
            return
        path = self._resolve_local_snapshot()
        manifest = self.inspect_artifacts()
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise FoundationUnavailable("transformers/torch are not installed; no model was loaded") from exc
        kwargs: Dict[str, Any] = {"trust_remote_code": False, "local_files_only": True}
        model_kwargs: Dict[str, Any] = {**kwargs, "use_safetensors": True, "device_map": self.device_map,
                                        "torch_dtype": "auto"}
        if self.quantization:
            try:
                from transformers import BitsAndBytesConfig
                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=self.quantization == "4bit", load_in_8bit=self.quantization == "8bit")
            except Exception as exc:
                raise FoundationUnavailable("bitsandbytes quantization is unavailable") from exc
        try:
            tokenizer = AutoTokenizer.from_pretrained(str(path), **kwargs)
            if not getattr(tokenizer, "chat_template", None) and not self.allow_raw_prompt:
                raise FoundationUnavailable("model tokenizer has no chat template; explicit raw-prompt opt-in required")
            model = AutoModelForCausalLM.from_pretrained(str(path), **model_kwargs)
            model.eval()
        except FoundationUnavailable:
            raise
        except Exception as exc:
            raise FoundationUnavailable(f"local safetensors load failed without remote code: {exc}") from exc
        self._tokenizer, self._model = tokenizer, model
        self.artifact_hashes = manifest
        self.loaded = True

    def unload(self) -> None:
        self._model = None
        self._tokenizer = None
        self.loaded = False
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def generate(self, prompt: str, *, max_new_tokens: int = 128, temperature: float = 0.7,
                 seed: Optional[int] = None, system: Optional[str] = None) -> Dict[str, Any]:
        messages = ([{"role": "system", "content": system}] if system is not None else [])
        messages.append({"role": "user", "content": prompt})
        return self.generate_chat(messages, max_new_tokens=max_new_tokens, temperature=temperature, seed=seed)

    def generate_chat(self, messages: List[Dict[str, str]], *, max_new_tokens: int = 128,
                      temperature: float = 0.7, seed: Optional[int] = None,
                      enable_thinking: Optional[bool] = None) -> Dict[str, Any]:
        """Generate from a bounded, explicitly supplied conversation; never execute tools.

        `enable_thinking` is forwarded only when explicitly supplied. Its
        semantics are model-template-specific and must be validated per model.
        """
        if (isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or
                not 1 <= max_new_tokens <= 4096 or isinstance(temperature, bool) or
                not isinstance(temperature, (int, float)) or not 0 <= temperature <= 2):
            raise ValueError("invalid generation parameters")
        if enable_thinking is not None and not isinstance(enable_thinking, bool):
            raise ValueError("enable_thinking must be a boolean or None")
        if (not isinstance(messages, list) or not 1 <= len(messages) <= 100 or
                any(not isinstance(m, dict) or set(m) != {"role", "content"} or
                    not isinstance(m["role"], str) or m["role"] not in {"system", "user", "assistant"} or
                    not isinstance(m["content"], str) or not m["content"].strip() for m in messages) or
                sum(len(m["content"]) for m in messages) > 200_000 or
                any(m["role"] == "system" for m in messages[1:]) or messages[-1]["role"] != "user"):
            raise ValueError("messages must be bounded text-only system/user/assistant messages ending with a user")
        self.load()
        assert self._model is not None and self._tokenizer is not None
        import torch
        template = bool(getattr(self._tokenizer, "chat_template", None))
        if template:
            template_args: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
            if enable_thinking is not None:
                template_args["enable_thinking"] = enable_thinking
            text = self._tokenizer.apply_chat_template(messages, **template_args)
        else:
            if len(messages) != 1 or enable_thinking is not None:
                raise ValueError("raw prompting supports only one user message without template options")
            text = messages[0]["content"]
        inputs = self._tokenizer(text, return_tensors="pt", add_special_tokens=not template)
        token_count = int(inputs["input_ids"].shape[-1])
        config = getattr(self._model, "config", None)
        candidates = [getattr(config, "max_position_embeddings", None),
                      getattr(self._tokenizer, "model_max_length", None)]
        limits = [limit for limit in candidates if isinstance(limit, int) and not isinstance(limit, bool)
                  and 0 < limit < 1_000_000_000]
        context_limit = min(limits) if limits else None
        if context_limit is not None and token_count + max_new_tokens > context_limit:
            raise ValueError("prompt plus requested generation exceeds the model's known context limit")
        inputs = {k: v.to(self._model.device) for k, v in inputs.items()}
        kwargs: Dict[str, Any] = {"max_new_tokens": max_new_tokens, "do_sample": temperature > 0,
                                  "pad_token_id": self._tokenizer.eos_token_id}
        if temperature > 0:
            kwargs["temperature"] = temperature
        # torch global RNG is protected for deterministic concurrent calls.
        started = time.perf_counter()
        with _GENERATION_LOCK, torch.no_grad():
            devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
            scope = torch.random.fork_rng(devices=devices) if seed is not None else contextlib.nullcontext()
            with scope:
                if seed is not None:
                    torch.manual_seed(int(seed))
                out = self._model.generate(**inputs, **kwargs)
        elapsed = time.perf_counter() - started
        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        return {"output": self._tokenizer.decode(new_tokens, skip_special_tokens=True),
                "model_id": self.source_model_id or "unknown local model", "local_path": self.model_id_or_path,
                "revision": self.revision if re.fullmatch(r"[0-9a-fA-F]{40}", self.revision) else "unpinned-local",
                "artifact_sha256": dict(self.artifact_hashes), "chat_template_used": template,
                "provenance": "third_party_foundation",
                "context_tokens": token_count, "context_limit": context_limit,
                "generated_tokens": int(new_tokens.shape[-1]), "generation_seconds": elapsed,
                "settings": {"max_new_tokens": max_new_tokens, "temperature": temperature,
                             "seed": seed, "enable_thinking": enable_thinking}}
