#!/usr/bin/env python3
"""Open-weight foundation & specialist candidate catalog (ASCEND-5 §4,
plan-2 §3/§8). Entries record publisher URLs from the plans, parameter
counts and licenses *as published on the model cards at research time*;
``license_verified`` stays False until a human checks the current card —
this code never upgrades that flag itself. Feasibility is computed
against the actual detected hardware: a model that cannot run here is
``documented-only``, never silently downloaded.

Strategy outcome (documented in docs/FOUNDATION_MODEL_COMPARISON.md):
hybrid routing (D/C) — native Veyra models + deterministic tools run
today; a small CPU-feasible pretrained foundation (Qwen3-class 1.5–4B
quantized / Phi-class) is the recommended download target on the
user's machine; 20B+ models are teacher/distributed-compute candidates.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from ml.hardware.inspector import detect_hardware, feasibility_for_model
from ml.registry.registry import ModelRecord


def _rec(**kw: Any) -> ModelRecord:
    kw.setdefault("license_verified", None)  # type: ignore[attr-defined]
    return ModelRecord(**{k: v for k, v in kw.items() if k != "license_verified"})


FOUNDATION_CANDIDATES: List[Dict[str, Any]] = [
    {"model_id": "openai/gpt-oss-20b", "name": "GPT-OSS 20B", "publisher": "OpenAI",
     "url": "https://huggingface.co/openai/gpt-oss-20b", "parameter_count": 21_000_000_000,
     "active_parameters": 3_600_000_000, "context_length": 131072,
     "architecture": "MoE (Harmony format)", "modalities": ["text"],
     "license": "Apache-2.0 (verify on model card)", "license_verified": False,
     "capabilities": ["reasoning", "tool_calling", "structured_output", "agentic"],
     "hardware_requirements": ">=16 GB RAM fp16 / >=10 GB quantized; MXFP4 weights ~12 GB",
     "inference_runtime": "transformers / vLLM / llama.cpp (Harmony template required)",
     "fine_tuning_support": "LoRA/QLoRA via PEFT (verify)", "origin": "third-party",
     "known_limitations": ["Harmony chat format must be implemented exactly",
                           "too large for the 3.8 GB sandbox; teacher/candidate on user hardware"]},
    {"model_id": "openai/gpt-oss-120b", "name": "GPT-OSS 120B", "publisher": "OpenAI",
     "url": "https://huggingface.co/openai/gpt-oss-120b", "parameter_count": 120_000_000_000,
     "active_parameters": 5_100_000_000, "context_length": 131072,
     "architecture": "MoE (Harmony format)", "modalities": ["text"],
     "license": "Apache-2.0 (verify on model card)", "license_verified": False,
     "capabilities": ["reasoning", "tool_calling", "agentic"],
     "hardware_requirements": ">=80 GB RAM/GPU memory class hardware",
     "inference_runtime": "vLLM / transformers", "fine_tuning_support": "distillation teacher",
     "origin": "third-party", "known_limitations": ["not runnable on local $0 hardware"]},
    {"model_id": "deepseek-ai/DeepSeek-V4.1-Flash", "name": "DeepSeek V4.1 Flash (as named in plan)",
     "publisher": "DeepSeek", "url": "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash",
     "parameter_count": 284_000_000_000, "context_length": 1048576,
     "architecture": "MoE (verify exact config on card)", "modalities": ["text"],
     "license": "verify on model card", "license_verified": False,
     "capabilities": ["reasoning", "coding", "agentic"],
     "hardware_requirements": "datacenter/multi-GPU class",
     "inference_runtime": "vLLM/SGLang if architecture supported", "fine_tuning_support": "teacher only",
     "origin": "third-party",
     "known_limitations": ["extremely large; potential teacher/distributed candidate only",
                           "verify the exact repository/config exists before any use"]},
    {"model_id": "google/gemma-4-26B-A4B", "name": "Gemma 4 26B-A4B (as named in plan)",
     "publisher": "Google", "url": "https://huggingface.co/google/gemma-4-26B-A4B",
     "parameter_count": 26_000_000_000, "active_parameters": 4_000_000_000,
     "context_length": 262144, "architecture": "MoE multimodal (verify variant)",
     "modalities": ["text", "image", "audio (variant-dependent)"],
     "license": "Gemma Terms (verify; not Apache-2.0)", "license_verified": False,
     "capabilities": ["reasoning", "multimodal", "function_calling"],
     "hardware_requirements": ">=32 GB RAM quantized class",
     "inference_runtime": "transformers / llama.cpp", "fine_tuning_support": "LoRA via PEFT",
     "origin": "third-party", "known_limitations": ["Gemma license terms restrict redistribution — legal review required"]},
    {"model_id": "Qwen/Qwen3-4B-Instruct-2507", "name": "Qwen3 4B Instruct (CPU-feasible class)",
     "publisher": "Qwen/Alibaba", "url": "https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507",
     "parameter_count": 4_000_000_000, "context_length": 262144,
     "architecture": "Dense decoder (verify on card)", "modalities": ["text"],
     "license": "Apache-2.0 (verify on model card)", "license_verified": False,
     "capabilities": ["reasoning", "coding", "tool_calling", "instruction_following"],
     "hardware_requirements": "~8 GB fp16 / ~2.5-3 GB INT4 — feasible on an 8-16 GB laptop, tight on 4 GB",
     "inference_runtime": "transformers / llama.cpp GGUF", "fine_tuning_support": "LoRA/QLoRA via PEFT",
     "origin": "third-party",
     "known_limitations": ["sandbox (3.8 GB RAM, no HF network) cannot download/run it; user-machine candidate"]},
    {"model_id": "Qwen/Qwen3-1.7B", "name": "Qwen3 1.7B (small CPU candidate)",
     "publisher": "Qwen/Alibaba", "url": "https://huggingface.co/Qwen/Qwen3-1.7B",
     "parameter_count": 1_700_000_000, "context_length": 32768,
     "architecture": "Dense decoder", "modalities": ["text"],
     "license": "Apache-2.0 (verify on model card)", "license_verified": False,
     "capabilities": ["instruction_following", "coding (basic)", "reasoning (basic)"],
     "hardware_requirements": "~3.4 GB fp16 / ~1 GB INT4 — the realistic $0-CPU download target",
     "inference_runtime": "transformers / llama.cpp GGUF", "fine_tuning_support": "LoRA/QLoRA via PEFT",
     "origin": "third-party", "known_limitations": ["capability ceiling well below frontier models"]},
    {"model_id": "microsoft/phi-4-mini-instruct", "name": "Phi-4-mini instruct class",
     "publisher": "Microsoft", "url": "https://huggingface.co/microsoft/phi-4-mini-instruct",
     "parameter_count": 3_800_000_000, "context_length": 128000,
     "architecture": "Dense decoder", "modalities": ["text"],
     "license": "MIT (verify on model card)", "license_verified": False,
     "capabilities": ["reasoning", "coding", "math"],
     "hardware_requirements": "~8 GB fp16 / ~2.5 GB quantized",
     "inference_runtime": "transformers / ONNX", "fine_tuning_support": "LoRA via PEFT",
     "origin": "third-party", "known_limitations": ["verify current card/license before download"]},
]

SPECIALIST_CANDIDATES: List[Dict[str, Any]] = [
    {"model_id": "Qwen/Qwen3-Coder-Next", "name": "Qwen3-Coder-Next (as named in plan)",
     "publisher": "Qwen", "url": "https://huggingface.co/Qwen/Qwen3-Coder-Next",
     "parameter_count": 80_000_000_000, "active_parameters": 3_000_000_000,
     "context_length": 262144, "architecture": "MoE coding specialist",
     "modalities": ["text"], "license": "verify on model card", "license_verified": False,
     "capabilities": ["coding", "debugging", "repository_modification", "agentic"],
     "hardware_requirements": "full checkpoint storage >> activated-param memory; large-RAM/GPU class",
     "inference_runtime": "vLLM/transformers", "fine_tuning_support": "evaluate first",
     "origin": "third-party", "known_limitations": ["coding teacher candidate; not locally runnable"]},
    {"model_id": "microsoft/TRELLIS.2-4B", "name": "TRELLIS.2-4B", "publisher": "Microsoft",
     "url": "https://huggingface.co/microsoft/TRELLIS.2-4B", "parameter_count": 4_000_000_000,
     "context_length": 0, "architecture": "image-to-3D diffusion transformer",
     "modalities": ["image", "3d"], "license": "verify on model card", "license_verified": False,
     "capabilities": ["image_to_3d", "mesh_generation", "pbr_materials"],
     "hardware_requirements": "substantial GPU memory (see card); not CPU-runnable",
     "inference_runtime": "diffusers/custom pipeline (GPU)", "fine_tuning_support": "n/a",
     "origin": "third-party", "known_limitations": ["GPU-required; Veyra ships deterministic procedural 3D meanwhile"]},
    {"model_id": "openai/whisper-large-v3", "name": "Whisper large-v3", "publisher": "OpenAI",
     "url": "https://huggingface.co/openai/whisper-large-v3", "parameter_count": 1_550_000_000,
     "context_length": 0, "architecture": "encoder-decoder ASR", "modalities": ["audio", "text"],
     "license": "MIT (verify on card)", "license_verified": False,
     "capabilities": ["speech_to_text", "translation", "multilingual_asr"],
     "hardware_requirements": "~3 GB fp16 weights; CPU feasible slowly, GPU preferred",
     "inference_runtime": "faster-whisper / transformers pipeline", "fine_tuning_support": "fine-tunable",
     "origin": "third-party", "known_limitations": ["large-v3 is heavy for 4 GB RAM; use distil/base variants locally"]},
    {"model_id": "black-forest-labs/FLUX.1-schnell", "name": "FLUX.1-schnell (reference)",
     "publisher": "Black Forest Labs", "url": "https://huggingface.co/black-forest-labs/FLUX.1-schnell",
     "parameter_count": 12_000_000_000, "context_length": 0, "architecture": "text-to-image diffusion",
     "modalities": ["text", "image"], "license": "Apache-2.0 for schnell (verify; dev has non-commercial terms)",
     "license_verified": False, "capabilities": ["text_to_image"],
     "hardware_requirements": "GPU with >=12-16 GB VRAM class",
     "inference_runtime": "diffusers (GPU)", "fine_tuning_support": "LoRA via diffusers/peft",
     "origin": "third-party", "known_limitations": ["reference candidate only; GPU required"]},
]


def evaluate_candidates(candidates: List[Dict[str, Any]], hardware: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    hw = hardware or detect_hardware()
    evaluated = []
    for cand in candidates:
        feas = feasibility_for_model(int(cand.get("parameter_count") or 0), hardware=hw)
        entry = {**cand, "feasibility": feas,
                 "license_verified": bool(cand.get("license_verified", False)),
                 "download_recommendation": (
                     "candidate for user machine" if feas["verdict"] == "feasible"
                     else "do-not-download-here" if "infeasible" in feas["verdict"]
                     else "quantized-only candidate")}
        evaluated.append(entry)
    return evaluated


def candidate_records() -> List[ModelRecord]:
    records = []
    for cand in FOUNDATION_CANDIDATES + SPECIALIST_CANDIDATES:
        rec = ModelRecord(
            model_id=cand["model_id"], name=cand["name"], publisher=cand.get("publisher", ""),
            url=cand.get("url", ""), architecture=cand.get("architecture", ""),
            parameter_count=int(cand.get("parameter_count") or 0),
            active_parameters=cand.get("active_parameters"),
            context_length=int(cand.get("context_length") or 0),
            modalities=list(cand.get("modalities", [])), license=cand.get("license", ""),
            license_url=cand.get("url", ""), hardware_requirements=cand.get("hardware_requirements", ""),
            inference_runtime=cand.get("inference_runtime", ""),
            fine_tuning_support=cand.get("fine_tuning_support", ""),
            capabilities=list(cand.get("capabilities", [])),
            known_limitations=list(cand.get("known_limitations", [])),
            origin=cand.get("origin", "third-party"), status="under_review")
        records.append(rec)
    return records
