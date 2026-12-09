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
     "hardware_requirements": "~42 GB fp16 weights; publisher reports MXFP4 inference within 16 GB memory",
     "inference_runtime": "transformers / vLLM / llama.cpp (Harmony template required)",
     "fine_tuning_support": "LoRA/QLoRA via PEFT (verify)", "origin": "third-party",
     "known_limitations": ["Harmony chat format must be implemented exactly",
                           "too large for the 3.8 GB sandbox; teacher/candidate on user hardware"]},
    {"model_id": "openai/gpt-oss-120b", "name": "GPT-OSS 120B", "publisher": "OpenAI",
     "url": "https://huggingface.co/openai/gpt-oss-120b", "parameter_count": 117_000_000_000,
     "active_parameters": 5_100_000_000, "context_length": 131072,
     "architecture": "MoE (Harmony format)", "modalities": ["text"],
     "license": "Apache-2.0 (verify on model card)", "license_verified": False,
     "capabilities": ["reasoning", "tool_calling", "agentic"],
     "hardware_requirements": ">=80 GB RAM/GPU memory class hardware",
     "inference_runtime": "vLLM / transformers", "fine_tuning_support": "distillation teacher",
     "origin": "third-party", "known_limitations": ["not runnable on local $0 hardware"]},
    {"model_id": "deepseek-ai/DeepSeek-V4.1-Flash", "name": "DeepSeek V4.1 Flash (as named in plan)",
     "publisher": "DeepSeek", "url": "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash",
     "parameter_count": 748_000_000_000, "active_parameters": 16_000_000_000, "context_length": 1048576,
     "architecture": "at least approximately 552B backbone plus 196B Engram; 8B active prefill/16B decode (card claims; other stored parameters possible)",
     "modalities": ["text", "image"],
     "license": "MIT (publisher card; rights review still required)", "license_verified": False,
     "capabilities": ["reasoning", "coding", "agentic"],
     "hardware_requirements": "datacenter/multi-GPU class",
     "inference_runtime": "vLLM/SGLang if architecture supported", "fine_tuning_support": "teacher only",
     "origin": "third-party",
     "known_limitations": ["extremely large; potential teacher/distributed candidate only",
                           "verify the exact repository/config exists before any use"]},
    {"model_id": "google/gemma-4-26B-A4B", "name": "Gemma 4 26B-A4B (as named in plan)",
     "publisher": "Google", "url": "https://huggingface.co/google/gemma-4-26B-A4B",
     "parameter_count": 25_200_000_000, "active_parameters": 3_800_000_000,
     "context_length": 262144, "architecture": "MoE multimodal, 25.2B total plus vision encoder per card",
     "modalities": ["text", "image"],
     "license": "Apache-2.0 for Gemma 4 (publisher card; review exact model terms)", "license_verified": False,
     "capabilities": ["reasoning", "multimodal", "function_calling"],
     "hardware_requirements": ">=32 GB RAM quantized class",
     "inference_runtime": "transformers / llama.cpp", "fine_tuning_support": "LoRA via PEFT",
     "origin": "third-party", "known_limitations": ["Gemma 4 card lists Apache-2.0; do not generalize license to other Gemma generations", "rights review required"]},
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
    {"model_id": "Qwen/Qwen4-35B-A3B", "name": "Qwen4 35B-A3B (researched Dec 2026)",
     "publisher": "Qwen/Alibaba", "url": "https://huggingface.co/Qwen/Qwen4-35B-A3B",
     "parameter_count": 57_000_000_000, "active_parameters": 3_000_000_000,
     "context_length": 1048576, "architecture": "MoE hybrid: Gated DeltaNet + Qwen Sparse Attention, ViT encoder, 20B n-gram embedding + 2B MTP (35B main + extras ≈57B stored)",
     "modalities": ["text", "image", "video"],
     "license": "Apache-2.0 (published on model card Dec 2026)", "license_verified": False,
     "capabilities": ["reasoning", "coding", "agentic", "multimodal", "long_context"],
     "hardware_requirements": "FULL checkpoint storage counts: BF16 ≈114 GB, Q4_K_M ≈37 GB — infeasible locally; Tier C / big-RAM laptop candidate",
     "inference_runtime": "model-specific Transformers/vLLM/SGLang/llama.cpp; exact build and tokenizer compatibility must be verified",
     "fine_tuning_support": "LoRA via PEFT where supported (verify runtime)",
     "origin": "third-party",
     "known_limitations": ["active-param count (3B) must never be used as storage estimate",
                           "thinking-mode sampling settings are model-specific (temp 1.0/top_p 0.95)",
                           "no independent evaluation reproduced here",
                           "reference tokenizer requires custom code; the no-remote-code HF backend may be incompatible"]},
    {"model_id": "deepseek-ai/DeepSeek-V4.1-Flash-1017", "name": "DeepSeek V4.1 Flash 1017 (researched Oct 2026)",
     "publisher": "DeepSeek", "url": "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017",
     "parameter_count": 763_000_000_000, "active_parameters": None,
     "context_length": 1048576, "architecture": "763B total displayed on this variant's Hub page; exact active parameter count requires verification",
     "modalities": ["text", "image"],
     "license": "MIT (published on model card)", "license_verified": False,
     "capabilities": ["reasoning", "coding", "agentic", "vision"],
     "hardware_requirements": "datacenter class (~510 GB weights; Engram tables SSD-offloadable in some runtimes)",
     "inference_runtime": "vLLM recipe / llama.cpp b11870+ (per community quant notes; verify upstream)",
     "fine_tuning_support": "teacher only for Veyra",
     "origin": "third-party",
     "known_limitations": ["no Jinja chat template shipped — encoding.py reference format required",
                           "publisher-reported benchmarks only; not reproduced here", "absolutely not downloadable on $0 local hardware"]},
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
     "url": "https://huggingface.co/microsoft/TRELLIS.2-4B", "requires_gpu": True, "min_vram_bytes": 24 * 1024**3, "parameter_count": 4_000_000_000,
     "context_length": 0, "architecture": "image-to-3D diffusion transformer",
     "modalities": ["image", "3d"], "license": "MIT for TRELLIS.2 weights/code; DINOv3 image encoder under separate DINOv3 License", "license_verified": False,
     "capabilities": ["image_to_3d", "mesh_generation", "pbr_materials"],
     "hardware_requirements": "NVIDIA GPU ≥24 GB (verified A100/H100 per upstream repo); not CPU-runnable",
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
     "requires_gpu": True, "min_vram_bytes": 12 * 1024**3, "parameter_count": 12_000_000_000, "context_length": 0, "architecture": "text-to-image diffusion",
     "modalities": ["text", "image"], "license": "Apache-2.0 for schnell (verify; dev has non-commercial terms)",
     "license_verified": False, "capabilities": ["text_to_image"],
     "hardware_requirements": "GPU with >=12-16 GB VRAM class",
     "inference_runtime": "diffusers (GPU)", "fine_tuning_support": "LoRA via diffusers/peft",
     "origin": "third-party", "known_limitations": ["reference candidate only; GPU required"]},
    {"model_id": "black-forest-labs/FLUX.2-klein-4B", "name": "FLUX.2 [klein] 4B (researched 2026)",
     "publisher": "Black Forest Labs", "url": "https://huggingface.co/black-forest-labs/FLUX.2-klein-4B",
     "requires_gpu": True, "min_vram_bytes": 13 * 1024**3, "parameter_count": 4_000_000_000, "context_length": 0, "architecture": "rectified flow transformer, text-to-image + multi-reference editing",
     "modalities": ["text", "image"], "license": "Apache-2.0 for klein-4B (9B/dev variants are non-commercial — do not confuse)",
     "license_verified": False, "capabilities": ["text_to_image", "image_editing"],
     "hardware_requirements": "≈13 GB VRAM (RTX 3090/4070 class)",
     "inference_runtime": "diffusers / ComfyUI (GPU)", "fine_tuning_support": "LoRA (base variant)",
     "origin": "third-party", "known_limitations": ["GPU required; variant licenses differ within the family"]},
    {"model_id": "Qwen/Qwen3-ASR-0.6B-hf", "name": "Qwen3-ASR-0.6B-hf (researched 2026)",
     "publisher": "Qwen/Alibaba", "url": "https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf",
     "parameter_count": 800_000_000, "context_length": 0, "architecture": "audio encoder + LM decoder ASR (0.6B tier, 0.8B stored)",
     "modalities": ["audio", "text"], "license": "Apache-2.0 (published)", "license_verified": False,
     "capabilities": ["speech_to_text", "language_identification", "streaming_asr"],
     "hardware_requirements": "~1.6 GB fp16 weights — the most CPU-feasible new specialist; still needs download on user machine",
     "inference_runtime": "transformers (native support noted on card) / GGUF builds exist",
     "fine_tuning_support": "fine-tunable per card", "origin": "third-party",
     "known_limitations": ["52 languages/dialects claimed by publisher; English WER not reproduced here"]},
    {"model_id": "Wan-AI/Wan2.2-TI2V-5B", "name": "Wan2.2 TI2V-5B (researched 2026)",
     "publisher": "Alibaba Wan team", "url": "https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B",
     "requires_gpu": True, "min_vram_bytes": 24 * 1024**3, "parameter_count": 5_000_000_000, "context_length": 0, "architecture": "text/image-to-video diffusion (720p)",
     "modalities": ["text", "image", "video"], "license": "Apache-2.0 (repository)", "license_verified": False,
     "capabilities": ["text_to_video", "image_to_video"],
     "hardware_requirements": "≥24 GB VRAM with offloading (80 GB recommended); A14B variants ≥80 GB",
     "inference_runtime": "diffusers/official code (GPU)", "fine_tuning_support": "LoRA ecosystems exist (verify)",
     "origin": "third-party", "known_limitations": ["GPU-only; HunyuanVideo licenses exclude some territories — Wan is Apache-2.0"]},
]


def evaluate_candidates(candidates: List[Dict[str, Any]], hardware: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    hw = hardware if hardware is not None else detect_hardware()
    evaluated = []
    for cand in candidates:
        feas = feasibility_for_model(int(cand.get("parameter_count") or 0), hardware=hw,
                    requires_gpu=bool(cand.get("requires_gpu")), min_vram_bytes=cand.get("min_vram_bytes"))
        rights = bool(cand.get("license_verified", False))
        if "infeasible" in feas["verdict"]:
            recommendation = "do-not-download-here"
        elif not rights:
            recommendation = "research-only: rights, exact artifact, runtime and hardware approval required"
        else:
            recommendation = "preflight-required: estimate is not approval to download"
        evaluated.append({**cand, "feasibility": feas, "license_verified": rights,
                          "download_recommendation": recommendation})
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
