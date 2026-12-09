# Foundation Model Comparison & Strategy Decision (ASCEND-5 §4)

Machine-readable catalog: `ml/foundation/candidates.py` · Registry: `ml/registry/data/models.json` ·
Feasibility: computed live by `ml/hardware/inspector.feasibility_for_model` (`GET /api/foundations`).

## Strategy options evaluated
- **A. Train from scratch only** — rejected as the *sole* path: a 60M-class model trained for
  thousands of CPU steps demonstrably emits token soup (measured: 0% exact correctness on
  arithmetic probes, §7 report). Scratch training remains valuable as research (VeyraPrimeV2),
  not as the capability engine.
- **B. Single pretrained foundation** — viable only for CPU-feasible sizes (1.7B–4B quantized).
  On this 4.1 GB sandbox even those cannot be downloaded (no HF network route here).
- **C. Hybrid (chosen)**: native Veyra models + deterministic tools + retrieval/memory now;
  specialist foundations (coding/ASR/VLM/3D) slot in when local weights exist.
- **D. Modular routing (chosen, with C)**: `ml/model_router` selects per task with transparent
  provenance; large models (GPT-OSS-20B/120B, DeepSeek-Flash-class, Gemma-26B-A4B, Qwen3-Coder-Next)
  are registered as **teacher/distributed candidates**, never downloaded blindly.

## Candidate summary (verify licenses on the live cards — catalog marks all `license_verified: false`)
| Candidate | Params | Context | Modalities | License (as published) | Local verdict |
|---|---|---|---|---|---|
| openai/gpt-oss-20b | 21B (3.6B active) | 131k | text | Apache-2.0 (verify) | do-not-download-here (needs ≥10–16 GB) |
| openai/gpt-oss-120b | 120B | 131k | text | Apache-2.0 (verify) | infeasible here |
| deepseek-ai/DeepSeek-V4.1-Flash | ~284B (verify) | ~1M | text | verify on card | teacher/distributed only |
| google/gemma-4-26B-A4B | 26B (4B active) | 262k | text/image | Gemma Terms (restrictive) | legal review + infeasible here |
| Qwen/Qwen3-4B class | 4B | 262k | text | Apache-2.0 (verify) | **recommended user-machine target** (INT4 ≈2.5 GB) |
| Qwen/Qwen3-1.7B | 1.7B | 32k | text | Apache-2.0 (verify) | smallest realistic $0-CPU download |
| microsoft/phi-4-mini class | 3.8B | 128k | text | MIT (verify) | quantized candidate |
| Qwen/Qwen3-Coder-Next | 80B (3B active) | 262k | text | verify | coding teacher; not locally runnable |
| microsoft/TRELLIS.2-4B | 4B | — | image→3D | verify | GPU-required |
| openai/whisper-large-v3 | 1.55B | — | audio→text | MIT (verify) | heavy here; use smaller Whisper locally |
| black-forest-labs/FLUX.1-schnell | 12B | — | text→image | verify variant terms | GPU-required |

## Integration status
`HuggingFaceBackend` (`ml/foundation/hf_loader.py`) loads local safetensors checkpoints with their
own tokenizer/chat template (incl. GPT-OSS Harmony when that backend is used), lazy-loads one
foundation at a time through the router, and raises `FoundationUnavailable` with the exact reason
when weights/deps are absent — in this sandbox: **transformers is not installed and Hugging Face
is unreachable**, so no third-party generation is claimed anywhere in this session's results.
Inherited capability, when a foundation is later loaded, is labelled `third-party foundation (…)`
in every API/Studio response — never as independently learned Veyra knowledge.
