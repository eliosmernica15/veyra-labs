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
| Qwen/Qwen4-35B-A3B | ≈57B stored (3B active) | ≈1M | text/image | Apache-2.0 (publisher card; review artifact) | infeasible here; custom tokenizer incompatible with no-remote-code path until proven otherwise |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | 763B displayed | ≈1M | text/image | MIT (publisher card; rights review pending) | separate variant, infeasible here |
| deepseek-ai/DeepSeek-V4.1-Flash | ≈748B from 552B backbone + 196B Engram (other parameters possible; active 8B/16B per card) | ~1M | text/image | MIT (publisher card; rights review pending) | teacher/distributed only |
| google/gemma-4-26B-A4B | 25.2B (3.8B active) | 262k | text/image | Apache-2.0 for Gemma 4 (publisher card; exact artifact rights review pending) | legal review + infeasible here |
| Qwen/Qwen3-4B class | 4B | verify | text | Apache-2.0 (verify) | research candidate; quantized artifact, overhead and user-machine feasibility need review |
| Qwen/Qwen3-1.7B | 1.7B | 32k | text | Apache-2.0 (verify) | smaller CPU research candidate; no download approval |
| microsoft/phi-4-mini class | 3.8B | 128k | text | MIT (verify) | quantized candidate |
| Qwen/Qwen3-Coder-Next | 80B (3B active) | 262k | text | verify | coding teacher; not locally runnable |
| microsoft/TRELLIS.2-4B | 4B | — | image→3D | verify | GPU-required |
| openai/whisper-large-v3 | 1.55B | — | audio→text | MIT (verify) | heavy here; use smaller Whisper locally |
| black-forest-labs/FLUX.1-schnell | 12B | — | text→image | verify variant terms | GPU-required |

## Integration status
`HuggingFaceBackend` (`ml/foundation/hf_loader.py`) is a local-only safetensors integration path
that requires a tokenizer chat template (or explicit raw-prompt opt-in) and disables remote custom
code. It has only been exercised with test doubles, not real third-party weights. In particular,
GPT-OSS Harmony, Qwen4 custom tokenizer and non-causal multimodal model compatibility have not
been validated. The router gates approved candidates and can unload prior backends; it raises
`FoundationUnavailable` when weights/dependencies are absent — in this sandbox: **transformers is not installed and Hugging Face
is unreachable**, so no third-party generation is claimed anywhere in this session's results.
Inherited capability, when a foundation is later loaded, is labelled `third-party foundation (…)`
in every API/Studio response — never as independently learned Veyra knowledge.


### ASCEND-6 source refresh
For Qwen4, the distinct DeepSeek Flash/Flash-1017 cards, Gemma 4, ASR, 3D, image and video
references accessed on 2026-12-09, see `ASCEND6_RESEARCH_MANIFEST.json` and
`ASCEND6_FINAL_REPORT.md`. Publisher claims are not Veyra benchmark results. Model revisions
remain unpinned; no candidate is approved for download or deployment by these notes.
