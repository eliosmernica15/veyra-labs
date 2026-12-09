# Hardware Compatibility (measured this session)

Detected by `ml/hardware/inspector.py` (`GET /api/hardware`) in the ASCEND-5 sandbox:

| Resource | Value |
|---|---|
| Platform | Linux 6.1 x86_64 (glibc 2.36) |
| CPU | 2 logical threads |
| RAM | 4,131,278,848 bytes (~4.1 GB) |
| GPU | none detected (CPU-only) |
| Python | 3.11.2 |
| PyTorch | 2.6.0+cu124 (CPU-functional; CUDA unavailable) |
| Disk free | ~8.3 GB after local dependency installs (20 GB volume) |

## What this machine can / cannot do
- **Can**: native small-model training/inference (≤~1B fp16 with tight headroom; smoke runs far below),
  all deterministic tools, retrieval/memory, benchmarks above.
- **Cannot**: 7B+ fp16 foundations (weights alone ≈14 GB), any GPU specialist
  (TRELLIS.2, FLUX), Whisper-large comfortably. Feasibility is computed per-model before any
  download (`feasibility_for_model`): INT4 quantization (~0.5 B/param) makes 1.7B–4B-class
  foundations the realistic download targets **on a user machine with ≥8 GB RAM** — and even
  those could not be fetched here because Hugging Face is outside this sandbox's network allowlist.
- Tiers B/C (16–32 GB laptop; 24–80 GB GPU) are documented projections in `ml/scaling/feasibility.py`,
  explicitly **not executed** here. Nothing was downloaded from paid or gated sources; $0 preserved.
