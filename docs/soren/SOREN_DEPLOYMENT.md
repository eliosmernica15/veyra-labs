# Soren deployment tiers

**Status: specification only.** WP48 produced the estimator
(`ml/serving/capacity.py`), the untested large-model image template
(`Dockerfile.serve-large`), and an example config
(`configs/serve/soren_large.yaml`). **Nothing was deployed, no jobs were
submitted, no weights were downloaded, and no money was spent.** The
approved budget in `configs/remote/soren_budget.yaml` is still 0 USD.
Every command below is a *command to run later*, after the gates in
[Before any paid tier](#before-any-paid-tier) are met.

## Estimator headline numbers

`ml/serving/capacity.py` is pure arithmetic (decimal GB, 1 GB = 10^9
bytes; GiB also reported):

```
total = (weights + kv_cache_at_full_context * concurrent_sequences) * overhead_factor   # default 1.20
gpu_count(tier) = ceil(total / (tier_memory_gb * usable_fraction))                      # default 0.90
```

| Model spec | Weights | Total (default overhead) | Recommendation |
|---|---:|---:|---|
| Soren-125M, fp32 (124,278,528 params, 2048 ctx, KV 24,576 B/tok) | 0.497 GB | 0.657 GB | CPU (fits a 16 GB RAM assumption), $0/hr |
| DeepSeek-V4.1-Flash class, FP8 (763B params, ~1M ctx, KV unknown = 0) | 763.0 GB | 915.6 GB (**lower bound**, KV not counted) | 13 × 80 GB GPUs, ≥ 2 nodes, ~$32.50/hr estimate |

Run it yourself:

```bash
python3 -c "from ml.serving.capacity import DEEPSEEK_V41_FLASH_FP8_SPEC, estimate_footprint; import json; print(json.dumps(estimate_footprint(DEEPSEEK_V41_FLASH_FP8_SPEC), indent=2))"
```

The DeepSeek figure is a lower bound: `kv_bytes_per_token` for that
architecture is not asserted anywhere in WP48 (see the blocker list).
Weights alone (763 GB) already exceed eight 80 GB cards (640 GB), so
the conclusion "multi-node required" does not depend on KV.

## Tier table

Prices are **planning estimates as of 2026-12; re-verify before any
budget request.** Anchors fetched from HF pricing for WP48: `a100-large`
$2.50/hr, `t4-small` $0.40/hr, CPU Basic free, storage ~$8–12/TB/month.
The 24/48/96 GB per-GPU prices in `ml/serving/capacity.py` are round
planning estimates, not vendor quotes.

| Tier | What runs | Hardware | Cost estimate | Status |
|---|---|---|---|---|
| 0 — Local CPU demo | Existing FastAPI service (`services/api/main.py`, `/v1` + `/health/live`, `/health/ready`) via `Dockerfile.serve`; Soren-125M on CPU | Local CPU, 16 GB RAM assumption | $0/hr | **Current.** The only tier that exists today |
| 1 — HF Space (CPU Basic) | Studio/UI only, calling a tier-0/2 endpoint; no model weights served from the Space | HF Space CPU Basic | $0/hr (CPU Basic anchor); storage if a private Space/repo is used | Not created |
| 2 — Single-GPU inference endpoint | One model that fits on one GPU, served by a managed inference endpoint (vLLM-class) | 1 × 24–96 GB GPU | e.g. 1 × 48 GB ≈ $1.25/hr, 1 × 80 GB (`a100-large`) $2.50/hr, `t4-small` $0.40/hr (small models only) | Not created; needs a model that actually fits one card |
| 3 — Multi-GPU large model | `deepseek_v41`-class model (763B FP8) via `Dockerfile.serve-large` on multi-GPU node(s) | Estimator: 13 × 80 GB, ≥ 2 nodes (8 GPUs/node) | ~$32.50/hr compute (13 × $2.50) ≈ $23,725 per 730 h, plus ~$6–9/month weight storage; egress/support extra and unestimated | Not deployed; image untested, topology TBD, budget unapproved |

Tier 2 is **not** a step down in quality gates: per ADR-0005 a model is
only served when it is selectable in the registry (`validated` /
`deployed`, licensed, pinned hashes); an unloaded model returns 503
rather than falling back to arbitrary weights. Tier 3's vLLM endpoint
is OpenAI-compatible, so the long-term integration point is a remote
backend behind `/v1` — that wiring does not exist yet and is out of
scope for WP48.

## Tier 0 — Local CPU demo (current, $0)

Already the day-to-day setup; no commands needed beyond the existing
ones:

```bash
# Later / as needed (existing service, unchanged by WP48):
docker build -f Dockerfile.serve -t veyra-serve .
uvicorn services.api.main:app --host 127.0.0.1 --port 8000
curl http://127.0.0.1:8000/health/live
```

Soren-125M fp32 needs ~0.5 GB of weights and ~0.66 GB total by the
estimator, so it fits comfortably on CPU. This tier is also the
rollback target for every higher tier.

## Tier 1 — HF Space, CPU Basic, UI only (free)

Purpose: a shareable Studio/UI front end. The Space does **not** serve
model weights (CPU Basic cannot, and 763B-class weights would be absurd
there); it talks to a tier-0 or tier-2 endpoint configured by env var.

```bash
# RUN LATER - verify flags against the installed CLI first
# (hf CLI syntax varies by huggingface_hub version; see
# docs/soren/SOREN_REMOTE_TRAINING.md for the 0.36.2 notes):
hf spaces --help
hf spaces create <NAMESPACE>/soren-studio --template docker
# then push the Studio app + a Dockerfile to the Space repo, and set
# runtime env/secrets (API base URL, API key) as Space secrets - never
# commit them. Confirm with:
hf spaces info <NAMESPACE>/soren-studio   # verify exact subcommand first
curl https://<NAMESPACE>-soren-studio.hf.space/health/live
```

Rollback: pause/delete the Space and remove its secrets; tier 0 keeps
working locally. No paid resources are created, so rollback is free.
Keep the Space pointing at a placeholder/loopback URL until a real
backend tier exists — a Space with a dead backend URL is a broken demo,
not a deployment.

## Tier 2 — Single-GPU inference endpoint (paid, per-hour)

For a model whose estimator footprint fits one GPU (e.g. the test
spec in `tests/unit/test_soren_capacity.py`: 25.2 GB total → 1 × 48 GB).
Soren-125M does not need this tier; it is for future mid-size releases.

```bash
# RUN LATER - after owner budget approval; verify flags first:
hf endpoints --help
hf endpoints create soren-endpoint \
    --repository <MODEL_REPO> \
    --framework vllm \
    --instance-type a100-large        # $2.50/hr anchor; pick flavor from estimator tier
# smoke (later, with the endpoint's URL/key from the provider output):
curl https://<ENDPOINT_URL>/health
curl https://<ENDPOINT_URL>/v1/models -H "Authorization: Bearer <API_KEY>"
```

Cost control: an always-on endpoint bills continuously (~$18,250/yr at
the $2.50/hr anchor if never paused). Pause it when idle; the monthly
figure must be in the budget approval, not just the hourly rate.

Rollback: pause (stops compute billing) while debugging, delete when
abandoning; revert clients to the tier-0 URL. Keep the previous
endpoint/URL alive until the new one passes smoke — do not delete the
old endpoint first.

## Tier 3 — Multi-GPU large model (paid, expensive, not ready)

Target: DeepSeek-V4.1-Flash-class (763B total params, FP8 E4M3/I8,
~510 GB safetensors on disk, MIT, 1M-class context, custom
`deepseek_v41` architecture). By the estimator the weights alone are
763 GB; with default overhead and zero-counted KV the footprint is
915.6 GB → **13 × 80 GB GPUs ≈ $32.50/hr ≈ $23,725/730 h**, plus
~$6–9/month to store the weights at $8–12/TB/month. Real KV cache at
1M context will push this higher.

```bash
# RUN LATER - after ALL gates below pass. None of this ran for WP48.
# 1. Build only on a machine with matching GPU drivers:
docker build -f Dockerfile.serve-large -t veyra-serve-large:<pinned-tag> .
# 2. Single-node smoke first (one node, tensor-parallel within the node),
#    weights mounted or fetched at runtime - never baked in:
docker run --gpus all --rm \
    -e SERVE_MODEL=<HF_REPO_OR_/models/PATH> -e HF_TOKEN \
    -e SERVE_TENSOR_PARALLEL_SIZE=<GPUS_ON_NODE> \
    -p 8000:8000 veyra-serve-large:<pinned-tag>
curl http://127.0.0.1:8000/health
# 3. Multi-node: NOT covered by the template CMD. vLLM multi-node
#    (pipeline/data parallel across nodes) needs a head/worker setup
#    designed and tested separately; 13 GPUs span >= 2 nodes.
```

Managed HF endpoints may not offer a 13-GPU multi-node topology at
all; tier 3 likely means owner-approved GPU nodes/cluster capacity
from some provider, which is a procurement decision, not a CLI flag.
HF Jobs are batch compute, not persistent serving, so they are not a
tier-3 serving path.

Rollback: drain traffic back to tier 0/2 (env URL change), scale the
deployment to zero / delete it (this is what stops the ~$32.50/hr),
revoke `SERVE_API_KEY` and the `HF_TOKEN` granted to the deployment,
then verify with the provider's billing/console that no GPU hours
accrue. Keep the pinned image digest and model revision recorded so a
re-deploy reproduces either the rolled-back or the previous version
deliberately — never "latest".

## Before any paid tier

All of these are currently open; tier 1 (free) needs only 1–2.

1. **Budget approval in writing:** set `approved_cap_usd` /
   `per_job_cap_usd` in `configs/remote/soren_budget.yaml` with an
   `approval_ref` (see `docs/soren/SOREN_BUDGET_GUARDRAILS.md`).
   Re-verify every price; the WP48 table is dated 2026-12.
2. **Pinned artifacts:** exact model repo + revision, image digest
   (the `Dockerfile.serve-large` base tag/digest are placeholders).
3. **Architecture support:** proof the chosen vLLM build loads
   `deepseek_v41` (and its FP8 quantization) — today there is none.
4. **Measured KV:** derive `kv_bytes_per_token` from the real config
   and re-run the estimator; the tier-3 numbers above are lower bounds
   until then.
5. **Multi-node topology design (tier 3):** how 13 × 80 GB is split
   across ≥ 2 nodes, and what happens when a node dies.
6. **Registry/selection gates (ADR-0005):** license, hashes, and
   `validated`/`deployed` status before any `/v1` exposure; secrets
   only via runtime env/orchestrator secrets.

## Rollback summary

| Tier | Rollback action | What stops costing money |
|---|---|---|
| 0 | N/A (local) | — |
| 1 | Pause/delete the Space; remove its secrets | Nothing (free tier); storage only if private repos grow |
| 2 | Pause, then delete the endpoint; point clients back to tier 0 | Compute billing stops on pause; verify no auto-resume |
| 3 | Drain to tier 0/2, scale to zero/delete, revoke API key + HF token | GPU hours stop only when the deployment is actually scaled to zero — confirm in provider billing |

In all tiers: the previous known-good configuration (tier 0 locally)
remains available throughout, and no rollback step deletes model
artifacts, buckets, or registry records.
