# Soren scaling plan: 125M -> 3B -> 7B/14B -> 30B/70B -> research tier

**Status:** proposed plan, decision-gated. Nothing above 125M is trained.
**Date:** 2026-12-23
**Owner:** Veyra Labs

Related: [ADR-0002](ADR-0002-native-architecture.md),
[SOREN_BUDGET_GUARDRAILS](SOREN_BUDGET_GUARDRAILS.md),
[SOREN_EVALUATION](SOREN_EVALUATION.md), [SOREN_DATA](SOREN_DATA.md),
[SOREN_REMOTE_TRAINING](SOREN_REMOTE_TRAINING.md),
[GENESIS_SCALING_ROADMAP_TIERS](../GENESIS_SCALING_ROADMAP_TIERS.md).

> **Truth statement.** The only Soren size with an exactly verified architecture is
> Soren-125M: `124,278,528` parameters, verified against an instantiated model.
> Every larger entry in this document is an **analytical sizing specification** -
> a pure configuration object. No weights were allocated, no training was run and
> no capability is claimed. GPU-hour and cost figures are **estimates only and
> require owner approval**; the approved GPU budget is currently **0 USD**
> ([SOREN_BUDGET_GUARDRAILS](SOREN_BUDGET_GUARDRAILS.md)).

## 1. Purpose and rules

This plan sequences Soren from 125M to a research tier. It is a decision
document, not a training log and not a capability claim. Five rules apply to
every tier:

1. **Formula, not vibes.** Every count comes from
   `Veyra007Config.param_estimate()` in `ml/models/veyra007_008.py`. A number
   that is not computed there is not quoted here.
2. **No weights for big specs.** 3B and larger specs are never instantiated.
   `tests/unit/test_soren_scaling.py` enforces that the estimator cannot build a
   `Veyra007ForCausalLM` at 3B.
3. **Gate before spend.** A tier starts only when the previous tier's gates are
   green and the owner has approved a budget cap for it.
4. **Architecture is chosen by bake-off, not by label.** Dense, hybrid and MoE
   options are compared on measured eval-per-dollar at small scale before a
   tier is committed.
5. **No borrowed numbers.** A hybrid or MoE spec is always reported with its own
   exact count, never a dense model's count.

## 2. Counting and memory method

### 2.1 Parameter formula

For a `Veyra007Config` with vocabulary `V`, width `D`, `L` layers, `H` query
heads, `K` KV heads, head dimension `d_h = D / H`, FFN width `F`, `E` routed
experts with top-`k` routing and `S` shared experts:

- embeddings: `V * D` (tied with the LM head, counted once);
- full GQA layer: `2 * D^2 + 2 * D * (K * d_h) + 2 * d_h` (q, k, v, o, QK-norm);
- Gated-Delta layer (hybrid): `4 * D^2 + 2 * D * H + D` (q, k, v, o, alpha, beta, out-norm);
- FFN per layer: `3 * D * F` dense, `(S + E) * 3 * D * F + D * E` with MoE;
- two RMSNorms per layer: `2 * D`; final norm: `D`;
- MTP heads: `mtp_num_heads * (D + 2 * D^2)`.

Full-attention layers in a hybrid spec are the last layer plus every
`full_attn_interval`-th layer; all others are Gated-Delta layers.
**Active parameters per token** subtract the MTP heads (bypassed at standard
decode) and unrouted experts.

### 2.2 Memory conventions (BF16 + AdamW)

Inherited from `ml/models/scaling.py`:

| Quantity | Rule |
|---|---|
| BF16 weights | `2 bytes * params` |
| BF16 gradients | `2 bytes * params` |
| AdamW (mixed precision) | `12 bytes * params` (fp32 master + m + v) |
| Activation, per layer | `batch * seq * (10 * D + 4 * F_active) * 2 bytes`, plus fp32 logits `batch * seq * V * 4` |
| Activation with checkpointing | layer boundaries `batch * seq * D * 2 * L` plus one recomputed layer |
| KV cache | `2 * kv_layers * batch * seq * K * d_h * 2 bytes` |
| Hybrid recurrent state | `linear_layers * batch * H * d_h * d_h * 4 bytes` (fp32, constant per sequence) |

`F_active` is `F` for a dense FFN and `(S + k) * F` for MoE.
**GB values in this document are binary gigabytes (GiB, 1024^3 bytes)** to match
the 1024-based MB convention in `scaling.py`. KV cache is quoted per 1,000 tokens
and at the spec's context length.

### 2.3 Compute and cost conventions

- Training FLOPs `~= 6 * N * D_tokens`, with `N` = total parameters for
  dense/hybrid specs and active parameters for MoE (router overhead and the
  attention quadratic term are excluded; both are second-order at 8k context
  and are revisited for long-context stages).
- Reference hardware: one H100 SXM, ~990 TFLOP/s BF16 peak, **MFU 40%** for
  dense/hybrid and **30%** for MoE (assumptions, not measurements).
- Assumed rental price: **3 USD per H100 GPU-hour**. Market prices were not
  fetched for this plan; the owner must approve an actual quote.
- Ranges: hours scale inversely with MFU (roughly x0.8-1.3 dense, x0.8-1.25 MoE)
  and cost scales with price (2-4 USD per GPU-hour), so each cost number is
  good to roughly **x0.5-1.8**. Treat all of them as order-of-magnitude.

### 2.4 Reproduce every number

```bash
python -m ml.models.soren_scale   # prints total/active/weights/AdamW/KV for all specs
python -m pytest tests/unit/test_soren_scaling.py -q
```

## 3. Gate framework (applies to every tier)

Each gate is a **go/no-go**: red means the tier does not start. Thresholds are
proposals and need owner sign-off (they are not measured results).

| Gate | Question | Proposed pass condition |
|---|---|---|
| **G0 Pre-flight** | Is the previous tier actually done? | Previous tier's G1-G4 green; exact-count test exists for the spec; training smoke test passes; data manifest audited (dedup/contamination/PII) |
| **G1 Quality per compute** | Does the extra compute buy quality? | Final validation bits/token within +5% of the fitted scaling projection **and** >= 50% of the projected improvement over the previous tier at matched tokens; tokens-to-target at least 2x better than the previous tier |
| **G2 Eval improvements** | Does it get better at the tasks we keep? | Eval composite ([SOREN_EVALUATION](SOREN_EVALUATION.md)) improves by the tier's predeclared margin; no suite regresses > 2 points; zero tolerance on safety/format/tool-calling regressions |
| **G3 Serving feasibility** | Can we actually serve it? | BF16 inference fits the approved serving target with >= 30% memory headroom at 8k context, and single-stream decode >= 20 tok/s on the reference GPU (>= 15 tok/s allowed for hybrid/MoE only after a fused kernel is measured) |
| **G4 Budget & rights** | May we spend it? | Owner-approved cap >= 1.25x worst-case estimate; data rights cleared for the token budget; checkpoint storage funded; rollback/abort plan signed |

Additional process rules:

- **Architecture bake-off before commitment.** For each tier, run a short
  bake-off (same tokens, same evals) across the dense, hybrid and MoE candidates
  and pick by eval-per-dollar subject to G3. A tie goes to the simpler option.
- **One architecture family per tier.** Do not mix architectures mid-run; the
  comparison happens before the run.
- **A tier may be skipped only by a written owner decision** recorded in
  section 12.

## 4. Tier 0 - 125M (current learning tier)

**Architecture:** Soren-125M, dense Veyra-007-derived (D=768, L=12, H=12,
KV=4, F=2816, V=32768, ctx 2048, MTP=2, tied).

| Quantity | Value |
|---|---|
| Total / active parameters | `124,278,528` / `121,917,696` |
| BF16 weights / gradients | 0.23 GiB / 0.23 GiB |
| AdamW state | 1.39 GiB |
| Training state (weights + grads + AdamW) | 1.85 GiB |
| Activations, 1 x 2048 tokens (checkpointed) | 1.12 GiB (0.36 GiB) |
| KV cache per 1k tokens / at 2048 | 11.7 MiB / 0.02 GiB |
| Inference at 2048 ctx | 0.26 GiB |
| Compute at 2.5B tokens | ~1.3 H100-hours (~4 USD) estimate |

**Why this tier exists:** it is the cheapest complete rehearsal of the whole
pipeline (data, tokenizer, training loop, checkpointing, evaluation, registry,
serving, release gate) and it fits on CPU or one small GPU. The 125M
*pretraining run* is currently blocked (P9) by GPU budget, HF authentication and
dataset rights, not by architecture.

**Gates to leave Tier 0 (all currently open):**

- G1: validation loss curve matches the projected curve; no divergence at the
  planned LR schedule.
- G2: eval suite is green with CIs and an honest limitations section.
- G3: serves at 2048 ctx on the smallest approved target.
- G4: owner cap and data rights for >= 2.5B tokens.

## 5. Tier 1 - 3B

Three sizing specs, all **never trained**:

| Spec | Arch | Total params | Active/token | BF16 weights | AdamW | KV/1k tok | KV @ 8k | Recurrent |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `3b-dense` | Veyra-007 dense | 3,003,336,704 | 2,986,555,392 | 5.59 GiB | 33.56 GiB | 93.8 MiB | 0.75 GiB | - |
| `3b-hybrid` | Veyra-008 hybrid, interval 4 | 3,232,252,928 | 3,215,471,616 | 6.02 GiB | 36.12 GiB | 23.4 MiB | 0.19 GiB | 0.035 GiB |
| `3b-moe-a1b` | Veyra-007 MoE, 1 shared + 8 routed, top-2 | 3,053,957,120 | 1,225,236,480 | 5.69 GiB | 34.13 GiB | 46.9 MiB | 0.38 GiB | - |

Configs: `ml/configs/soren/soren_3b_dense.yaml`,
`ml/configs/soren/soren_3b_hybrid.yaml`; code specs in
`ml/models/soren.py::SOREN_3B_CONFIG` and
`ml/models/soren_scale.py::SOREN_3B_HYBRID_CONFIG`.

**Memory.** Dense training state is 44.75 GiB; with gradient checkpointing and
batch 1, activations add 3.31 GiB, so 3B is the largest tier that fits a single
80 GiB GPU at small micro-batch (48.1 GiB total before workspace). Production
throughput needs 4-8 GPUs. Serving: 6.34 GiB at 8k context -> comfortably one
24 GiB GPU. The hybrid cuts KV cache 4x (12 full layers instead of 48) at the
cost of +228,916,224 parameters and a 0.035 GiB per-sequence recurrent state.

**Compute (estimate only, requires owner approval).**

| Spec | Tokens @ 20x | H100 GPU-h | ~USD @ 3/h | Tokens @ 100x | H100 GPU-h | ~USD @ 3/h |
|---|---:|---:|---:|---:|---:|---:|
| `3b-dense` | 60.1B | 760 | 2.3k | 300.3B | 3,800 | 11.4k |
| `3b-hybrid` | 64.6B | 880* | 2.6k | 323.2B | 4,400* | 13.2k |
| `3b-moe-a1b` | 24.5B | 170 | 0.5k | 122.5B | 840 | 2.5k |

\* Hybrid hours assume the dense MFU. The Gated-Delta recurrence is a Python
loop today; without a fused kernel its real throughput may be far worse. Treat
hybrid GPU-hours as a **lower bound**.

**Data.** 20x is 60.1B tokens; 100x is 300.3B. A practical plan is 60-120B
rights-cleared tokens for the first 3B run. The MoE computes on 1.2B active
parameters but stores 3.05B, so a capacity-based budget (20x total = 61.1B) is
nearly identical to the dense budget - the choice is whether to buy capacity or
just compute.

**Gates to enter Tier 1:**

- G0: Tier 0 gates green (currently red: P9 blocked).
- G1: at 60B tokens, within +5% of the projection and >= 50% of the projected
  gain over 125M.
- G2: composite +5.0 points over 125M; no safety/format regression.
- G3: dense serves on 1 x 24 GiB; hybrid shows >= 2x KV reduction with no eval
  loss in the bake-off; training fits 1 x 80 GiB with checkpointing.
- G4: owner cap >= 5k USD for a 60B-token run (>= 20k USD for 300B) and data
  rights for the chosen budget.

## 6. Tier 2 - 7B / 14B

**Never trained.** Sizing specs:

| Spec | Arch | Total params | Active/token | BF16 weights | AdamW | KV/1k tok | KV @ 8k |
|---|---|---:|---:|---:|---:|---:|---:|
| `7b-dense` | dense | 6,979,604,480 | 6,912,487,424 | 13.00 GiB | 78.00 GiB | 125.0 MiB | 1.00 GiB |
| `7b-hybrid` | hybrid, interval 4 | 7,589,967,872 | 7,522,850,816 | 14.14 GiB | 84.82 GiB | 31.3 MiB | 0.25 GiB |
| `7b-moe-a2b` | MoE, 1 shared + 12 routed, top-2 | 7,670,505,472 | 2,347,927,552 | 14.29 GiB | 85.72 GiB | 82.0 MiB | 0.66 GiB |
| `14b-dense` | dense | 14,035,729,920 | 13,930,862,080 | 26.14 GiB | 156.86 GiB | 195.3 MiB | 1.56 GiB |
| `14b-hybrid` | hybrid, interval 4 | 15,602,957,568 | 15,498,089,728 | 29.06 GiB | 174.38 GiB | 50.8 MiB | 0.41 GiB |

**Memory.** 7B training state is 104 GiB -> 2 x 80 GiB minimum, 8 GPUs realistic
with FSDP and real batch sizes; activations at 1 x 8192 are 48.0 GiB
(4.47 GiB checkpointed). 14B is 209 GiB -> 4 x 80 GiB minimum, 8-32 realistic;
activations are 82.25 GiB (6.53 GiB checkpointed). Serving: 7B is 14.0 GiB at
8k (one 24 GiB GPU, tight with runtime; 40 GiB comfortable); 14B is 27.7 GiB
(one 40 GiB or 80 GiB GPU).

**Compute (estimate only, requires owner approval).**

| Spec | Tokens @ 20x | H100 GPU-h | ~USD @ 3/h | Tokens @ 100x | H100 GPU-h | ~USD @ 3/h |
|---|---:|---:|---:|---:|---:|---:|
| `7b-dense` | 139.6B | 4,100 | 12.3k | 698.0B | 20,500 | 61.5k |
| `7b-moe-a2b` | 47.0B | 620 | 1.9k | 234.8B | 3,100 | 9.3k |
| `14b-dense` | 280.7B | 16,600 | 49.7k | 1,403.6B | 82,900 | 248.7k |
| `14b-hybrid` | 312.1B | 20,500* | 61.5k | 1,560.3B | 102,500* | 307.4k |

\* Hybrid lower bound, same caveat as Tier 1.
Cost range ~x0.5-1.8 of the shown values (section 10).

**Data.** 20x is 139.6B (7B) / 280.7B (14B) tokens; 100x is 698B / 1.4T. The
planning band is 20x-100x, capped by rights-cleared unique tokens (section 9).

100x over-training is often rational for a served model: it multiplies training
cost by 5 but can cut lifetime inference cost by more. Decide with the serving
plan, not by default.

**Gates to enter Tier 2 (7B first, then 14B as a separate decision):**

- G0: Tier 1 gates green.
- G1: 7B must show >= 2x tokens-to-target advantage over 3B; 14B >= 1.5x over 7B.
- G2: +3.0 composite points per step (7B over 3B, 14B over 7B).
- G3: 7B serves on 1 x 24 GiB, 14B on 1 x 40 GiB; multi-GPU training orchestration
  demonstrated at 7B before 14B starts.
- G4: owner cap >= 25k USD (7B, 20x worst case) and >= 90k USD (14B);
  rights-cleared data for 140B / 280B tokens; checkpoint retention funded.

## 7. Tier 3 - 30B / 70B

**Never trained.** Sizing specs:

| Spec | Arch | Total params | Active/token | BF16 weights | AdamW | KV/1k tok | KV @ 8k |
|---|---|---:|---:|---:|---:|---:|---:|
| `30b-dense` | dense | 29,998,633,984 | 29,847,626,752 | 55.88 GiB | 335.26 GiB | 296.9 MiB | 2.38 GiB |
| `30b-hybrid` | hybrid, interval 4 | 33,618,719,488 | 33,467,712,256 | 62.62 GiB | 375.72 GiB | 74.2 MiB | 0.59 GiB |
| `30b-moe-a5b` | MoE, 1 shared + 28 routed, top-2 | 31,076,341,760 | 4,836,767,744 | 57.88 GiB | 347.31 GiB | 156.3 MiB | 1.25 GiB |
| `70b-dense` | dense | 68,989,267,968 | 68,720,816,128 | 128.50 GiB | 771.02 GiB | 312.5 MiB | 2.50 GiB |
| `70b-hybrid` | hybrid, interval 4 | 76,099,089,408 | 75,830,637,568 | 141.75 GiB | 850.47 GiB | 78.1 MiB | 0.62 GiB |
| `70b-moe-a13b` | MoE, 1 shared + 32 routed, top-4 | 64,384,235,520 | 13,498,927,104 | 119.92 GiB | 719.55 GiB | 187.5 MiB | 1.50 GiB |

**Memory.** 30B training state is 447 GiB -> 8 x 80 GiB minimum, 16-32 realistic;
activations at 1 x 8192 are 148.25 GiB (10.06 GiB checkpointed). 70B is
1,028 GiB -> 16 x 80 GiB minimum for states alone, 32-64 realistic with
activations (241.0 GiB, 14.0 GiB checkpointed) and headroom. Serving: 30B is
58.3 GiB (one 80 GiB GPU); 70B is 131.0 GiB (two 80 GiB GPUs minimum, four with
concurrency). The 70B MoE stores as much as a 64B dense model but computes like
13.5B active - its win is compute and serving throughput, not memory.

**Data.** 20x is 600B (30B) / 1.38T (70B) tokens; 100x is 3.0T / 6.9T. At this
scale the rights-cleared corpus, not the compute, decides whether the tier is
possible (section 9).

**Compute (estimate only, requires owner approval).**

| Spec | Tokens @ 20x | H100 GPU-h | ~USD @ 3/h | Tokens @ 100x | H100 GPU-h | ~USD @ 3/h |
|---|---:|---:|---:|---:|---:|---:|
| `30b-dense` | 600.0B | 75,750 | 227k | 3,000B | 378,750 | 1.14M |
| `30b-moe-a5b` | 96.7B | 2,630 | 7.9k | 483.7B | 13,130 | 39.4k |
| `70b-dense` | 1,379.8B | 400,600 | 1.20M | 6,899B | 2,003,200 | 6.01M |
| `70b-moe-a13b` | 270.0B | 20,450 | 61.4k | 1,349.9B | 102,250 | 307k |

At these sizes a 30-day wall clock needs ~106 H100s for 30B dense and ~557 for
70B dense (ignoring scaling efficiency; real clusters are larger). This is
datacenter work, not a desktop job. Cost range ~x0.5-1.8 of the shown values
(section 10).

**Gates to enter Tier 3:**

- G0: Tier 2 gates green, including a multi-node run at 14B scale.
- G1: 30B >= 1.5x tokens-to-target over 14B; 70B >= 1.5x over 30B.
- G2: +2.0 composite points per step.
- G3: 30B serves on 1 x 80 GiB, 70B on 2 x 80 GiB at 8k; concurrency and
  throughput targets measured, not assumed.
- G4: owner cap >= 400k USD (30B) and >= 2.2M USD (70B) at 20x worst case;
  data rights for 600B / 1.4T tokens; a cluster reservation and a written
  abort plan. **No run starts while the cap is 0.**

## 8. Tier 4 - research tier

**Never trained.** One representative sparse spec (`research-moe-a26b`):
D=8192, L=64, H=64, KV=8, F=2048, 1 shared + 96 routed experts, top-4,
V=32768, ctx 8192, MTP=2.

| Quantity | Value |
|---|---|
| Total / active parameters | `322,710,839,296` / `26,089,644,032` |
| BF16 weights / AdamW | 601.10 GiB / 3,606.57 GiB |
| Training state | 4,808.77 GiB (~4.8 TiB) |
| Activations, 1 x 8192 (checkpointed) | 121.0 GiB (10.9 GiB) |
| KV cache per 1k / at 8k | 250 MiB / 2.00 GiB |
| Inference at 8k | 603.1 GiB -> 8 x 80 GiB minimum |
| Compute at 20x active (521.8B tokens) | ~76,400 H100-h, ~229k USD estimate |
| Compute at 20x total (6.45T tokens) | ~944,000 H100-h, ~2.8M USD estimate |

This tier exists to keep the *specification* honest and the architecture
exercisable at small scale, not to promise a run. It requires all lower gates
green, a written research case, a datacenter plan and an owner-approved cap of
at least 0.4M USD (active-based) or 3M USD (capacity-based). Until then it is a
config and a number, nothing more.

## 9. Data token budgets

Chinchilla's ~20 tokens per parameter is the **starting point**, not a slogan.
It answers "cheapest training for a given quality"; it does not answer "what
should we ship".

| Tier | 20x tokens | 100x tokens | Notes |
|---|---:|---:|---|
| 125M | 2.49B | 12.4B | smallest complete pipeline |
| 3B | 60.1B | 300.3B | first serious pretraining target |
| 7B | 139.6B | 698.0B | |
| 14B | 280.7B | 1,403.6B | |
| 30B | 600.0B | 2,999.9B | |
| 70B | 1,379.8B | 6,898.9B | data rights are the binding constraint |
| research MoE | 521.8B (active) | 2,609.0B (active) | capacity-based is 6.45T at 20x total |

Reasoning:

- **Why deviate from 20x.** For a model that will serve many requests,
  training cost is paid once and inference cost is paid forever. Over-training
  to 100x active parameters can be the cheaper lifetime decision. The right
  multiple is an owner/serving decision informed by measured demand, not a
  constant.
- **Diminishing returns.** Beyond roughly 100x tokens per active parameter the
  loss curve flattens; repetition beyond ~4 epochs on a unique corpus is a red
  flag that must be measured, not assumed.
- **MoE.** Budget by active parameters for compute, but remember capacity is
  set by total parameters; a sparse model can absorb more tokens before
  saturating. Decide deliberately whether to buy capacity or compute.
- **Long context.** Token counts here are at the training context (8k for the
  big specs). Any long-context extension stage costs extra tokens and compute
  and gets its own budget line.
- **Hard cap: rights-cleared unique tokens.** The audited corpus size is
  unknown at plan time. Until [SOREN_DATA](SOREN_DATA.md) manifests exist for
  the intended corpus, every token budget above is provisional. A license
  review that caps the corpus below a tier's budget blocks that tier.
- **Post-training** (SFT/alignment) is a small fraction of pretraining tokens
  and gets a separate budget once the base tier exists.

## 10. Compute and cost assumptions (summary)

Every GPU-hour and dollar figure in this document is an **estimate only,
requires owner approval**, computed as:

```
FLOPs   ~= 6 * N * D_tokens            (N = total for dense/hybrid, active for MoE)
hours    = FLOPs / (990e12 * MFU) / 3600
USD      = hours * 3
```

with MFU 40% dense/hybrid, 30% MoE and 3 USD/H100-hour. Not included: storage
and egress, checkpoint retention, failed runs and restarts, data pipeline
compute, evaluation, post-training, and serving. A real budget must add them.
A 10-30% reserve on top of the worst case is prudent; the gate requires 1.25x.

## 11. What would falsify this plan

- 3B fails to beat 125M per unit compute -> stop scaling and revisit data or
  architecture instead of spending more.
- The hybrid kernel never materializes -> hybrid stays a research branch.
- Rights-cleared data caps below 60B tokens -> 3B is delayed, not downgraded.
- Serving demand does not justify a larger model -> over-train a smaller one.
- A cheaper model (distillation, quantization, better data) closes the eval gap
  -> spend there first.

## 12. Decision log

| ID | Decision | Status |
|---|---|---|
| D1 | 125M is the only verified architecture; all larger specs are sizing only | Accepted (ADR-0002) |
| D2 | 3B dense is the first 3B target; hybrid/MoE are bake-off alternatives | Open - owner decision |
| D3 | Hybrid must beat dense on eval-per-dollar after kernel work before adoption | Open |
| D4 | MoE is considered only after a dense 3B run exists | Open |
| D5 | 7B, 14B, 30B, 70B tiers are entered only through the gates in this document | Open |
| D6 | Research tier is specification-only until all lower gates are green | Open |

## Appendix A - exact sizing table

Generated by `python -m ml.models.soren_scale`; memory at batch 1, seq = context
length, BF16, no gradient checkpointing (checkpointed activation in parentheses).

| Spec | Total params | Active/token | Weights GiB | AdamW GiB | Act GiB | KV/1k MiB | KV@ctx GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| `125m-dense` | 124,278,528 | 121,917,696 | 0.23 | 1.39 | 1.12 (0.36) | 11.7 | 0.02 |
| `3b-dense` | 3,003,336,704 | 2,986,555,392 | 5.59 | 33.56 | 40.00 (3.31) | 93.8 | 0.75 |
| `3b-hybrid` | 3,232,252,928 | 3,215,471,616 | 6.02 | 36.12 | 40.00 (3.31) | 23.4 | 0.19 |
| `3b-moe-a1b` | 3,053,957,120 | 1,225,236,480 | 5.69 | 34.13 | 17.50 (2.44) | 46.9 | 0.38 |
| `7b-dense` | 6,979,604,480 | 6,912,487,424 | 13.00 | 78.00 | 48.00 (4.47) | 125.0 | 1.00 |
| `7b-hybrid` | 7,589,967,872 | 7,522,850,816 | 14.14 | 84.82 | 48.00 (4.47) | 31.3 | 0.25 |
| `7b-moe-a2b` | 7,670,505,472 | 2,347,927,552 | 14.29 | 85.72 | 24.62 (3.16) | 82.0 | 0.66 |
| `14b-dense` | 14,035,729,920 | 13,930,862,080 | 26.14 | 156.86 | 82.25 (6.53) | 195.3 | 1.56 |
| `14b-hybrid` | 15,602,957,568 | 15,498,089,728 | 29.06 | 174.38 | 82.25 (6.53) | 50.8 | 0.41 |
| `30b-dense` | 29,998,633,984 | 29,847,626,752 | 55.88 | 335.26 | 148.25 (10.06) | 296.9 | 2.38 |
| `30b-hybrid` | 33,618,719,488 | 33,467,712,256 | 62.62 | 375.72 | 148.25 (10.06) | 74.2 | 0.59 |
| `30b-moe-a5b` | 31,076,341,760 | 4,836,767,744 | 57.88 | 347.31 | 41.00 (4.50) | 156.3 | 1.25 |
| `70b-dense` | 68,989,267,968 | 68,720,816,128 | 128.50 | 771.02 | 241.00 (14.00) | 312.5 | 2.50 |
| `70b-hybrid` | 76,099,089,408 | 75,830,637,568 | 141.75 | 850.47 | 241.00 (14.00) | 78.1 | 0.62 |
| `70b-moe-a13b` | 64,384,235,520 | 13,498,927,104 | 119.92 | 719.55 | 76.00 (7.06) | 187.5 | 1.50 |
| `research-moe-a26b` | 322,710,839,296 | 26,089,644,032 | 601.10 | 3,606.57 | 121.00 (10.88) | 250.0 | 2.00 |

All specs use `vocab_size=32768`, `context_length=8192` (except 125M: 2048),
`qk_norm=true`, `tie_word_embeddings=true`, `mtp_num_heads=2`. None of these
rows is a trained model; none has a checkpoint.

## Appendix B - formula reference

`Veyra007Config.param_estimate()` (`ml/models/veyra007_008.py`):

```
emb       = V * D
head      = 0 if tied else V * D
kv_dim    = K * d_h
per layer = attn + ffn + 2 * D
  full GQA attn   = 2 * D^2 + 2 * D * kv_dim + (2 * d_h if qk_norm else 0)
  gated-delta attn= 4 * D^2 + 2 * D * H + D
  dense ffn       = 3 * D * F
  moe ffn         = (S + E) * 3 * D * F + D * E
mtp       = mtp_heads * (D + 2 * D^2)
total     = emb + sum(layers) + D + head + mtp
active    = total - mtp - L * (E - k) * 3 * D * F   (MoE only)
```

The 125M count is verified against `model.num_parameters()`; the 3B dense and
hybrid counts are verified analytically in `tests/unit/test_soren_scaling.py`.
