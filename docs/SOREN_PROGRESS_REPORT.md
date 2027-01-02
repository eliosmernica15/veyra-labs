# Soren progress report

**Last updated:** 2026-12-23
**Branch:** `feature/soren-model-platform` (from `master` @ `38936f4`)
**Owner decisions (2026-12-24):** no paid compute (CPU-only); leave stale/design-conflict tests documented; no Codespace. HF auth + private repos/buckets active.

## Status board

| Phase | Status | Evidence |
|---|---|---|
| P0 Baseline audit | done | `docs/SOREN_BASELINE_AUDIT.md` (commit `f6181b6`) |
| P1 Design/ADRs/schemas | done | `docs/soren/ADR-0001..0005`, `SOREN_SCHEMAS.md`, `SOREN_RELEASE_LIFECYCLE.md`, `SOREN_BUDGET_GUARDRAILS.md` |
| P2 GitHub/remote workspace | active | devcontainer + CI workflows merged; `codespace` scope granted; Actions billing unblocked (runs execute) |
| P3 HF artifact layout | active | private repos + buckets created; upload/read-back checksum verified |
| P4 Soren-125M config | done | `ml/models/soren.py`; exact 124,278,528 verified |
| P5 Registry hardening | done | WP02 merged; provenance fields, deploy guard, alias store |
| P6 Dataset/tokenizer reproducibility | scaffolded | WP09 merged; manifests/isolation/contamination tooling |
| P7 Training-loop correctness | done (CPU) | WP06 merged; deterministic resume test |
| P8 Remote orchestrator | scaffolded | WP07/WP38 merged; launcher matches hf 0.36.2 syntax; budget guard refuses with cap 0 |
| P10 Teacher integration | partial | teacher catalog + rights gates merged; license review pending |
| P11 Post-training | done (scaffold) | WP12 merged; SFT masking + verifiable-RL hardening |
| P12 Routing | done (scaffold) | WP11 merged; intent policies, identity gates, consent |
| P13 Unified `/v1` API | done (scaffold) | WP03 merged; 23 contract tests |
| P14 Playground integration | done (scaffold) | WP04 merged; 29 tests; Soren entry appears only from the live catalog |
| P15 Evaluation/release gate | scaffolded | WP08/WP15 merged; WP40 observability merged; policy thresholds need owner sign-off |
| P9 Real training | not approved | owner chose no paid compute; CPU-only smoke completed |
| P16 Scale beyond 3B | design done | WP17/WP37 merged (MoE-350M config exact); WP25 distributed scaffold; no training |

## Verified numbers

- Soren-125M: `param_estimate == num_parameters == 124,278,528`; active/token `121,917,696`.
- Soren-3B sizing spec: `3,003,336,704` (estimate only, not instantiated).

## Baseline (master, this environment)

- Full suite: 87 failed, 337 passed, 15 skipped, 7 collection errors (138 s).
- CI (`Hosted CPU verification`) on the latest open PR: red with the same 7 collection errors; security regression workflow green.

## Sub-agent work packages

| WP | Scope | Branch | State |
|---|---|---|---|
| WP01 | Soren model family + 125M config + tests | `feature/soren-wp01-model` | merged, 5 tests |
| WP02 | Registry schema/alias hardening | `feature/soren-wp02-registry` | merged, 19 tests |
| WP03 | Unified `/v1` API + model service | `feature/soren-wp03-api` | merged, 23 tests |
| WP04 | Studio Playground Soren UI | `feature/soren-wp04-studio` | merged, 29 tests |
| WP05 | HF artifact/checkpoint lifecycle | `feature/soren-wp05-hf-lifecycle` | merged, 12 tests |
| WP06 | Training loop Veyra-007 + resume | `feature/soren-wp06-trainloop` | merged, 4 tests |
| WP07 | Remote orchestrator scaffold | `feature/soren-wp07-remote-orchestrator` | merged, 26 tests |
| WP08 | Evaluation release gate | `feature/soren-wp08-eval-gate` | merged, 36 tests |
| WP09 | Dataset/tokenizer manifests | `feature/soren-wp09-data-manifests` | merged, 37 tests |
| WP10 | Baseline repair (collection) | `feature/soren-wp10-baseline-repair` | merged, 0 collection errors |
| WP11 | Routing + native adapter | `feature/soren-wp11-router` | merged, 16 tests |
| WP12 | SFT masking + verifiable RL | `feature/soren-wp12-post-training` | merged, 22 tests |
| WP13 | Serving backends + Dockerfile.serve | `feature/soren-wp13-serving` | merged, 17 tests |
| WP14 | Teacher distillation pipeline | `feature/soren-wp14-distillation` | merged, 32 tests |
| WP15 | Release packaging + verification | `feature/soren-wp15-release-packaging` | merged, 16 tests |
| WP16 | Remote workspace + CI automation | `feature/soren-wp16-remote-workspace` | merged, 29 config tests |
| WP17 | Scaling plan + tier estimator | `feature/soren-wp17-scaling-plan` | merged, 7 tests |
| WP18 | Legacy API repair + security invariants | `feature/soren-wp18-legacy-api` | merged, 13 stale `/v1` tests triaged |
| WP19 | Config compatibility + V2 detection | `feature/soren-wp19-config-compat` | merged (`08733ce`), 86 passed / 2 skipped on six target files |
| WP20 | Tokenizer repair | `feature/soren-wp20-tokenizer-repair` | merged, 14/14 tokenizer tests |
| WP21 | Protected admin/deploy API | `feature/soren-wp21-admin-api` | merged, 13 tests |
| WP22 | Playground end-to-end test | `feature/soren-wp22-playground-e2e` | merged, 6 e2e tests |
| WP23 | Evaluation runner | `feature/soren-wp23-eval-runner` | merged, 62 tests with gate |
| WP24 | Docs consolidation + model card | `feature/soren-wp24-docs` | merged (`db785ea`), 4 tests |
| WP25 | Distributed scaffold + CPU equivalence | `feature/soren-wp25-distributed` | merged (`d769aff`), 25 tests incl. real 2-proc gloo |
| WP26 | Full-size 125M CPU smoke | `feature/soren-wp26-125m-cpu-smoke` | merged (`0bdac1e`), 124,278,528 trained 2 steps, 13-15 tok/s CPU |
## Full-suite integration checkpoints (feature branch, this environment)

| Checkpoint | Failed | Passed | Skipped | Errors |
|---|---:|---:|---:|---:|
| master baseline | 87 | 337 | 15 | 7 collection |
| before WP10/WP08 merge | 86 | 479 | 15 | 7 collection |
| after WP10/WP08 merge | 93 | 575 | 17 | 0 collection, 37 runtime (claude gateway) |
| checkpoint 2 (WP11-WP15 merged) | 93 | 678 | 17 | 0 collection, 37 runtime (claude gateway) |
| WP16/WP17 merged | 93 | 714 | 17 | 0 collection, 37 runtime (claude gateway) |
| checkpoint 3 (WP18-WP23 merged) | 68 | 784 | 17 | 0 collection, 37 runtime (claude gateway) |
| checkpoint 4 (WP19/WP24/WP25/WP26 merged) | 39 | 885 | 17 | 0 collection, 0 errors |
| checkpoint 5 (WP27-WP29 merged) | 34 | 890 | 17 | 0 collection, 0 errors |
| final (WP30/WP31 merged, local Windows) | 20 | 904 | 17 | 0 collection, 0 errors |
| final (GitHub Actions Ubuntu) | 18 | 919 | 4 | 0 collection, 0 errors |
| checkpoint 6 (WP41-WP44 merged, local Windows) | 20 | 1036 | 17 | 0 collection, 0 errors |
| Soren tests on master (WP41-WP44) | 0 | 566 | 0 | test_soren_*.py all passing |

The failure increase is the 7 previously uncollectable modules now executing; no previously passing test regressed and the collection errors that made CI red are gone. The suite is not yet green (API/model-config drift and two documented security design conflicts remain, see the repair report).

## Pull request

- PR #11 `Soren model platform (P0-P16 engineering, CPU-only)`: **merged** into `master` (merge commit `733f12f`, 2026-12-24).
- GitHub Actions billing is fixed: Soren CI and Security regression are green; Hosted CPU verification remains red only on the ~18 documented stale/design-conflict tests (owner decision, see gate 5).

## Commits

- `f6181b6` docs: Soren Phase 0 baseline audit.
- `772c2f1` docs(soren): Phase 1 ADRs, schemas, release lifecycle, budget guardrails, progress report.
- `7eac7d1` Merge `feature/soren-wp01-model` (Soren-125M builder + tests).
- `c24eb2a` Merge `feature/soren-wp05-hf-lifecycle` (checkpoint manifest/sync tooling).
- `d9058e1` Merge `feature/soren-wp02-registry` (Soren provenance fields + alias store).
- `1d43c27` docs: progress report update.
- `8d3e174` Merge `feature/soren-wp03-api` (unified `/v1` catalog + chat completions). Follow-up `527e76e` fixes API test fixtures for the registry deploy guard.
- `f741078` Merge `feature/soren-wp04-studio` (Playground Soren dropdown, streaming chat, consent).
- `5eed46f` Merge `feature/soren-wp06-trainloop` (Veyra-007 training support + deterministic resume).
- `3afda0c` docs: WP03/WP04/WP06 merges and CI billing blocker.
- `6350e53` Merge `feature/soren-wp07-remote-orchestrator` (job launcher, budget guard, Dockerfile.train); train_loop conflict resolved in favor of WP06.
- `4bc9ee4` Merge `feature/soren-wp08-eval-gate` (release gate + packaging policy).
- `851804b` Merge `feature/soren-wp10-baseline-repair` (0 collection errors; report).
- `36a5c00` docs: progress report.
- `58462cc` Merge `feature/soren-wp11-router` (intent routing, identity gates, consent).
- `cb39a34` Merge `feature/soren-wp12-post-training` (SFT masking, verifiable RL).
- `5e31b58` Merge `feature/soren-wp13-serving` (serving backends, Dockerfile.serve).
- `30ae97c` Merge `feature/soren-wp14-distillation` (teacher distillation pipeline).
- `243cfaf` Merge `feature/soren-wp15-release-packaging` (release packaging + verification).

## Verified Soren test counts on the feature branch

After all merges: `test_soren_model` 5, `test_soren_hf_lifecycle` 10, `test_soren_registry` 14, `test_soren_api` 23, `test_soren_studio` 15, `test_soren_train_smoke` 4, `test_soren_remote_orchestrator` 26, `test_soren_release_gate` 36, `test_soren_dataset_manifests` 37, `test_soren_teacher_catalog` 7, `test_soren_router` 16, `test_soren_post_training` 22, `test_soren_serving` 17, `test_soren_distillation` 32, `test_soren_release_packaging` 16 - all passing, each re-run by the integration agent before merge.

## Job IDs

None. No compute jobs have been launched.

## Artifact hashes

Tracked baseline artifacts are listed in `docs/SOREN_BASELINE_AUDIT.md` Section 3. Soren artifacts: none yet.

## Budget

- GPU spend to date: 0 USD.
- Approved cap: 0 USD. Nothing paid may run until the owner approves (see `docs/soren/SOREN_BUDGET_GUARDRAILS.md`).

## Hugging Face resources (created 2026-12-23)

| Resource | Type | Visibility | State |
|---|---|---|---|
| `eliosmernica15/soren-models` | model repo | private | created; round-trip probe uploaded and read back with matching SHA-256 (`ce49a310...ab3fbb`) |
| `eliosmernica15/soren-datasets` | dataset repo | private | created; WP44 uploaded 9 manifest/provenance files under `manifests/` (30,710 B), read-back SHA-256 verified |
| `hf://buckets/eliosmernica15/soren-training` | bucket | private | created, 0 bytes |
| `hf://buckets/eliosmernica15/soren-backups` | bucket | private | created, 0 bytes |

## Owner decisions and remaining gates

1. **GPU budget**: owner declined paid compute; approved cap remains 0 USD. No remote GPU job will be launched; real pretraining, distillation, post-training at scale and deployment remain unexecuted.
2. **Dataset rights/license review**: still required before any corpus ingestion or teacher use; every teacher in the catalog remains unverified.
3. **Evaluation thresholds**: release-gate policy thresholds still need owner sign-off.
4. **Codespaces**: owner declined creating one for now; devcontainer is statically validated.



| WP27 | Dataset loader pickle compatibility | `feature/soren-wp27-dataset-loader` | merged (`858fb2d`), safe weights-only dataset loading |
| WP28 | Agent approval/terminal compat | `feature/soren-wp28-agent-auth` | merged (`cefcca2`), POSIX terminal security + strict approval denials |
| WP29 | DPO/post-training API compat | `feature/soren-wp29-dpo-compat` | merged (`e10f4a7`), DPO adapter + architecture-aware checkpoints |



| WP30 | Legacy ascend6 API drift | `feature/soren-wp30-ascend-api` | merged, all 8 ascend6 API tests pass |
| WP31 | Training-validation compatibility | `feature/soren-wp31-validation-compat` | merged, 4/5 fixed; 1 scheduler-format conflict documented |



5. **Stale tests**: owner chose to leave the ~18 old-contract/design-conflict failures documented; Hosted CPU verification therefore stays red while Soren CI and Security regression are green.




| WP37 | Soren-MoE-350M config (exact 349,075,200 total / 144,994,560 active) | `feature/soren-wp37-moe350` | merged |
| WP38 | HF Jobs launcher matches installed hf 0.36.2 syntax (dry-run only) | `feature/soren-wp38-hf-jobs-syntax` | merged |
| WP39 | CI hardening: scoped mypy/ruff, SBOM, license scan | `feature/soren-wp39-ci-hardening` | merged |
| WP40 | Observability metrics endpoints | `feature/soren-wp40-observability` | merged |


| WP41 | 32k tokenizer training pipeline (proof run: vocab 4096/4096 on repo corpus, round-trip lossless) | `feature/soren-wp41-tokenizer32k` | merged |
| WP42 | MoE-350M CPU smoke (honestly refused: 5,732.8 MB needed vs 2,090.9 MB free; no fake run) | `feature/soren-wp42-moe-smoke` | merged |
| WP43 | Live HTTP server smoke over real TCP (uvicorn subprocess, Studio client) | `feature/soren-wp43-live-server` | merged |
| WP44 | HF manifest/provenance upload to `soren-datasets` (9 files, read-back SHA-256 verified) | `feature/soren-wp44-hf-manifests` | merged |
| WP45 | Free remote training on GitHub-hosted runners (repo corpus, 60→10,000 steps chained) | `feature/soren-wp45*` (direct to master) | runs `52026190386`, `52030037723`, `52031277232`, `52035427286` completed |
| WP46 | Resumable free training loop + periodic full-checkpoint uploads | `feature/soren-wp46-free-remote-loop` | merged; periodic uploads verified live at step 4,250 |
| WP47 | Large-teacher catalog + remote-specialist backend (no weights downloaded) | `feature/soren-wp47-teacher-candidates` | merged |
| WP48 | Large-model capacity estimator + deployment tiers | `feature/soren-wp48-large-serve` | merged |
| WP49 | Licensed-corpus catalog + guarded ingestion pipeline | `feature/soren-wp49-licensed-corpora` | merged |
| WP50 | Streamed production pretraining (cursor-resumable, pinned tokenizer, attribution) | `feature/soren-wp50-production-corpus-train` | merged; FineMath runs to 5,000 steps |
| WP51 | Production 32k tokenizer from streamed FineMath slice (actual 32,768; sha `741b7eab…`) | `feature/soren-wp51-production-tokenizer` | merged; remote run `52047053400` |
| WP52 | Teacher SFT generation (Qwen3-0.6B/1.7B, CPU-feasible pins only) | `feature/soren-wp52-teacher-sft-data` | merged; runs `52059729826`, `52068543900` |
| WP53 | Held-out eval suites + honest GGUF-export stub | `feature/soren-wp53-eval-independent-serve` | merged |
| WP54 | Remote SFT from complete teacher answers only (57 usable; 179 truncated discarded) | direct to master (`120e210`) | run `52083291633`; held-out score still 0.000 |
| WP56 | Periodic full-checkpoint uploads + final-save overwrite + manifest self-hash fix | direct to master | TRAIN5K saved at 4,750 despite runner loss; short run `52106900736` reached verified 5,000 steps |
| WP57 | SFT efficiency: causal-padding trim, per-epoch checkpoint uploads, GSM8K annotation strip + direct-answer format, held-out prompt decontamination | direct to master | SFT2 run `52084851605` cancelled before its 330-min timeout (old script: 512-token padding × ~16k steps, final-only save, would have produced nothing). First WP57 dispatch `52122859302` uploaded an epoch-1 checkpoint (`soren-125m-sft2-v0.1`, 1,608 usable rows) then was cancelled when live stats showed the <5-char filter had wrongly dropped ~1,449 bare-number direct-answer rows; filter fixed and corrected run dispatched as `soren-125m-sft3-v0.1` |

## Measured production checkpoints (held-out suite, 21 tasks, temp 0, max 48 tokens)

| Checkpoint | Training data | Steps / tokens seen | Loss (first10 ΓåÆ last10) | Held-out score |
|---|---|---|---|---|
| `soren-125m-v0.1` (repo-text) | 2.99 MB repo text, 4,096 vocab, ctx 128 | 10,000 steps / 909,928 tok | 7.869 ΓåÆ 5.293 (run at 3,000) | not run on this suite |
| Production base (FineMath) | FineMath-4plus streamed slices, 32,768 vocab, ctx 512 | 2,000 steps / 35.6M tok, cursor 24,633 | 12.013 ΓåÆ 7.335 | **0.000** on every suite |
| Production base (continued) | FineMath cursor 24,633→49,209 | 4,000 steps | 7.606 ΓåÆ 6.807 (second run) | **0.000** on every suite |
| Production base (periodic-resumed) | FineMath cursor 49,209→67,898 | 5,000 steps / 8.83M tok this segment | 6.322 ΓåÆ 6.533 (last segment; noisy) | **0.000** on every suite |
| `soren-125m-sft-v0.1` | 57 complete teacher answers, 3 epochs, lr 1e-5 | SFT loss 7.12 ΓåÆ 6.36 | ΓÇö | **0.000** on every suite |
| `soren-smollm-v0.1` (isolated lineage) | SmolLM-Cosmopedia-v2 streamed slice, 32,768 vocab, ctx 512, fresh run `52112892328` | 1,000 steps / 13.56M tok, cursor 16,823, bytes kept 62,913,940 | 12.272 ΓåÆ 7.687 | **0.000** on every suite |
| `soren-125m-sft3-v0.1` | 57 complete teacher answers + 3,000 GSM8K-train rows (full + direct-answer formats), 4 epochs, lr 5e-5, run `52125793002` | 12,228 steps; SFT loss 7.497 ΓåÆ 1.633 | ΓÇö | **0.000** on every suite ΓÇö model learned GSM8K style (`####` endings even for capitals/code) but arithmetic/comprehension still wrong; GSM8K rows drowned chat rows 3000:57 |

Teacher regeneration with thinking disabled (run `52122854803`, Qwen3-1.7B): 118/118
kept answers usable (0 truncated-thinking, 0 held-out overlaps) vs 21/118 from the
thinking-enabled run. Next SFT variants use that balanced chat/code/general set
with answer-only GSM8K (800 rows) at 3 epochs, lr 3e-5, on both the FineMath and
SmolLM bases; promotion still requires a measured held-out improvement.

Loss falling on training text with held-out task accuracy stuck at zero means
the model is learning FineMath problem *formatting*, not general chat/QA. More
steps on the same narrow data will not fix that; the next levers are broader
general/code corpora (SmolLM slices), a stronger SFT mixture (WP52 regenerated
with thinking disabled + GSM8K train), and promotion only on measured held-out
improvement. No capability claim is made for any checkpoint above.

## WP58-WP61 training-consumption fixes and SmolLM v0.2 (2026-12-28 to 2026-12-29)

**Token-accounting correction:** earlier rows above that quote corpus volumes
(e.g. "13.56M tok") were *loaded* corpus tokens, not tokens processed by
optimizer steps. Production metadata now records `tokens_loaded` and
`tokens_processed` separately; all rows below use processed tokens.

| WP | Change | PR | Evidence |
|---|---|---|---|
| WP58 | Streaming pretraining: shuffled epoch windows without replacement, real `--batch-size`, warmup-cosine LR, consumed-token accounting; native serving stops on `<|eot|>` as well as `</s>` | #14 (`978b894`) | 39 targeted tests pass; EOT stop cut mean completion on `soren-smollm-sft-v0.1` to 18.6 tok (score unchanged, 1/21 raw) |
| WP59 | Dataset-level `skip(offset)` for streaming resumes + progress/RSS stage logging | #15 (`cae4c9f`) | Run `52395437932` (batch 16 x seq 512) died exit 137 (SIGKILL/OOM) during manual per-record skip, before any step/upload; HF repo unchanged. After WP59 the same skip takes ~1.4 s |
| WP60 | Cursor from the exact touched-window set, not a token prefix (prefix semantics silently skip untrained docs under shuffling) | #16 (`d314fa5`) | +2 unit tests (scattered touches cannot jump the cursor) |
| WP61 | Persist cumulative touched windows in checkpoint metadata (slice-identity checked); resumes train remaining windows first; `corpus_bytes_at_cursor_this_run` | #17 (`f2eea6a`) | +4 unit tests (25 production-train tests pass). `soren-smollm-v0.2` predates the cumulative list, so its 1,200 touched windows are not recoverable; first WP61 resume starts cumulative fresh (no data loss, possible repeats) |

| Checkpoint | Training data | Steps / tokens processed | Loss | Held-out score (21 tasks, greedy, 48 tok) |
|---|---|---|---|---|
| `soren-smollm-v0.1` (base, for comparison) | SmolLM-Cosmopedia-v2 slice, ctx 512 | 1,000 steps / 512,000 tok processed (13,562,295 loaded) | final 7.428 | **0/21 raw** |
| `soren-smollm-sft-v0.1` (for comparison) | 954 SFT rows (Qwen3-0.6B 36 + Qwen3-1.7B no-think 118 + GSM8K answer-only 800), 3 epochs, lr 3e-5 | SFT final loss 0.928 | — | **1/21 raw** (chat greeting), 0/21 chat-wrapped |
| `soren-smollm-v0.2` | Resumed from v0.1 (optimizer restored), next Cosmopedia slice at offset 16,823 (60 MiB cap), batch 4 x seq 512, lr 3e-4 warmup 50 cosine to cumulative step 1,300, run `52398605262` | 300 steps / **614,400 tok processed**, 1,200 distinct windows touched, 13,578,588 loaded; cursor stays 16,823 (no prefix doc fully touched in one run — WP61 now accumulates across runs); wall 2,902.8 s | 7.812 → 7.636 final (mean last 10: 7.455) | **0/21 raw** (same as base) |
| `soren-smollm-v02-sft-v0.1` | Identical SFT recipe/data as `soren-smollm-sft-v0.1`, base = v0.2, run `52542104658` | 3 epochs, 954 usable rows | final 0.876 (mean last epoch 1.727) | **0/21 raw** — worse than v0.1+SFT (1/21); greeting regressed to garbage, most math replies are a bare number or empty |

Checkpoint hashes (SHA-256 of `model.safetensors`, manifest-verified on
download): `soren-smollm-v0.2`
`f310a92ba785f6b0dbd07d77824600ea919b5e09403000d027a5e4dec5e786c6`;
`soren-smollm-v02-sft-v0.1`
`46c2f05d8ed8aede07dea3e0f7e3250cb4e2ac701a6736e09d9e08b04fda0a37`.
HF model repo head after these uploads: `cb8f7b2c516e5ff6f3c75b45d16caddf9ce9be9d`.

**Interpretation:** the WP58-WP61 fixes make training consumption exact and
resumable (processed-token accounting, no skipped documents, cursor/epoch
progress across runs), and v0.2's language-modeling loss did improve. But the
extra 614k pretraining tokens did **not** improve held-out task accuracy, and
SFT from v0.2 scored below SFT from v0.1. The binding constraint is SFT data
scale/format (only 154 teacher demonstrations), not pretraining steps on the
same slice. Next levers, in order: (1) generate a larger, broader teacher
demonstration set (chat/math/code) with the pinned Qwen teachers; (2) SFT
mixture/epoch tuning against the sealed suite; (3) continued pretraining
across slices now that WP61 cursor progression works. No checkpoint above is
promoted; no capability claim is made.

## WP62 expanded teacher data and first WP62 SFT (2026-12-29)

| Item | Detail | Evidence |
|---|---|---|
| WP62 prompt pool | 396 deterministic templated prompts added (math 190, general 70, greeting 48, code 44, summary 44); total pool 516 with seed; opt-in `--prompt-set expanded` (default `seed` unchanged) | PR #19 (`50a60dd`); zero overlap with the 21 sealed held-out prompts (asserted in tests); teacher-SFT-gen suite 16 passed |
| Generation run `52554427848` | Qwen3-1.7B (pinned `70d244cc`), no-think, 320 prompts (`prompt_set=expanded`), max 256 new tokens, greedy | 306 kept / 14 rejected (5 exact-duplicate, 1 near-duplicate, 8 refusal); domains general 64, math 64, code 64, summary 59, greeting 55; uploaded to `soren-datasets` at `sft/Qwen/Qwen3-1.7B/52554427848/` (dataset sha `3591dd4e`); demonstrations sha256 `4450f66904de574f64e87baeffe59d2df64879564e3c2a06e346d8b0e85dc5b5` |
| `soren-smollm-wp62-sft-v0.1` | Base `soren-smollm-v0.1`; SFT rows 1,142 usable (Qwen3-0.6B 36 + Qwen3-1.7B WP62 306 + GSM8K answer-only 800), 3 epochs, lr 3e-5, run `52612133238` | SFT final loss 5.445 (last batch), mean last epoch 2.017; weights sha256 `90fdffd2fabc1021e40d40c9260b80cb003a2630c41d14d163a61899ef3f51f7` (manifest-verified) |
| Held-out: WP62 SFT | Sealed 21-task suite, greedy, 48 tokens | **0/21 raw, 0/21 chat-wrapped** (vs 1/21 raw for the pre-WP62 `soren-smollm-sft-v0.1`); raw generations degenerate into repeated headings, wrapped generations often stop after one or two tokens. A single-task difference at n=21 is not significant; no improvement is claimed |

**Interpretation:** tripling teacher demonstrations (154 → 460) at the same
3-epoch recipe did not improve held-out accuracy. Remaining levers being
exercised next: (2) SFT epoch/LR tuning (8 epochs, lr 5e-5 variant) and
(3) a longer WP61 pretraining continuation (`soren-smollm-v0.3`,
target 2,200 cumulative steps) whose cumulative touched-window cursor now
accumulates across resumes. Promotion still requires a measured held-out
improvement over 1/21; none of the checkpoints above is promoted, and no
capability claim is made.

## Plan close-out: SFT epochs, v0.3 continuation, v0.3+SFT (2026-12-30)

All remaining levers from the plan were exercised on free CPU with measured
held-out evaluation (sealed 21-task suite, greedy, 48 tokens, raw prompts and
Veyra chat-template-wrapped prompts). No checkpoint improved on the prior
best (1/21), so **nothing is promoted** and no capability claim is made.

| Checkpoint | Recipe | Result |
|---|---|---|
| `soren-smollm-wp62-sft8-v0.1` | WP62 mixture (1,142 usable rows), 8 epochs, lr 5e-5, run `52623142416`; mean last-epoch loss 0.433 (memorization regime); weights sha256 `192f044b48c0eae821234c9b39540db11dd570f51698b69b69c2199a4b997fc8` | **0/21 raw, 0/21 wrapped** — more epochs/LR did not help |
| `soren-smollm-v0.3` | WP61 continuation from v0.2: identical slice (offset 16,823, loaded cursor 33,674), 900 steps × batch 4 × seq 512 = **1,843,200 tokens processed**, 3,600 distinct windows (cumulative list persisted: `windows_touched_cumulative` = 3,600), loss 6.87 final (mean last 10: 6.79), run `52623147151`; weights sha256 `d5f8dd407cfba0464f554af9c629c7ff9ed9267bad8fb0d5ade56b98da7393bb` | **0/21 raw, 0/21 wrapped** (same as v0.1/v0.2 bases). Cursor note: even with 3,600/26,500 windows touched cumulatively, the first documents are not all fully touched, so `corpus_cursor_records` correctly stays at 16,823 — the slice epoch will complete after ~26,500 windows (~6,625 batch-4 steps) total |
| `soren-smollm-v03-wp62-sft-v0.1` | Base v0.3 + WP62 mixture, 3 epochs, lr 3e-5, run `52657690572`; final loss 1.784 (mean last epoch); weights sha256 `5b67b62431207da9f55a1e8f835e9ab37bff65c8277c6933e557ee0ac278fe2a` | **0/21 raw, 1/21 wrapped** (chat 1/6 wrapped) — ties the prior best 1/21, and is the first checkpoint to score in the chat-wrapped (serving) format, where all predecessors scored 0/21. At n=21 this is not a significant improvement |

HF model repo head after these uploads: `4e2079b3289c1ff073d04a00eb76862c857741e0`.

**Conclusion of this plan cycle:** training-consumption correctness is fixed
and verified (exact processed-token accounting, no-replacement shuffled
epochs, cumulative cursor/epoch state across resumes, dataset-level skip).
Held-out capability did not measurably improve from any lever tried at free-CPU
scale: more Cosmopedia pretraining (v0.2, v0.3), 3x more teacher data (WP62),
and heavier SFT (8 epochs) all remain at 0-1/21. The remaining binding
constraints are compute/data scale beyond free CPU (paid GPU approval is still
outstanding) and/or a larger, higher-quality SFT corpus. Recommended next
steps, in order: (1) complete the v0.3 slice epoch and continue across slices
with uninterrupted WP61 cursor progression; (2) generate the remaining ~196
expanded prompts plus a second teacher pass for diversity; (3) obtain paid
GPU approval for a real pretraining run. Until a checkpoint beats 1/21 on the
sealed suite, production serving stays on previously validated models and no
frontier/best-model claim is made.

## WP63 connected system: tools + retrieval + routed specialist (2026-12-30)

Owner direction: split the work across repositories/systems and connect
them, instead of expecting the single 125M checkpoint to be smart alone.
Implemented as `soren-connected-v0.1` (`ml/serving/connected.py`, PR #22,
merge `7c9d2ca`): native Soren-125M remains the labelled fallback in
`eliosmernica15/soren-models`; deterministic tools (math/science/spatial)
and attributed retrieval answer where supported; a pinned third-party
specialist (Qwen3-0.6B, Apache-2.0 per its snapshot LICENSE) answers
general/coding when configured. Specialist pin/hash/role are recorded
manifest-only in `eliosmernica15/soren-specialists@2b0485e` (weights are
loaded locally from the pinned upstream snapshot, sha256
`f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`,
never redistributed or relabelled as native). SFT data remains in
`eliosmernica15/soren-datasets`. This is a **system** capability; the native
checkpoint's sealed score is unchanged (0/21 raw, 1/21 wrapped) and nothing
was promoted on that basis.

Live Playground battery (local Studio + API, temperature 0, fresh
conversation per question, 2026-12-30):

| Route | Questions | Result |
|---|---|---|
| Deterministic math tool | 17+25, 6*7, 100-58 (all "number only"), 2x+6=14, 15% of 200, 45 divided by 9, half of 84, sqrt(144), 2/3+1/6 | **all correct** (42, 42, 42, x=4, 30, 5, 42, 12, 5/6), labelled verified |
| Science tool | 100 km→miles, 5 km→meters, hypotenuse 3-4, gcd(48,18), cube mesh | **all correct** (62.137 mi, 5000 m, c=5, gcd=6/lcm=144, 12-triangle cube) |
| Retrieval | "What does the Soren progress report say is the best measured held-out score?" | evidence excerpts containing **1/21**, attributed (after distilled-query fix; raw question ranked the wrong chunk first) |
| Routed specialist | greeting, capitals France/Japan, water/H2O, photosynthesis, `square`/`add`/`is_even`/`larger_of_two`/`reverse_text`, JSON status/count, apples/tram/library/garden/cookies/Maya word problems | **all correct** incl. multi-step word problems (23, 41, 106, 62, 12, $8) |
| Specialist near-miss | "Respond politely when someone says thank you." | "Thank you for your kind words!" — polite but not the expected "you're welcome" |
| Honest failures | derivative of x^2+3x (symbolic sandbox unavailable on Windows → labelled failure, no blank/fabrication); pre-specialist native fallbacks for general questions (this is what the earlier Playground test showed) | labelled, not hidden |

Bugs found and fixed by this testing (all in PR #22): math NL extraction
poisoned by "Reply with the number only."; "a quarter of" article parsed as
a call; word operators ("divided by", "times", "half/quarter of")
unsupported; science long unit names unknown; spatial pattern `obj`
matching inside "object" (JSON misrouted to 3D); vision pattern `photo`
matching inside "photosynthesis"; blank tool results returning empty
completions; local-doc retrieval diluted by question wrappers. Suites:
connected/router/math/science 54 passed, 2 skipped (+11 new tests).

Known limits: specialist generation on this CPU is slow for long answers
(tram at 128 tokens exceeded a 120 s browser wait; short answers are
seconds); both models resident use most free RAM (~1.6 GB free after load);
native Soren fallback is still weak for anything the tools/specialist do
not cover; derivative/integral symbolic work needs the Linux sandbox.
Next: keep the loop on harder/mixed questions in the Playground, consider
Qwen3-1.7B specialist if RAM allows, and continue the separate native
track (MoE-350M/3B) only with explicit compute approval. No frontier or
native-capability claim is made here.

**WP63 battery 2 (same day, after PRs #24/#25):** continued browser loop
found and fixed three more routing defects — temperature conversion
dead-ended at the science tool (now labelled specialist fallback; 72°F =
22.22°C correct), multi-turn context was dropped (now role-labelled
transcript; "My name is Alex" → "What is my name?" correct), "chart"/
"diagram" words in text misrouted to vision/memory inspectors (patterns
word-bounded; explicit memory phrases take precedence over generic
research). Additional correct answers: derivative x²+3x = 2x+3 (specialist
fallback; symbolic sandbox unavailable on Windows), prime factors of 60,
847×936, 2+3×4 precedence, train speed 80 km/h, scaling-plan retrieval
containing 3,003,336,704, code bug-fix, one-sentence summary, French
"good morning", haiku. Recorded misses: capital of Australia answered
"Sydney" (correct: Canberra) — a 0.6B specialist knowledge limit, not
patched with hardcoding; "you're welcome" phrasing near-miss (above);
gravity explanation gave one sentence where two were requested. Merges:
#24 (`5f0d923`), #25 (`8c5ff91`).

## WP64 bigger native model: Soren-MoE-350M trained + SFT (2026-12-31)

Owner direction: make the model bigger/longer-context, train it, and test
independence (no live third-party model at inference; teacher knowledge
only via training data). PR #27 (`a0adaac`) generalized the free trainer
with `--arch {soren125m,moe350m}` built from the canonical
`ml.models.soren` configs, with a hard refusal to resume across
architecture versions.

| Checkpoint | Training | Measured |
|---|---|---|
| `soren-moe350-v0.1` | Fresh MoE-350M (`veyra-007-moe`, 349,075,200 total / 144,994,560 active, vocab 32,768, ctx 512, batch 2), Cosmopedia-v2 slice offset 0, 200 steps / 204,800 tok processed, run `53003899843`; loss mean-last-10 9.234 | — (base) |
| `soren-moe350-v0.2` | Resume (optimizer restored), same slice, +1,000 steps / 1,024,000 tok, cumulative windows 2,400, run `53008307018`; loss 7.148 (mean last 10); weights sha256 `b6d9ea2882d625b814ccb3706120f1a878c62db894d1cdcdf6f3e0d89d73c1f7` | — (base) |
| `soren-moe350-wp62-sft-v0.1` | SFT on v0.2, WP62 mixture (1,142 usable rows), 3 epochs, lr 3e-5, run `53033769227`; final loss 1.685 (mean last epoch); weights sha256 `c55f0e1654932a7b6d3841d9fcc4b6592e824dfa7b7633bebad69d4067544351` | **Native-only sealed suite: 0/21 raw, 1/21 wrapped** (chat greeting) — same ceiling as the 125M line |

HF model repo head after these uploads: `1973d291c91c16c0f9c261e2c5a627e74dbaf544`.

**Playground 3D (PRs #28–#30):** "Generate a cube/sphere mesh" now renders
an interactive Plotly preview in Playground (same deterministic engine as
the tool; cube 12 tris, sphere 352 tris), verified visually. Two live
bugs fixed en route: `Vec3` vertex access (`.to_list()`) and same-turn
rendering (preview previously waited for the next rerun).

**Honest conclusion:** 2.8× parameters and 145M active/token did **not**
raise native held-out capability at this data/compute scale (1.23M
pretraining tokens + 1,142 SFT rows). Context remains 512 (the MoE config's
2,048 ceiling; 1M context is not reachable on free CPU — see scaling plan).
The connected system (tools/retrieval/specialist) remains the only path
answering correctly today; the native MoE is a strictly bigger, independent
base whose sealed score matches — not beats — the 125M. Next native levers
unchanged: orders-of-magnitude more pretraining tokens (paid GPU approval
still required), larger distilled SFT, and training at ctx 2048. No
promotion of the MoE checkpoint on capability grounds; no frontier claim.

## WP65 truncation fix + free 1M streaming context with lossless compaction (2026-12-31)

**Truncation bug (user-reported: landing page cut off mid-sentence):** root
cause was a chain of 512-token clamps — connected backend inherited the
native checkpoint's 512 context, `prepare_generation` clamped output to
~256, Studio estimated 1 token/char with a 256 default, API capped 2048.
Fixed in PRs #32/#34 (`da95ad8`, `544f5d6`): connected declares effective
context (32,768 with specialist; 8,192 router-only), output cap 8,192,
native fallback self-clamps to its real window, catalog prefers the
backend-served context, Studio ~4 chars/token + 1,024 default. Verified:
Luna Brew landing page now completes (2,624 chars, closing `</html>`,
hero/menu/footer; API 200, finish=stop). A co-resident RAM preflight bug
(PR #36) that refused the specialist under memory pressure was also fixed.

**1M context for free (PRs #33/#35, merges `67682c4`, `3c2b200`):** no
purchase or 1M-token training required. `StreamingNativeBackend` streams
up to 1,048,576 tokens (advertised in `/v1/models`) through the native
checkpoint with O(window) memory: sliding-window KV cache, chunked
prefill, RoPE positions rebased to the retained window. **Compaction is
lossless by design:** sink tokens + tail are retained; every evicted token
is archived (sha256-tracked) and a compact remembered-context block
(query-relevant excerpts + head/tail, provenance-labelled) is re-injected
so early facts stay answerable after the window resets. Catalog advertises
`context_length: 1048576` for `soren-connected-v0.1` in Playground.
Unit proofs: streaming == native on short prompts; planted fact ZEBRA-42
survives 20k-token eviction into the injected block; KV stays <= window.

**Speed (honest):** short answers are fast (greeting 2.6 s, tool math
instant). Long specialist generations (1,024 tokens) take ~47 s clean and
>180 s under memory pressure (0.5 GB free with both models resident) — the
browser Studio client times out on such requests ("could not connect"),
even though the same API call completes given time. Fixes available:
keep max_tokens modest by default, unload the native weights while the
specialist answers general chat (already lazy-load adjacent), or a faster
specialist/quantization. Nothing here needs paid compute; a GPU would
mainly buy speed and trained-at-length quality, which remains outstanding
approval. Native weights themselves are unchanged (0/21 raw, 1/21 wrapped).

## WP66 colored 3D objects + skills sweep (2026-12-31)

3D upgraded from single primitives to composed, colored, watertight
objects (PR #38, merge `8eed710`): car (10 parts, 768 tris, color-word
tint), house (6 parts), tree (4), rocket (7), chair (6), table (5), lamp
(4), plus cone/prism primitives. Router detects object requests incl.
colors and returns per-part geometry+color+validation; Playground renders
multi-trace colored Plotly scenes with ground grid + upright camera
(fixes: bumper placement #39, Y-up cylinders + camera axes #40/#41).

Browser-verified in Playground this session: blue car (correct tool
answer + colored preview), upright rocket (white body/red nose+ fins/
porthole/flame), house (cream walls/red roof/door/windows/chimney),
math 847×936, km→m conversion, `square(x)`, Tokyo, retrieval containing
1/21, needle recall ZEBRA-42, multi-turn name memory. Long landing page
(2,942 chars, closing `</html>`) now completes in-browser after the
600 s Studio timeout fix (#42) — previously it died at Studio's 120 s
client timeout even though the API completed it. Remaining known limits:
specialist knowledge misses (Australia=CANBERRA answered Sydney),
thanks-phrasing near-miss, slow long generations under RAM pressure,
native weights still 0/21 raw / 1/21 wrapped (unchanged by WP65/WP66).

## WP67 crazy-detail objects + procedural 4K textures (2026-12-31)

Every object gained detail parts (all individually watertight): car 39
parts / 1,748 tris (hubs, grille, mirrors+stalks, door seams/handles,
sills, spoiler+struts, exhausts, plates, antenna, taillights), rocket 33
parts / 5,960 tris (body bands, porthole ring, boosters+caps, nozzle,
flame core, 16 rivets), house 27 parts (window frames+bars, door
frame/handle/step, ridge beam, chimney cap, foundation, bushes/planters,
path stones, mailbox), tree 20 parts (branches, 5 foliage clusters,
apples, stones), chair (cushion, back slats, stretchers), table (shelf,
trim, book, mug+handle, vase+flowers), lamp (shade rim, finial, pull
chain). Tessellation raised throughout (36-seg wheels/rocket body,
22×16 foliage spheres).

Procedural textures (`ml/spatial3d/engine.py`): deterministic numpy
generators for wood/metal/paint/foliage/roof/stone at true 4096×4096
(verified: wood 4K in 4.5 s, 7.2 MB PNG, mean RGB recorded), plus
per-vertex `texture_tint` shading with gradient colorscales in the
Playground preview (Mesh3d `intensity`, PR #46) and fitted camera/legend
(PR #47). Browser-verified: detailed blue car (hubs/spoiler/mirrors/
seams/plates visible), upright rocket, house, tree, chair, lamp, table.
Live bugs fixed en route: Mesh3d `surfacecolor` → `intensity`, car
bumper orientation, Y-up cylinders + camera axes, same-turn preview
rendering. Tests: 48 passed (3D objects/connected/router). Note: this is
high-detail stylized procedural geometry with procedural texture shading,
not photoreal scanned assets; native weights unchanged (0/21, 1/21).

## WP69 native curriculum distillation into MoE-350M (2027-01-01)

Owner direction: capabilities must live in the native model itself
(teacher knowledge baked in at training time; no live third-party model
at inference). Built `scripts/gen_native_curriculum.py`: 564 deterministic
rows (112 coding with executed-verified bodies, 276 math, 24 3D-code
incl. engine-generated Blender scripts, 98 facts, 43 JSON, summaries/
polite), sealed overlaps excluded by construction; uploaded to
`soren-datasets` as `sft/curriculum/v2.jsonl` (sha256 79121c16…, dataset
head 6e6f0197). SFT workflow gained `demonstrations_extra` (PR #50).

`soren-moe350-curriculum-sft-v0.1`: base `soren-moe350-v0.2`, demos 460 +
curriculum 564 + GSM8K both (1,600) = 2,503 usable rows, 2 epochs, lr
3e-5, run `53082217019`; final loss 1.011 (mean last epoch 2.547); weights
sha256 `11ba2299414e33c8933c74a134c48d9bd014321b25e0e0b91cc9bae825f35645`.

**Native-only measured (sealed 21, greedy 48 tok): 0/21 raw, 2/21 wrapped**
(coding-suite `add` correct function + JSON schema pass) — up from 1/21
wrapped, still far from usable independence. Playground native-only test
(specialist OFF, MoE fallback): greeting/capital/code answers still wrong
multi-turn ("64", "4 since x") — recorded as-is from screenshots.
Conclusion: distillation format skills (JSON shape, simple function
shape) transferred; general capability did not at this scale. The
connected system (tools/specialist) remains the correct-answering path;
native independence needs orders-of-magnitude more tokens/data and/or
paid GPU training, still pending owner approval. No promotion claimed.

## WP70-WP74 connected two-account lineage + specialist fixes (2027-01-02)

**Quota diagnosis corrected.** SFT run `53216784039` (`soren-moe350-sft-v0.4`
on verified v0.2) failed at epoch-1 upload with the exact error
`403 Forbidden: Private storage limit reached for user eliosmernica15`.
The earlier "transient 403 / quota ruled out" conclusion was wrong: repo
HEAD was 39.21 GB, a fresh 200 MB probe fits, fresh 1.4-1.5 GB blobs are
rejected. With owner approval (capability-neutral only), deleted the
poisoned `soren-moe350-v0.3` (4.194 GB, SHA-256 mismatch, manifest archived
locally) plus metadata-only partials (v0.4, v0.5, sft-v0.3, sft-v0.4);
HEAD fell to 35.01 GB yet a fresh 1.5 GB probe still failed on **both**
same-account repos, proving the limit is per-user (across repos/stored
objects), so a second repo on the same account adds no quota. All
verified-good checkpoints untouched.

**Second account connected, not copied.** Owner created `losimer100`;
token delivered via local txt file only (never chat), stored as GitHub
secret `HF_TOKEN_V2`, txt deleted, local CLI switched. Created private
`losimer100/soren-models-v2` + `losimer100/soren-datasets-v2`. An initial
seed (v0.2 eval subset + trimmed manifest, SHA-verified; datasets mirror)
was then **removed** per owner direction: account 2 is forward-only (new
checkpoints), account 1 stays base/archive, `veyra-labs` is the control
plane for one lineage. Code: PR #56 cross-repo resume/base/tokenizer vs
upload repos; PR #57 per-run `hf_token_secret` selection (+ gen-teacher
`dataset_repo`); PR #58 SFT `dataset_repo` input; PR #59 dual-token
cross-account runs (downloads read with `HF_TOKEN`, `hf upload`
subprocesses use `SOREN_UPLOAD_TOKEN`/`HF_TOKEN_V2` override in periodic,
final and SFT epoch uploads). Defaults unchanged throughout; dummy-token
env behaviour and 40 existing unit tests verified for PR #59.

**Runs.** Account-1 pretrain `soren-moe350-v0.6` (run `53225969615`,
resume v0.2 optimizer=yes, target 2,200) **failed** 02:16Z. Log analysis:
output stops mid-`consume_streamed_records` (kept=15982, 59.9 MB of the
62.9 MB cap), zero training-step prints, no traceback - a silent stall or
kill, cause undetermined from the log (see WP74). Account-2 runs from
master `39c3ca8` (dual-token: read account 1, write account 2):
pretrain `soren-moe350-v0.7` (run `53231952954`, resume v0.2 -> 2,200,
60 MiB Cosmopedia slice, batch 2 x seq 512, save every 500) and SFT
`soren-moe350-sft-v0.5` (run `53231956926`, base v0.2, merged demos v3 +
curriculum v3 + GSM8K both, 2 epochs lr 3e-5). Both in progress at last
check (02:28Z) with no uploads landed yet; outcomes pending, not claimed.

**WP73 specialist multi-turn (Playground).** Sequence `hi` -> rate a
landing page -> create a Next.js+Python landing page: single-turn API
complied with full code pre-fix, multi-turn browser deflected. PR #60
(structured `generate_messages` instead of transcript-as-one-user-blob)
was insufficient - correct history includes the model's own turn-2
deflection and the 0.6B specialist stayed in that persona. PR #61
(system prompt + fresh-task reset + temperature cap) **regressed** to
5/5 refusals across temperatures (measured matrix, single-turn
included); PR #62 reverted system prompt/cap, keeping structured
messages + fresh short build/rate-task reset. Post-revert API A/B/C/D
all comply (4,635 / 4,731 / 2,902 / 1,101 chars) and browser retest
passes end-to-end (rating delivered "Final Rating: 5/5", landing-page
code delivered with Flask/Next.js structure). This is the connected
specialist path only; native weights unchanged (best sealed 0/21 raw,
2/21 wrapped). Imported-3D browser checks also recorded: Lamborghini
decimated GLB 246 parts / 39,464 tris / 98 materials (textures-used 0 in
the decimated export - known limitation), image->3D relief 1 part /
50,562 tris, procedural blue car 39 parts / 1,748 tris.

**WP74 stream stall timeout (PR #63).** `consume_streamed_records` arms
a per-record SIGALRM (default 180 s) raising `TimeoutError` with
seen/kept/bytes context instead of hanging silently; loop converted to
manual `next()` with try/finally timer cleanup; degrades gracefully
where SIGALRM is unavailable. New stall regression test (Linux; skipped
on Windows - 28 passed, 1 skipped locally). Applies to future dispatches.

**Next:** account-2 first uploads (dual-token proof), sealed raw+wrapped
eval of `soren-moe350-sft-v0.5`, Playground native-only swap test.
Larger/GPU training still requires explicit paid approval (owner's
no-paid-compute decision stands); free CPU loop continues.

