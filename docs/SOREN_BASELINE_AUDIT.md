# Soren Baseline Audit (Phase 0)

**Date:** 2026-12-23
**Auditor:** SubQ Savant 1.4 (OpenCode agent)
**Repository:** `eliosmernica15/veyra-labs` (private)
**Default branch:** `master`
**Audited commit:** `38936f41f5fb7c734f76d6fc9c141c973ca4fa2b` (2026-12-09 19:07:41 +0100)
**Feature branch for this work:** `feature/soren-model-platform`

## 1. Repository state

- `master` HEAD at audit time: `38936f4` "Add Opus/Fable-class ultra capability surface and harden merge integration."
- Working tree: clean at clone; tracked `__pycache__/*.pyc` files regenerate on any test run (hygiene issue, see Section 8).
- Open pull requests at audit time: #10 (`cursor/cloud-agent-...`), #8 (`arena/31d0bef4`), #7 (`arena/b3ed8339`).
- Tags: `veyra004-v5-cpython-v3.14.7-ctx512-20261010` is the only tag.
- GitHub CLI (`gh` 2.83.2) authenticated as `eliosmernica15` with scopes `gist, read:org, repo, workflow`. No `codespace` scope (remote Codespaces unavailable until `gh auth refresh -h github.com -s codespace`).
- No secrets found in tracked files (scan for GitHub/HF/OpenAI/AWS token patterns and private keys; only hit is a synthetic example string in `tests/unit/test_tokenizer_and_data_v5.py`).

## 2. Architecture inventory

| Component | Status |
|---|---|
| `ml/models/veyra007_008.py` | Present. Veyra-007 dense / MoE / Veyra-008 hybrid, QK-norm, MTP heads, exact `param_estimate()`. |
| `ml/models/veyra005.py` | Present. Decoder-only GQA/SwiGLU/MoE with KV cache. |
| `ml/models/loader.py` | Present. Architecture-dispatching checkpoint loader with `weights_only=True` safe loading. |
| `ml/models/transformer.py` | Present. Legacy `VeyraPrime` (Veyra-000 architecture). |
| `ml/training/train_loop.py` | Present. Real training loop with checkpoint/resume, eval, gradient clipping. |
| `ml/training/hardware.py` | Present. Hardware inspection gates. |
| `ml/post_training/grpo.py` | Present. Verifiable-reward GRPO. |
| `ml/foundation/hf_loader.py` | Present. Local-only, revision-pinned, `trust_remote_code=False`, hash-checked loader. |
| `ml/registry/registry.py` + `ml/registry/data/models.json` | Present. Lifecycle registry with audit log; third-party entries default to `under_review`. |
| `ml/model_router/` | Present. Router + selection with backend/benchmark/hardware gates. |
| `services/api/main.py` | Present. Legacy routes only: `/api/health`, `/api/system`, `/api/models`, `/api/checkpoints`, `/api/generate`, `/api/v2/chat`, `/api/v2/chat/stream`, `/api/v2/assistant`, ... No `/v1` catalog or OpenAI-compatible endpoint. |
| `apps/studio/app.py` | Present. Playground uses an inference-backend `st.selectbox` fed from `/v1/backends`; default option "Veyra Prime". No Soren entry. |
| `ml/models/soren.py` | **Does not exist.** |

## 3. Checkpoint and artifact manifest

All tracked artifacts under `checkpoints/` and `datasets/` were hashed (SHA-256, first 16 hex chars shown). Total tracked artifact payload: ~57 MB.

| Artifact | Bytes | SHA-256 (prefix) |
|---|---:|---|
| `checkpoints/checkpoint_final.pt` | 6,826,181 | `69f4a114c1a12d87` |
| `checkpoints/checkpoint_step_10.pt` | 6,826,481 | `17aa5fd123ad86f8` |
| `checkpoints/checkpoint_step_20.pt` | 6,826,481 | `ec6ee920ddb8f76a` |
| `checkpoints/checkpoint_step_30.pt` | 6,826,481 | `ec7b5b92b77a50be` |
| `checkpoints/checkpoint_step_40.pt` | 6,826,481 | `5521016393c04e71` |
| `checkpoints/checkpoint_step_50.pt` | 6,826,481 | `4eb6124636a1db43` |
| `checkpoints/veyra009_chat_v2.pt` | 18,807,237 | `8d46a529000cf0eb` |
| `datasets/processed/tokenizer.json` | 9,311 | `5ef5907bd81e1288` |
| `datasets/processed/tokenizer_veyra004.json` | 289,952 | `b0e13a4840271073` |
| `datasets/processed/veyra007_genesis_v1/tokenizer_veyra007.json` | 41,586 | `23d4a311a6552b9e` |
| `datasets/processed/veyra009_chat_v2_train.pt` | 7,178,845 | `1111ae6da143f0ee` |
| `datasets/processed/veyra009_chat_v2_val.pt` | 799,463 | `9007bbe3e2896cfe` |

Key findings:
- The README's statement is confirmed: the checked-in Veyra-000 family is ~564K parameters (six `.pt` files, ~6.8 MB each), context 128, vocab 155.
- The `checkpoints/veyra007_genesis_v1/*` and `checkpoints/veyra005_nano_v1/*` directories contain **only `metadata.json`** - no Safetensors weights. Earlier 125M-class Veyra-007 weights are not present in this checkout.
- Full SHA-256 hashes are reproducible with `Get-FileHash -Algorithm SHA256 <path>`.

## 4. Environment at audit time

- OS: Windows (win32), AMD Ryzen 7 5700U, 8 cores / 16 threads, 13.8 GB RAM.
- **No GPU attached** (`torch.cuda.is_available() == False`). Any real training must run on remote GPU hardware.
- Python 3.11.9, PyTorch 2.14.1+cpu, FastAPI 0.104.1 globally (too old for pydantic 2.14).
- CI (`hosted-cpu-verify`) runs Ubuntu 22.04, Python 3.12, `torch==2.8.0+cpu`.
- Hugging Face `hf` CLI installed; **not authenticated** (`hf auth whoami` -> "Not logged in").
- GitHub Codespaces: not usable yet (`codespace` scope missing; billing/quota not verified).

## 5. Test baseline

Test environment for the baseline: scratch clone at the audited commit, Python 3.11.9 venv layered over system packages with `fastapi>=0.110` upgraded (the global FastAPI 0.104.1 cannot import with pydantic 2.14). This reproduces the same 7 collection errors seen in the latest CI run on the open PR branch.

Command: `python -m pytest tests agent/tests -q --continue-on-collection-errors`

**Result: 87 failed, 337 passed, 15 skipped, 7 collection errors in 138 s.**

- The 7 collection errors are the same modules that fail CI on the open PR branch (Section 8, item 1).
- The 87 failures are pre-existing on `master` in this environment and are not yet triaged individually. Confirmed example of real drift (not environment): `tests/unit/test_model_v2.py` expects `Config.positional_encoding`, which the current `ml/models/transformer.py` does not define. Other clusters (API `/v1` routes, tokenizer artifacts, training validation, checkpoint safety) still need per-test triage before being classified as code drift vs. platform/version effects (Windows vs. Ubuntu, Python 3.11 vs. 3.12, torch 2.14.1 vs. 2.8.0).
- Additional spot check: `tests/integration/test_api.py` exercises `/v1/chat/completions`-style routes that `services/api` does not implement on `master` (only `/v1/backends` exists), which is consistent with the API gap in Section 8, item 3.
- Working rule for Soren work packages: the baseline failure set is recorded here; no Soren PR may increase it, and CI collection must be repaired before release gates can be trusted.

## 6. Verified Soren sizing

The proposed Soren configurations were evaluated against the checked-out `Veyra007Config.param_estimate()`:

| Config | param_estimate | Instantiated num_parameters | Active/token |
|---|---:|---:|---:|
| Soren-125M (D=768, L=12, H=12, KV=4, FFN=2816, V=32768, ctx 2048, MTP 2, tied) | 124,278,528 | 124,278,528 | 121,917,696 |
| Soren-3B spec (D=2048, L=48, H=16, KV=4, FFN=8192, V=32768, ctx 8192, MTP 2, tied) | 3,003,336,704 | not instantiated (sizing only) | - |

Both match the master plan's expected values exactly under the current formula.

## 7. CI status

- `Hosted CPU verification` on the latest open PR branch: **failing** (7 collection ImportErrors, same as local baseline).
- `Security regression tests`: passing on the same branch.
- No workflow run exists directly on `master` (workflow triggers on `feat/**`, `arena/**` pushes and PRs to `master`).

## 8. Gaps and blockers carried into Phase 1+

1. Seven pre-existing collection errors on `master` (missing symbols imported by tests):
   `ml.spatial3d.engine` (`Matrix4`, `Vec3`, mesh helpers), `ml.reasoning.engine` (`VeyraReasoningEngine`, `SandboxedCodeVerifier`, `FactualIntegrityVerifier`), `agent.core.approval_system` (`ApprovalTokenAuthority`), `ml.tokenizer.train_tokenizer` (`tokenizer_sha256`).
2. Tracked `__pycache__` bytecode pollutes diffs.
3. No `/v1` model catalog or OpenAI-compatible chat endpoint; `model_service.py` does not exist.
4. Legacy `/api/generate` selects the newest `.pt` by mtime - unsafe for Soren (must be replaced by registry-resolved selection while keeping the legacy route compatible).
5. No Soren model identity/config/registry entries yet.
6. No remote training orchestration, checkpoint bucket sync, or release packaging scripts.
7. HF Hub not authenticated; Codespaces unavailable; no GPU locally.
8. Registry holds third-party entries (`Qwen3`, `Qwen4`, etc.) all in `under_review` - no license has been human-approved yet.

## 9. Resource limits

- Local machine: CPU-only, 13.8 GB RAM. Fine for unit tests and tiny smoke runs; not for real pretraining.
- Remote GPU: TBD (Hugging Face Jobs or another approved provider; requires owner budget approval).
- HF storage: TBD (private repos/buckets to be created after `hf auth login` and namespace confirmation).
