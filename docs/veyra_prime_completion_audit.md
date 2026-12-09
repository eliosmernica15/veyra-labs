# Veyra Prime Completion Audit

**Audit date:** 2026-12-05
**Repository:** `eliosmernica15/veyra-labs`
**Work branch:** `feat/veyra-prime-enterprise-frontier`

This audit records the repository state before the next implementation milestone.
It distinguishes existing local functionality from capabilities that still need
implementation or validation.

## 1. Existing architecture

- **Model and training:** the Veyra Prime transformer is implemented in
  `ml/models/transformer.py`; checkpoint serialization/loading is in
  `ml/training/checkpoint.py`; the training loop is
  `ml/training/train_loop.py`. The evaluation path is
  `ml/evaluation/evaluate.py`.
- **Tokenizer:** BPE/ByteLevel training and loading are in
  `ml/tokenizer/train_tokenizer.py`. Checked-in artifacts include
  `datasets/processed/tokenizer.json` and
  `datasets/processed/tokenizer_veyra004.json`. The trainer now initializes the
  complete ByteLevel alphabet for newly trained tokenizers, but checked-in
  artifacts have not been replaced or paired with new model weights.
- **Dataset I/O:** general datasets use `ml/data/serialization.py` and
  weights-only PyTorch serialization. Legacy conversion is isolated in
  `scripts/convert_legacy_dataset.py`; the private hosted verification artifact
  remains a separately hash-pinned legacy exception.
- **API and local state:** `services/api/main.py` exposes FastAPI inference,
  evaluation, health, checkpoint and training routes. API-key authentication
  is configured through the existing verifier. Local training-job state is in
  `services/api/training_jobs.py`; evaluation history is in
  `services/api/evaluation_runs.py`; both use SQLite. These stores currently
  have no tenant ownership or schema migration framework.
- **Knowledge and retrieval:** `services/api/knowledge.py` exposes local
  knowledge operations, backed by `ml/retrieval/index.py` using SQLite FTS5.
  Search is lexical; approval state is operator-recorded and does not establish
  legal or factual verification.
- **Optional inference backend:** `services/api/backends.py` and
  `services/api/backend_routes.py` provide a disabled-by-default
  OpenAI-compatible adapter. Remote requests are HTTPS-only and require
  per-request transfer consent.
- **Studio:** `apps/studio/app.py` is the existing ten-section Streamlit
  interface; `apps/studio/api_client.py` handles API URL and credentials.
  Unsupported backend operations are shown as unavailable rather than
  simulated.
- **CI and checks:** `.github/workflows/hosted-cpu-verify.yml` and
  `.github/workflows/security-regression.yml` contain existing workflow
  coverage. `tests/` contains unit and API integration tests.

## 2. Existing working components and evidence

- The complete test suite passed **271 tests** on 2026-12-05 using Python 3.11.9.
- The repository's security remediation commit
  `02ee4d088b42a2a0ca4bd697d0e720524f73cc04` exists and is the current feature
  branch `HEAD`; it is an ancestor of the feature branch.
- The Studio is present and has AppTest coverage for its navigation and
  confirmation gates.
- Training and evaluation history persist locally; the training launcher uses
  a fixed trainer command and dataset path with bounded parameters.
- Retrieval has source metadata and reports retrieved material as
  `retrieved_unverified`; it is not native model context.
- The remote adapter requires explicit opt-in and does not claim provider usage
  or cost measurements it cannot obtain.
- `git diff --check` passed in the last implementation increment.

## 3. Known outstanding issues

1. **Tokenizer artifacts:** observed on the current checked-in files:
   `tokenizer.json` (vocabulary 155) decoded a sample as
   `"The qu ic k b ro w n fo x j um p s over the l a z y d o g ."`;
   `tokenizer_veyra004.json` (vocabulary 4096) added a leading space. Both fail
   exact round-trip for that sample. Existing checkpoint/tokenizer pairs must
   not be changed independently.
2. **Artifact identity:** the historical checkpoint lacks verified training
   manifest and tokenizer fingerprints. Matching vocabulary size alone cannot
   establish compatibility or training lineage.
3. **Native context:** the pinned private checkpoint reports a 512-token
   context. No million-token architecture, end-to-end processing, memory
   profile, or quality benchmark has been demonstrated. Retrieval and
   summarization are separate from native context.
4. **Tenant isolation and RBAC:** centralized API principal parsing and
   route-level roles are implemented. Job/evaluation rows are tenant-filtered,
   legacy rows remain under `legacy-unassigned`, and retrieval is database-
   isolated per tenant; the former shared retrieval database is left untouched
   and is not exposed under a tenant. Configuration still rejects multiple
   tenant IDs because shared checkpoint, dataset, and model artifact state is
   not tenant-scoped. This is not yet a multi-tenant service.
5. **Production readiness:** production startup validation now checks key
   strength, CORS/trusted-host wildcards, and positive limits. A verified
   SQLite state backup/restore CLI exists, but full deployment recovery,
   tenant-owned model artifacts, and deployment controls are still incomplete.
6. **Training evidence:** no new paired tokenizer/model training run or hosted
   compute job was launched. Paid compute and external data transfer remain
   unauthorized.

## 4. Exact files and services affected

| Workstream | Existing integration points |
|---|---|
| Tokenizer identity and compatibility | `ml/tokenizer/train_tokenizer.py`, `ml/training/checkpoint.py`, `ml/training/train_loop.py`, `services/api/main.py`, `apps/studio/app.py`, `tests/unit/test_tokenizer_v2.py`, `tests/unit/test_training_validation.py` |
| Native context and benchmark | `ml/models/transformer.py`, `services/api/main.py`, `apps/studio/app.py`, `tests/unit/test_model_v2.py`, `tests/integration/test_api.py` |
| Tenant identity and RBAC | `services/api/main.py`, `services/api/training_jobs.py`, `services/api/evaluation_runs.py`, `services/api/knowledge.py`, `ml/retrieval/index.py`, `apps/studio/api_client.py` |
| Production readiness | `.github/workflows/`, `services/api/main.py`, `services/api/training_jobs.py`, `services/api/evaluation_runs.py`, `.streamlit/config.toml`, `docs/API.md` |
| Verification and reporting | `tests/`, `docs/enterprise_frontier_baseline.md`, this audit |

These are integration points, not a claim that the listed files are the only
ones that will change. Workstream findings may refine this map before code
changes.

## 5. Proposed implementation changes

1. Complete an exact tokenizer failure diagnosis; create immutable, fingerprinted
   tokenizer manifests for new artifacts; validate save/load determinism; enforce
   checkpoint compatibility without rewriting historical assets.
2. Trace the full native context path, then add a real-tokenizer/inference
   benchmark harness with resource admission checks. Record only measured
   lengths and explicitly reject unsupported requests.
3. Establish trusted principals and centralized permissions before enabling
   shared-tenant use. Add tenant IDs, scoped reads/writes, and tested migrations
   for tenant-owned records and background jobs.
4. Add production-profile configuration validation and real readiness checks;
   preserve local development behavior under an explicit local profile.
5. Integrate actual compatibility, context, tenant, and readiness states into
   the existing Studio; do not rebuild it.
6. Run focused and full regressions after each coherent increment. Do not start
   large or paid training without explicit authorization.

## 6. Dependencies between workstreams

- Tokenizer identity and checkpoint compatibility must precede trustworthy
  model evaluation and tokenizer status in Studio.
- Long-context token accounting depends on a known active tokenizer and
  checkpoint identity.
- Tenant identity must exist before tenant-scoped persistence, job execution,
  retrieval, or RBAC can be enforced.
- RBAC depends on trusted principals and tenant ownership.
- Production readiness depends on the authentication, authorization, storage,
  and migration decisions above.
- Studio integration follows backend contracts; it must not imply unsupported
  capability.

## 7. Risks and compatibility concerns

- Changing tokenization changes token IDs; it can invalidate existing weights
  even when vocabulary sizes match. Keep historical artifacts immutable.
- Ordinary dense attention is quadratic in sequence length; a context setting
  is not evidence that the full sequence is admitted, processed, or useful.
- Tenant scoping must cover jobs, logs, evaluation history, retrieval documents,
  and artifacts, not just API list routes.
- Existing local SQLite databases have no tenant-aware migration mechanism.
  Migration must preserve local records and must not silently assign them to an
  invented tenant.
- The OpenAI-compatible adapter transmits prompt data only when explicitly
  configured and confirmed. No new external service or paid infrastructure is
  authorized.
- Preserve the dirty worktree. Only files proven to be test-generated may be
  restored or removed.

## 8. Required tests by change

- **Tokenizer:** exact round-trip corpus covering whitespace, empty input,
  punctuation, code, Unicode, emoji, RTL and visible special-token spellings;
  deterministic IDs; vocabulary/special-token checks; serialization; fingerprint
  stability; and incompatible checkpoint rejection.
- **Context:** exact active-tokenizer counts, no silent truncation, resource
  admission failures, processed-token metadata, and progressively larger real
  inference tests. Expensive lengths must be separately marked and run only
  where hardware permits.
- **Tenant/RBAC:** two-tenant route, DB, job, log, retrieval, and artifact
  isolation; forged tenant IDs; denied-by-default permission tests; expiry and
  revocation cases.
- **Production:** unsafe configuration rejection, secret redaction, CORS and
  request-limit checks, readiness dependency tests, and migration/recovery
  tests.
- **Studio:** existing navigation preserved; real backend state; permission-aware
  visibility; errors and unavailable states.
- **Overall:** full `pytest` suite, repository lint/type/build/dependency checks
  when installed/configured, and `git diff --check`.

## 9. Hardware, Git, and environment limitations

- Verified local test runtime: Windows, Python 3.11.9, PyTorch 2.14.1+cpu,
  16 reported logical CPUs, and `torch.cuda.is_available() == False`.
- No GPU benchmark was run. No one-million-token test or full training run was
  run. CPU-only capacity does not support a claim of frontier-scale context or
  training.
- Current branch: `feat/veyra-prime-enterprise-frontier`, at
  `02ee4d088b42a2a0ca4bd697d0e720524f73cc04`, equal to `origin/main` at audit
  time. The branch is one commit ahead of local `master` and contains the
  required security remediation.
- GitHub reports `master` as the repository default branch at audit time;
  `origin/master` points to `6f611a687776e3785fcfa90ec97d7f9d86963f85`.
  `feat/veyra-next-generation-platform` is a separate remote branch; do not
  rename or switch branches without a demonstrated need.
- The worktree contains substantial existing, uncommitted implementation
  changes. No commit, push, pull request, branch rewrite, or default-branch
  modification was made for this audit.
- Prior editor diagnostics used a Python 3.14 environment that could not resolve
  PyTorch; `ruff`, `mypy`, and `ty` were not available in that environment.
  Python 3.11.9 is the observed environment for the passing test suite.

## 10. Verified implementation update

- New tokenizer releases are immutable and fingerprinted. Dataset preparation
  stores tokenizer and manifest fingerprints; training verifies declared
  tokenizer bytes before starting and binds available tokenizer identity into
  new checkpoints. API inference checks checkpoint fingerprints and reports
  legacy path-only pairs as `path_only_unverified`; a checkpoint without any
  tokenizer identity is rejected.
- `scripts/benchmark_context.py` performs actual full-sequence local forward
  passes, validates measured lengths against the checkpoint and a 4096-token
  default safety cap, and reports processed token count, elapsed time, device,
  and CUDA peak memory when available. A real CPU run processed 16/16 tokens
  using the checked-in 128-token checkpoint; the tokenizer identity was
  unverified. This does not establish a million-token context or generation
  quality.
- API authentication now resolves principals from hashed-token configuration
  or the legacy single API key and centrally enforces route permissions.
  Training/evaluation database records are tenant-filtered; historical
  unowned rows are retained as `legacy-unassigned`, and retrieval is stored in
  per-tenant SQLite databases while the former shared database remains
  untouched. Configuring multiple tenants remains rejected until shared
  checkpoints, datasets, and artifacts are isolated. Production startup
  validation rejects weak keys, wildcard CORS/trusted hosts, and invalid
  limits. `scripts/backup_state.py` snapshots/restores run databases with
  integrity checks and no-overwrite restore semantics; it does not back up
  model or dataset files.
- Final complete test suite for this update: **296 passed** on Python 3.11.
  `git diff --check` passes. Ruff is unavailable in the active terminal
  environment; Pylance's selected interpreter cannot resolve PyTorch, while
  the Python 3.11 runtime used for tests can.
- No new model training, hosted/paid compute, commit, push, or default-branch
  change was performed. Shared model-artifact isolation, production operations,
  and a 1M-token measured benchmark remain release blockers.
