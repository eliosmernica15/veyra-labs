# Enterprise and Frontier Initiative: Verified Baseline

## Executive summary

Audit baseline: branch `feat/veyra-prime-enterprise-frontier`, starting at
`02ee4d0`. This checkout has useful foundations: a versioned Transformer
implementation with a legacy checkpoint path, safe checkpoint-loading work,
data provenance checks in training/evaluation, a local FastAPI service, a
Streamlit Studio, and security controls for agent actions. It is not a frontier
model or an enterprise-ready platform. The available weights are a
564,352-parameter smoke-test model. A local legacy training pickle has five
samples, but the pinned private release also contains hash-verified train,
validation, and test splits covering 537 disjoint CPython documentation files.
The raw source and split files are not checked into this checkout. A fresh
rebuild from the pinned upstream archive and tree reproduced the released
splits' document membership and all token tensors exactly; the research
manifest is a source-decision ledger, not the corpus build manifest. The
historical release's exact build-manifest bytes remain unavailable. The
private-release checkpoint now passes its pinned hash and loads as a
60,218,880-parameter model, but its training-manifest and tokenizer hashes are
absent, so independent quality and exact tokenizer lineage remain unverified.
A CPU diagnostic measured validation loss 10.8994 on the pinned 883-sample
split; fixed-prompt generations were incoherent and copied API documentation.

The findings below are based on the tracked source and local artifacts plus
hash-verified files downloaded from the pinned private release, not historical
report claims. No new training run or external compute was started.

## Verified inventory

| Area | Verified today | Not established |
|---|---|---|
| Model | `VeyraPrime` supports RoPE, GQA, RMSNorm, SwiGLU, SDPA, KV caching, streaming, and legacy architecture settings. The hash-verified private checkpoint loads with the modern `veyra-prime-0.2` architecture. | The six checked-in checkpoints use the legacy learned-position/LayerNorm/GELU architecture. The private checkpoint's measured score is diagnostic only; its tokenizer changes ordinary text and its generations are incoherent. |
| Checkpoints | All six checked-in checkpoints load strictly with vocab 155, context 128, and 564,352 unique parameters. `checkpoint_final.pt` records step 35. The private-release checkpoint matches its pinned SHA-256, loads strictly at step 100, and has 60,218,880 parameters, vocab 4096, and context 512. | The private checkpoint state contains no training-manifest hash, tokenizer hash, or training-document hashes, so training lineage and non-overlap with evaluation data cannot be established from it. |
| Tokenizers | `tokenizer.json` has vocab 155 and matches the existing checkpoints. The private-release `tokenizer_veyra004.json` has vocab 4096 and matches the hosted workflow hash pin. Newly trained tokenizers now initialize the full sorted ByteLevel alphabet and pass whitespace/Unicode round-trip tests before and after serialization. | The legacy and pinned 4096-token tokenizers still fail ordinary-text round-tripping; the latter adds a leading space and drops some whitespace. The private checkpoint records no tokenizer hash, and no checkpoint has been trained with the corrected tokenizer. |
| Data | The local legacy training pickle has five samples. New training, evaluation, and instruction datasets use weights-only-compatible `.pt` files. The private-release split files match their hosted hashes. A current rebuild verified the pinned source archive/tree, all 540 document Git blobs, and exact document membership and token-tensor equality for the 429/54/54 split documents. The regenerated build manifest SHA-256 is `3e0865…`; no raw source or split files were added to the checkout. | The release's historical build-manifest bytes (`839031…`) are not available for exact reconstruction; the tracked research manifest is a separate source-decision ledger. No instruction-response data is recorded as acquired. Legacy pickle files are not accepted by general-purpose data loaders. |
| Training/evaluation | Training records provenance and accepts a distinct validation set; evaluation requires manifested held-out data and provenance. The downloaded validation split has 883 samples and 437,989 supervised tokens, matching the hosted verifier's expected counts. The CPU verifier measured loss 10.8994 in 730.3 seconds and confirmed weights were unchanged. The verifier now labels results as diagnostic-only unless checkpoint manifest, tokenizer, and document hashes prove independence. | The private checkpoint has no recorded training-data provenance, so the measured loss is not an independent held-out score. No experiment database or asynchronous job lifecycle is present. |
| API | Local health, status, model-list, generation, streaming, evaluation, source-attributed keyword retrieval, optional explicit inference-backend selection, and SQLite-backed local training-job lifecycle routes exist. Retrieval can be explicitly enabled for legacy generation and returns source metadata. The module entry point defaults to loopback; protected routes use the configured global key. | Rate limiting remains process-local by client IP. Job recovery marks orphaned jobs interrupted but cannot supervise an old child after an API crash; only one API process is supported. There is no tenant isolation, RBAC/SSO, experiment registry, SDK, or billing-grade metering. |
| Studio | Ten top-level sections are present. Model selection, local training-job controls, local document ingestion/review/search, backend identity, opt-in retrieval, and remote data-transfer consent are wired to API responses. Unsupported operations render explicit unavailable states. | This is still a development UI, not a fully implemented model-operations workspace; comparisons, experiment history, durable evaluation workflows, and agent-task operations remain unavailable. |
| Agent security | The security-hardening commit is the branch base; execution uses action-bound external approval. This increment makes mock-only execution the fail-closed default and enforces it in the loop. | OS-level process isolation and multi-tenant identity boundaries are not established by this local application. |
| Build and runtime | The command-line test environment is Python 3.11.9 with PyTorch 2.14.1+cpu; CUDA is unavailable. | The selected VS Code/Pylance interpreter is Python 3.14 and cannot resolve/import PyTorch, so its import diagnostics do not reflect the test interpreter. The repository has `requirements.txt` but no dependency lockfile. |
| CI | A hosted CPU verification workflow pins its Python/PyTorch versions and checks hashes for private-release artifacts before running selected data/training tests. Locally, the checkpoint, tokenizer, and all three dataset split hashes match those pins; the local CPU verifier completed. | The GitHub Actions workflow was not run and does not provide comprehensive API, Studio, agent-security, or static-analysis gates. The local validation score is diagnostic because the checkpoint's training-data provenance is absent. |

## Five largest remaining blockers

| # | Severity | Blocker | Evidence | Confidence |
|---|---|---|---|---|
| 1 | 🔴 CRITICAL | Million-token context is not supported by the model or available compute. | Preserved checkpoints have context 128. A 1M-token FP32 KV cache for the present four-layer/four-KV-head model is about 3.81 GiB before weights, activations, or attention work; full attention compute is quadratic. The API request-body default is 1 MiB and the machine is CPU-only. | 10/10 |
| 2 | 🟠 HIGH | Checkpoint/tokenizer lineage and independent model quality remain unverified. | The private checkpoint and vocab-4096 tokenizer both match their hosted hash pins and agree on vocabulary size, but the checkpoint contains no tokenizer/training-manifest hashes or training-document list. The tokenizer's tested decode changes the input text; the diagnostic loss is 10.8994 and generations copy API documentation, but the score cannot be shown independent of training data. | 10/10 |
| 3 | 🟠 HIGH | The service is a local experimental API, not an enterprise identity or operations plane. | A single global API key and process-local rate limits are the only verified controls; local training jobs persist in SQLite but multi-worker supervision, tenant isolation, RBAC/SSO, SDK, and usage billing are absent. | 9/10 |
| 4 | 🟠 HIGH | Product and capability coverage remains incomplete. | Studio now has ten sections, but several are transparent capability surfaces rather than full operations centers; experiment history, tenant-aware approvals/audit, vector retrieval, reranking, and agent-task APIs are absent. | 9/10 |
| 5 | 🟠 HIGH | Training data remains narrow and lacks instruction-response targets. | The reproducible CPython corpus is technical documentation only; the manifest records no acquired instruction data or independent domains. | 9/10 |

## Corrections made in this increment

- Model generation now rejects prompts or requested output lengths that exceed
  the configured context instead of silently sliding over the beginning of an
  overlong input.
- Completion and chat responses, including the final streaming event, now
  report input and retained-input tokens, the configured limit, truncation status,
  retrieval and memory-compression status, output allowance, remaining context
  budget, and token usage. The legacy generation route applies the same bound.
- Legacy model/system, training-configuration, training-run, and evaluation
  routes now use the shared API-key and rate-limit dependency. Training-run
  status and log endpoints return HTTP 501 until persistent run tracking exists,
  rather than fabricating a status or log entry. The module entry point binds
  to loopback by default, refuses a non-loopback bind without `VEYRA_API_KEY`,
  and protected routes reject non-loopback callers when no key is configured.
- Agent mock-only mode now defaults to true, validates its explicit environment
  override, and is enforced by the execution loop. Real restricted execution
  remains opt-in and still requires the existing action-bound external approval.
- The hosted CPU verifier now requires matching checkpoint/validation manifest
  and tokenizer hashes plus non-overlapping training/validation document hashes
  before labeling an evaluation `independent_held_out`; otherwise it reports
  `diagnostic_only`.
- New tokenizer training now includes the complete sorted ByteLevel alphabet,
  rejects vocabularies too small for byte coverage, and round-trips newline,
  tab, CRLF, and Unicode test text through serialization. The private release
  tokenizer and its pinned hash were not changed.
- The CLI now uses PyTorch's restricted `weights_only` loader for checkpoint
  inspection. A regression test verifies that a checkpoint containing an
  arbitrary pickle reducer cannot execute during inspection. A focused CI
  workflow runs the API-authentication and CLI checkpoint-safety tests.
- Dataset writers now emit `.pt` files and training, evaluation, and instruction
  loaders use `torch.load(weights_only=True)`. Legacy `.pkl` files remain
  untouched; converting one requires an explicit trusted-input opt-in. The
  hosted verifier retains its historical artifact path and checks the pinned
  SHA-256 before deserialization.
- The API now manages bounded local training jobs in SQLite, starts only the
  existing trainer through a fixed Python argv and fixed dataset path, records
  logs/status, and cancels only processes supervised by that API instance.
  Stale jobs are marked interrupted on startup. Remote training remains
  disabled, and multi-worker supervision is unsupported.
- Studio now exposes the requested ten navigation sections. It includes
  working local training-job controls, knowledge document review/search, and
  explicit backend selection with remote-transfer confirmation. Unsupported
  capability sections do not present simulated results.
- Added a local SQLite FTS5 index with provenance-bearing results and
  review-status filtering, plus authenticated document and search routes.
  Opt-in legacy generation can use approved excerpts within the model's real
  context budget and returns their identifiers and hashes as
  `retrieved_unverified`; the v1 streaming API does not include retrieval.
- Added an opt-in OpenAI-compatible inference adapter. Veyra remains the
  default; remote calls require HTTPS and per-request transfer confirmation.
  Streaming, external usage metering, provider validation, and routing are
  unavailable.
- Synthetic data generation in both basic and expanded preparation paths now
  requires explicit smoke-test opt-in and is marked in dataset metadata. The
  expanded smoke-test encoder now uses stable SHA-256 token IDs instead of
  process-randomized Python hashes and constructs causal response-only targets
  with EOS supervision and ignored padding.

These changes improve safety and observability but do not increase model
capacity, create training data, validate model quality, or provide enterprise
identity/tenancy.

## Validation and constraints

- Before this increment, the recorded baseline was 196 passing tests, including
  108 security-focused tests.
- The prior model/API/agent-safety increment passed **128 focused tests** and
  **203 tests** in the complete suite.
- The API-authentication, evaluation-lineage, CLI checkpoint-safety, synthetic
  opt-in, deterministic encoding, response-target alignment, and persistent
  evaluation-history tests passed; the complete suite passes: **271 passed**
  after adding the local job, retrieval, optional-backend, and Studio regressions.
- Evaluation-lineage tests cover missing provenance, disjoint documents,
  overlap, and tokenizer mismatch.
- All six checkpoint files were loaded through the current strict loader and
  independently counted at 564,352 parameters each.
- Both tokenizer files were loaded and round-trip checked; neither reproduced
  the sample text exactly.
- The private-release tokenizer, train, validation, and test artifacts match
  their hosted SHA-256 pins. Their loaded split metadata reports 537 unique
  document hashes with no train/validation/test overlap and the expected
  sample and supervised-token counts.
- On 2026-12-05, the pinned CPython archive and recursive Git tree were
  re-fetched and hash-verified. The collector verified all 540 source
  documents against upstream Git blob hashes and generated a current build
  manifest (`3e08655b…`) with per-document file SHA-256 values. Rebuilding the
  splits with the pinned tokenizer, seed, and context produced the same
  document membership and every input/target tensor as the private-release
  train, validation, and test artifacts.
- The private release records historical build-manifest hash `839031…`; its
  original manifest bytes are not available for exact reconstruction. The
  tracked `source_research_manifest.json` is a source-decision ledger, not the
  per-document build manifest, so comparing their file hashes is not a
  build-lineage check. The new build manifest and exact split reproduction
  provide source and data lineage for the recreated corpus, but do not add
  missing training lineage to the checkpoint.
- The private-release checkpoint now matches its hosted SHA-256 pin and
  published 722,729,765-byte size. It loads strictly as a 60,218,880-parameter
  `veyra-prime-0.2` model at step 100, with vocab 4096 and context 512.
- The checkpoint state has no `dataset_manifest_sha256`, `tokenizer_sha256`,
  or `training_document_hashes` values. Its hash and shape are verified, but
  the checkpoint's training-data lineage is not.
- The hash-verified vocab-4096 tokenizer does not exactly round-trip the test
  sample: decoding adds a leading space and removes the newline.
- The pinned CPU diagnostic processed 883 validation samples and 437,989
  supervised tokens in 730.3 seconds on two CPU threads. It measured loss
  10.8994 (perplexity approximately 54,144) and produced incoherent fixed-prompt
  outputs containing fragments of API documentation. This score is not
  independent because checkpoint training lineage is absent; the loss is also
  above the 8.3178 nats/token uniform-vocabulary baseline.
- The diagnostic run's model-state hash matched before and after validation.
- The generated current-date build manifest hashes to
  `3e08655bd4ae21ff08a08c9fc13173578fb2f353088c6f6271dec63990dcf240`.
  The historical private-release build-manifest hash is
  `8390315916807c40c81a4c50662ea4465b5ece948594cd2a946dc810640d422a`;
  exact historical manifest bytes are not available. The tracked research
  ledger is not the build manifest, and the recreated corpus matches all
  released split document hashes and token tensors.
- The one-million-token KV-cache number is a calculation from the model's
  tensor dimensions and FP32 element size, not an allocation or performance
  benchmark. No one-million-token evaluation, frontier-quality claim, or
  pretraining run has been performed.

## Next justified priorities

1. Resolve the tokenizer round-trip defect and produce a checkpoint with
   matching tokenizer, manifest, and training-document hashes before claiming
   independent quality or starting further tuning.
2. Design and benchmark a separate long-context architecture/profile; do not
   raise the context setting as a substitute for an attention, memory, and
   evaluation plan.
3. Persistent local training-job and evaluation history are implemented.
   Add authorization, tenant isolation, and deployment controls before remote
   use; the current local API is not a shared multi-user service.
4. Reconcile historical registry and report entries with artifacts actually
   present; extend Studio only when the corresponding backend operation is
   real and testable.
5. Add independently licensed domains and instruction-response targets with
   complete source provenance; do not claim general assistant quality from
   this technical-document corpus.
