# Veyra Prime — ASCEND-6 implementation and evidence

**Date:** 2026-12-09 UTC · **Branch:** `arena/31d0bef4-veyra-labs` · **Cost:** $0 paid services ·
**Invariant:** `AGENT_AUTONOMOUS_EXECUTION = False`.

## Executive status

This phase strengthens the existing Veyra-native/tool platform; it does **not**
complete the frontier-model mission. No third-party foundation, coding, ASR,
image, video or 3D model was downloaded, loaded or capability-tested. The local
Hugging Face loader is an **untested integration path**, not an operational
foundation model. No real CadQuery STEP file was produced. There is no credible
frontier-parity or production-readiness claim.

| Area | Implemented and observed | Remaining boundary |
|---|---|---|
| Foundation | Local-only safetensors loader with tokenizer templates, artifact hashes, no remote code, and conservative memory preflight. Router requires recorded rights/hardware approvals, a pinned revision, complete manifest, declared capability and artifact-bound held-out score before choosing a loaded third-party backend. Mocked loader/selection tests pass. | No real external checkpoint or tokenizer tested. Harmony, Qwen4 custom tokenization, model-specific multimodal classes and quantized runtimes are not validated. Self-reported registry evidence is not a legal or cryptographic attestation. |
| Math and science | Bounded AST arithmetic preserves exact rational answers, bounded rational matrix elimination, and SymPy AST construction in a timed isolated worker; numerical methods, unit conversion, inequalities and explicit formal-checker availability. | Floating-point work, CAS output, numerical estimates and a single inequality sample are not formal proofs. CAS requires isolation and SymPy in the isolated runtime. |
| Code and agent | Linux namespace sandbox, action-bound one-use approvals, dependency-aware orchestration, opt-in immutable JSON checkpoints and explicit resume. | Namespaces are defense in depth, not a secure multi-tenant boundary. Human identity and checkpoint authenticity are not cryptographically established. Orchestrator does not autonomously execute approved side effects. |
| Spatial/CAD | Deterministic primitives, geometry operations, validation, OBJ/STL/PLY/glTF/GLB/3MF, bounded independent checks on returned triangles, offline interactive Three.js Studio viewer, parametric CadQuery script and analytic primitive volumes. | Not a 3D foundation model or manufacturing certification. Self-intersections, per-component orientation, wall thickness and tolerance are not checked. CadQuery unavailable, so STEP remains pending. |
| Memory | Explicit consent for API user-scope writes, scoped search, audited deletion/restoration and optional lazy expiry. | Logical deletion/expiry are **not secure erasure**. Secret filtering is heuristic; caller-supplied owner IDs and one shared optional API key are **not tenant authorization**. |

## Repository and research reconciliation

PR #7 was still open and conflicting at the last check. It was not merged. PR
#8 carries the ASCEND-5 work and is the intended update target; no PR is merged
by this phase. The claimed ASCEND-4 commit `a9fe6d1` remains absent in the
available history. Existing checkpoints, datasets and prior experiment reports
were preserved. New checkpoint artifacts are covered by ignore rules, but six legacy root checkpoints were already tracked in the base commit and remain tracked; ignore rules do not untrack them.

A dated source-by-source research record with exact URLs and explicit unpinned
revisions is in [`ASCEND6_RESEARCH_MANIFEST.json`](ASCEND6_RESEARCH_MANIFEST.json).
Highlights, all **publisher claims**, not Veyra evaluations:

- Qwen4's 3B active parameters do not represent its approximately 57B stored
  parameters; two different Q4_K_M artifacts are listed at 32.9 GB and 37.31 GB.
- DeepSeek Flash and Flash-1017 are distinct cards. The former describes a
  552B backbone plus 196B Engram; the latter's Hub page displays 763B. They
  are not local-download candidates on this machine.
- Gemma 4's card and linked publisher license list Apache-2.0; other Gemma
  generations must be reviewed separately. Rights approval for deployment is
  still pending.
- Qwen3-ASR-0.6B-hf is a research candidate, not a working integration;
  TRELLIS.2, FLUX.2-klein-4B and Wan2.2 TI2V-5B require GPUs absent here.
  TRELLIS.2's DINOv3 encoder has separately gated terms.
- The development environment initially reported 2 CPU threads, 4,131,278,848
  bytes RAM, no detected GPU and about 8.3 GB free disk. Hugging Face downloads
  were not reachable from the shell. No model/dataset download was attempted.
  Free-disk and available-RAM numbers change as local test tools run.

The registry contains 23 records (16 third-party under review, seven native).
A registry `loaded` status is a historical lifecycle entry, **not** evidence
that a backend is loaded in the current process. Seeding is non-destructive:
existing records, lifecycle, hashes and evaluations are not overwritten.
Refreshing metadata or hashes requires an explicit reviewed registry update.

Repository visibility matters: on 2026-12-09 the repository was public, and
an existing published prerelease contained a checkpoint and processed
train/validation/test files. Those assets predate this work and were neither
uploaded, downloaded nor removed during this review. Their visibility and
sensitivity should be reviewed by the repository owner; a public prerelease
is not private storage. Normal PR CI no longer downloads those large assets;
that download now requires an explicit workflow dispatch.

## Experimental Claude Desktop gateway

A separate loopback, Bearer-authenticated native Veyra Messages gateway is in
[`integrations/claude_desktop/`](../integrations/claude_desktop/README.md).
It loads actual local weights, streams generated tokens, verifies tokenizer
compatibility where hashes exist, and rejects tool use and other unsupported
features. Local TCP and Anthropic SDK 0.125.0 tests passed with the V2 smoke
checkpoint; the sample output was repetitive, not a quality success.
Anthropic requires tool use for Desktop gateways. Claude Desktop was not
available here; discovery in Desktop, Test connection, Chat, Cowork and Code
are **not verified** and may fail. The gateway never invokes the agent or
approves/executes a tool. Windows startup and exact experimental settings are
in its README.

## Verified results

A reproducible machine-readable local run is in
[`ASCEND6_VERIFICATION_RESULTS.json`](ASCEND6_VERIFICATION_RESULTS.json).

- Full local suite: **300 passed, 0 failed in 20.08 seconds**, including 41
  gateway tests with the optional Anthropic SDK and both locally available
  checkpoints (re-run commands below). On systems without those optional
  weights/SDK or unprivileged namespaces, applicable tests skip and isolation
  fails closed. The gateway tests also passed with tokenizers 0.22.0, the
  minimum supported decoder version.
- Seeded tool-assisted math: **20/20**. Reference coding harness: **5/5**;
  these are hand-written reference solutions, **not** model-generated code.
  Bounded matrix rank/determinant was additionally compared against SymPy on
  **432 seeded integer matrices** (sizes 1×1 through 6×6); this validates that
  sample, not all numerical behavior. Exact calculator answers retain large
  integers/decimal fractions; their separate numeric field can be rounded.
  The earlier native repeated arithmetic smoke had 0.0 exact correctness,
  1.0 consistency and 1.0 invalid-output rate; it is not mixed with tool results.
- Earlier VeyraPrimeV2 smoke training: 30 steps, 733,952 parameters, validation
  loss 4.3605 / perplexity 78.30 on 21 samples; checkpoint SHA-256
  `be95ffdbaa3f03fc2bf88c438e33048326b5a6682159fc3d1e7c768a7be7faf2`.
  This tests the pipeline, not coherent generation or an improvement claim.
- Local namespace adversarial probes hid the host workspace and environment
  secret, rejected `/usr` writes and nested namespace creation, blocked an
  outbound connection, bounded output and terminated a detached process tree
  on timeout. This is limited testing, **not** a security audit.
- Cube size 2 has signed volume 8 and 12 triangles. PLY, welded GLB and 3MF
  reimports passed the built-in basic checks. Khronos `gltf-validator`
  2.0.0-dev.3.10 reported **0 errors, 0 warnings, 0 infos, 0 hints** for both
  glTF and GLB cube files. `lib3mf` 2.5.0 read the 3MF with **0 warnings**,
  one 8-vertex/12-triangle mesh and `IsManifoldAndOriented=True`. `trimesh`
  4.12.2 measured PLY volume 8 and watertightness. GLB has split flat-normal
  vertices and is not watertight as imported by default; after merging those
  vertices it measured volume 8 and watertightness. Welding may merge
  intentional seams. These checks cover a cube, not all possible meshes.
  The reproducible, independently generated result is in
  [`ASCEND6_MESH_VALIDATION.json`](ASCEND6_MESH_VALIDATION.json). An initial
  scripted rerun failed because the lib3mf wrapper appended a second shared
  library extension; switching to the package's `get_wrapper()` fixed it.
- In an earlier local headless Chromium 141 / software WebGL run, Studio's
  viewer rendered a canvas, wireframe/reset controls responded, the downloaded
  GLB had a valid `glTF` header, CAD showed a pending STEP notice, and the
  propose → human-click approve → consume demonstration succeeded without a
  file/terminal side effect. After eight rapid mesh-generation interactions,
  no API rate-limit errors or browser page errors were observed. Status
  panels now use a short per-session cache and can be manually refreshed.
  After trimming five trailing-whitespace-only shader lines in the bundle, a
  separate local Chromium test of the embedded cube viewer again confirmed a
  canvas, wireframe/reset controls, and no page errors; the full Studio flow
  was not repeated after that whitespace-only change.
- CAD example 3×2×1 mm returns analytic volume **6 mm³** with
  `step_exported=false` when CadQuery is unavailable. RK4 example `y'=y`,
  `y(0)=1`, `x=1`, 200 steps returned approximately 2.718281828234404 and
  a step-doubling estimate around 2.23e-10; this is not a rigorous error bound.

## Security and operational limitations

- The sandbox uses Linux user/mount/PID/network namespaces, a bounded tmpfs,
  read-only `/usr`, capability dropping, process/file/resource limits and a
  parent wall timeout. It returns unavailable rather than running unisolated
  when setup fails. It still shares the host kernel and exposes read-only
  `/usr`; deploy stronger isolation and authentication for hostile users.
  Code tests use an appended completion marker to detect simple early exits;
  adversarial code can still manipulate its own test harness.
- Symbolic inputs are translated through a bounded AST allowlist; no user
  expression is passed to SymPy's Python-evaluating string parser. CAS work is
  limited by the same sandbox and an eight-second wall timeout. The calculator
  does not label unsupported floating-point cross-checks as independently
  verified. Matrix rank/determinant use bounded rational elimination rather
  than host-side SymPy on arbitrary-size inputs.
- The API binds localhost by default. `VEYRA_API_KEY` protects sensitive routes
  **only when configured**; a shared key, in-memory per-process rate limit,
  Content-Length-based request cap and caller-provided owner identifiers do
  not constitute production authentication, tenant isolation, TLS or a robust
  distributed abuse-control system. Run only in a trusted local environment.
- CLI inspection and checkpoint comparison use weights-only loading; tests
  reject a malicious pickle. This is not a blanket guarantee for arbitrary
  untrusted datasets or checkpoints.
- Approval receipts are in-memory, action-bound and single-use. A human click
  and principal string are not cryptographic identity verification; Studio's
  approval UI is a demonstration and does not invoke file or terminal actions.
- Plan checkpoints are opt-in, contain task inputs/results, reject some
  apparent secrets, and use a checksum for accidental corruption only. They
  are not authenticated, encrypted, or secure backups. Resume requires an
  explicit request; verification and approval steps are re-run/re-requested,
  and memory reads are re-queried for the selected caller-supplied owner.
  Implicit chat/plan memory searches are restricted to the `user` scope.

## Reproduce and operate locally

```bash
# Install the repository's Python requirements in an appropriate local environment.
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  TOKENIZERS_PARALLELISM=false python3 -m pytest -q
python3 scripts/ascend6_verify.py              # ignored runs/ascend6_verification.json
python3 -m uvicorn services.api.main:app --host 127.0.0.1 --port 8000
# In another shell, with the same VEYRA_API_KEY if one was configured:
VEYRA_BACKEND_URL=http://127.0.0.1:8000 streamlit run apps/studio/app.py
```

Independent cube validation can be reproduced with optional tools (the code
requires the Python dependencies above and Node/npm):

```bash
python -m pip install --target .cache/ascend6-validator --no-deps lib3mf==2.5.0 trimesh==4.12.2
npm install --prefix .cache/ascend6-validator-node --no-save --no-audit --no-fund gltf-validator@2.0.0-dev.3.10
PYTHONPATH="$PWD/.cache/ascend6-validator${PYTHONPATH:+:$PYTHONPATH}" \
  NODE_PATH="$PWD/.cache/ascend6-validator-node/node_modules" \
  python scripts/ascend6_validate_mesh.py
# writes only .cache/ascend6-mesh-validation/ and runs/ascend6_mesh_validation.json
```

A missing or failed validator is recorded as unavailable and makes the
verification command return nonzero. Three.js bundle reproduction and license
are in `apps/studio/vendor/README.md`. The independent validators and
headless-browser tools were installed only in excluded `.cache` for local checks.
The PR #8 hosted CPU run at commit `0409467` failed during the Stage B/C
regression step with exit code 2. The subsequent run at `dbb8e3a` failed in
ASCEND-6 regressions. The detailed log host was unreachable from this sandbox,
so the causes were not established from those runs. The workflow now reports
sanitized failing test names as annotations without exposing test output.
The later [hosted run 48224934940](https://github.com/eliosmernica15/veyra-labs/actions/runs/48224934940)
at commit `c658d97225449cd69935e70a4b20e9ae03d7d23b` passed with namespace
isolation required: ASCEND-6 had 108 passed and one skipped, and Stage B/C had
69 passed and one skipped. These results apply to that commit and runner, not
to every environment. Locally, isolation-dependent tests can skip if kernel
namespaces or isolated SymPy are unavailable. GitHub reports the repository is
public; its published billing
policy states standard GitHub-hosted runners are free for public repositories:
https://docs.github.com/en/billing/concepts/product-billing/github-actions.
No larger runner or paid service was selected.

## Next justified work

On a machine with sufficient resources and permitted access, review the exact
model and dataset terms, pin revisions and hashes, preflight hardware, load a
real compatible foundation and tokenizer, and run held-out native benchmarks
before promotion. Separately test a real isolated CadQuery STEP round trip and
independent manufacturing checks. Establish authenticated per-tenant access,
stronger execution isolation, request-stream size limits and external security
review before any shared deployment. No paid infrastructure should be used
without explicit authorization.

## Retrieval follow-up: attributed source spans

The lexical retrieval path now assigns separate, reproducible IDs to chunks,
including when a parent ID is supplied. Search results expose the original
source SHA-256 and end-exclusive Unicode-codepoint offsets, so a caller holding
that exact source can independently recover the cited chunk. The result's
`sha256` still hashes the complete chunk; `text_truncated` indicates whether
only its first 800 characters are returned. Identical re-ingestion is deduplicated,
while a changed source produces distinct revision-bound chunk IDs. API ingestion
and query lengths and result counts are bounded per request. A failed embedding
callback does not add the affected document to the index.

This remains an in-memory, shared lexical index: it is not a semantic-model
benchmark, authenticated multi-tenant storage, persistent citation archive,
or protection from prompt injection. A source hash and offsets permit checking
against the original, but do not prove a source is truthful, independently
available, or trusted. The per-request limits are not a total corpus quota.
Local verification of this follow-up (Python 3.11, CPU, tokenizers 0.23.3):
329 tests passed and two skipped (the optional V2 smoke checkpoint was absent,
and isolated SymPy was unavailable). The previously reported hosted run applies
to its pinned earlier commit; it is not evidence that this follow-up passed CI.
