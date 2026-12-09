# Master completion directive — traceability and evidence

Audit: 2026-12-09 UTC; branch `arena/31d0bef4-veyra-labs`, starting commit
`ead8d1b376df127d71ffbdfe605ee5c7cd217ce7`. PR #8 was open and mergeable;
[hosted run 48344115106](https://github.com/eliosmernica15/veyra-labs/actions/runs/48344115106)
passed on that exact head (manual release download and validation steps skipped).
Detailed hosted log retrieval returned EOF; GitHub job/step conclusion metadata
was accessible. PR #7 remains separate and was not merged or modified.
Repository is public; release asset filenames and sizes were inspected, not
contents. Publication of sensitive material cannot be ruled out by that check.
Two existing local changes in `agent/logs/audit_crypto.jsonl` and
`runs/evaluation_result.json` were preserved, not included in this work.

The local sandbox had 2 available CPU threads, 3.8 GiB total RAM, ~3.5 GiB
available RAM, ~11 GiB free disk after dependencies, and no detected GPU.
These are **not** the user's machine specifications. No paid resources used.
`AGENT_AUTONOMOUS_EXECUTION=False` remains unchanged. Studio/API preview ports
8000 and 8501 were not listening during this increment.

## Requirement matrix

Labels apply to the specific scope described, not the complete platform.

| Requirement | Classification | Implementation/evidence and limits |
|---|---|---|
| Repository, checkpoint, tokenizer audit | PARTIAL | See `ASCEND5_PHASE0_AUDIT.md`, `ASCEND6_FINAL_REPORT.md`, `PR7_RECONCILIATION.md`; six historical tracked root checkpoints preserved. The 155-token tokenizer SHA-256 is `c6a6bef165cf2d68eb76787acfc564ddef7a1b44011d32718089baa5112800b8`; 4096-token Veyra-004 tokenizer is incompatible with the small 155-token checkpoints. No exhaustive secret or release-content audit. |
| Genuine third-party foundation + quality | BLOCKED | Direct Hugging Face weight download is blocked in sandbox (TLS connection failed). No real external weights acquired or evaluated. Offline safetensors loader supports local chat templates and multi-turn input; actual library integration exercised only with random test-only weights, not quality. No GGUF, streaming, stop-sequence or tool-call verification. |
| Acquisition, rights and lifecycle | PARTIAL | Local loader hashes files and checks supplied hashes, no remote code, and no silent substitution. No full acquisition manager, cancellation, complete authenticated manifest, or verified rights workflow. The optional setup procedure below is explicitly user initiated. |
| Hardware inspection | PARTIAL | `ml/hardware/inspector.py` detects host and cgroup memory, CPU, disk, CUDA/NVIDIA where available; Windows available RAM fallback added and mock-tested. Runtime/peak/KV memory estimates remain approximations; not tested on actual Windows or non-NVIDIA GPUs. |
| Coding specialist and model-generated benchmarks | BLOCKED | Controlled code analysis/execution and reference-case tests exist. No real coding model or held-out generated-code scores; no unrestricted host execution. |
| Router and independent verification | PARTIAL | `ml/model_router` applies evidence gates, supports deterministic math/retrieval and native fallback. General and coding routes can select an already-loaded, approved and measured foundation; coding selection and failure gates have only fake-backend tests, and generated code remains unverified. No genuine foundation selection, multi-model inference comparison or independently measured general confidence. |
| Math and science | PARTIAL | Exact arithmetic and bounded science algorithms tested; symbolic path fails closed without an isolated SymPy runtime. Numerical results are not formal proofs; wide domain coverage is not established. |
| Persistent retrieval, citations, embeddings | PARTIAL | BM25/TF-IDF in-memory retrieval and stable source hash/Unicode offsets tested. No persistent document index, actual embedding model, vector search, or authenticated tenant isolation. Retrieved data remains untrusted. |
| Authenticated tenants and memory | NOT IMPLEMENTED | SQLite scope/owner filtering and deletion exist, but owner is caller supplied, not authenticated; shared API key is not a tenant identity. No secure erasure claim; SQLite deletes are logical tombstones. Not for multi-tenant use. |
| Agent approvals and isolation | PARTIAL | Linux namespace sandbox and fail-closed tests, action-bound single-use approvals, checkpoints; hosted isolation exercised at earlier head. Human principal is not independently authenticated; namespaces share host kernel; side-effect autonomy remains disabled. No production boundary claimed. |
| Multimodal, image, audio, speech, video, robotics | BLOCKED | Metadata inspectors/catalogs are not real specialist inference. No relevant real weights, modality-specific evaluation, or robotics actuation. |
| 3D and CAD | PARTIAL | Deterministic primitives and export validation for a cube; no general 3D model, manufacturing certification, or real STEP round-trip on this host. CadQuery 2.6.1 was installed in the local venv but its import failed because `libGL.so.1` was unavailable. The existing CAD service also requires CadQuery inside its isolated runtime; no host-code-execution fallback was enabled. |
| Datasets, training, evaluation | PARTIAL | Provenance and contamination/rights gates and small native smoke work exist; no claimed held-out capability improvement. No new external datasets or fine-tuning this increment. Publisher model scores are not Veyra measurements. |
| API, CLI and Studio | PARTIAL | Existing local API and Streamlit UI work for some operations; not complete or production multi-tenant. Gateway implements text subset, not verified Claude Desktop tool compatibility. |
| Quality/CI | PARTIAL | Local Python 3.11 suite: 336 passed, 2 skipped (absent optional V2 checkpoint and unavailable isolated SymPy), including a real transformers runtime with randomly initialized synthetic weights. Prior head passed hosted jobs listed above; new code requires its own hosted CI. Windows and real downloaded model inference are not tested. |

## Candidate and resource facts (publisher sources, not Veyra evaluation)

[Qwen3-0.6B official card](https://huggingface.co/Qwen/Qwen3-0.6B) reports
0.6B-class weights, 28 layers, 8 KV heads, 128 head dimensions and 32,768
context; [published manifest](https://huggingface.co/api/models/Qwen/Qwen3-0.6B?blobs=true)
recorded revision `c1899de289a04d12100db370d81485cdf75e47ca`, a
1,503,300,328-byte BF16 safetensors weight, SHA-256
`f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`, and
tokenizer SHA-256 `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4`.
The card lists Apache-2.0; [license](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/LICENSE)
requires human review for the intended use and redistribution. These values are
publisher metadata, not locally verified artifacts. Approximate FP16 KV cache
at 4,096 tokens: 28 × 8 × 128 × 2 (K,V) × 2 bytes × 4,096 = 469,762,048 bytes,
excluding activations, runtime, tokenizer and temporary allocation. At 32,768
it is ~3.76 GB alone. CPU BF16 support and allocation peaks vary. Disk size is
not a memory guarantee. A safer user-side test requires ample spare RAM and disk;
stop if unavailable rather than attempting to bypass a preflight.

[Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) upstream manifest lists
revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` and two weight shards
of 3,441,185,608 and 622,329,984 bytes; weights alone exceed this sandbox's
available RAM, before runtime/KV. [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
and [Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct)
report 4B and 3.8B parameters respectively and are larger still in unquantized
form. Their published benchmark tables are not Veyra's independent results.
No arbitrary GGUF support or community-quantization license compatibility is
implied. Existing `FOUNDATION_MODEL_COMPARISON.md` and
`ASCEND6_RESEARCH_MANIFEST.json` contain further research-only candidates.

## Optional Windows user-side local smoke (not run here)

Prerequisites: Git, Python 3.11, internet access to the official publisher, a
trusted local machine, reviewed [upstream license](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/LICENSE),
and ample free disk and RAM. The model download is ~1.5 GB plus metadata and
cache; reserve at least 5 GB disk and 6 GB available RAM as a cautious starting
point, not a guarantee. Review publisher model card, costs and access terms
before proceeding. No paid API or login is required by this public model as
published, but network access and terms can change. These commands are not a
supported authenticated multi-user deployment and do not run generated code.
Run in PowerShell from the repository root after reviewing the commands:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install "transformers==4.57.6" "accelerate>=1,<2" safetensors "huggingface_hub[cli]>=0.34,<1"
python -c "import json; from ml.hardware.inspector import detect_hardware; print(json.dumps(detect_hardware(), indent=2))"
# Review hardware and license first. This explicit command downloads artifacts;
# choose a private location outside the repository and never commit model weights.
$ModelDir = Join-Path $env:USERPROFILE 'veyra-models\qwen3-0.6b-c1899de'
hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca --local-dir $ModelDir
python -m scripts.qwen3_local_smoke $ModelDir --rights-reviewed
```

The final command compares the upstream published weight and tokenizer hashes,
hashes all local files, disables remote code and downloads, uses the model's chat
template, and prints outputs and latency for manual inspection. The claimed
revision of a local directory is supplied by the caller, not independently
proven; non-LFS config/template files are reported but not authenticated against
upstream. Do not treat a successful command as a rights approval, benchmark,
security certification, or guarantee of coherent output. Process memory and
streaming remain unmeasured. Manually evaluate outputs and preserve the printed
manifest privately if desired. No real-weight run or Windows run was performed
in the development sandbox.

## ASCEND-7 reconciliation

Master `484d88eeb465eff26333eda4258478e7b241fe00` and PR head
`ab0510b16f1b3c19bc2bf25ad2a96fadad214016` diverged from `6f611a6`.
Reconciliation preserves the master Veyra-005 code and ASCEND-5/6 safeguards;
see `docs/VEYRA005_ARCHITECTURE.md` for tested boundaries. The 30-row source
seed and its processed outputs retain unverified authorship/rights claims:
`example.org` is not an upstream source. No full training run or real external
model inference has been performed. `ml/evaluation/chat_checks.py` contains
public development probes, not independently held-out benchmark evidence; a
heuristic pass cannot promote a model. Tiny random Qwen3 weights exercise the
real Transformers architecture only, not pretrained model capability. Full
training/recovery semantics, exact historical model inventory, production
security and real-weight verification remain incomplete.

The public repository's release titled “Private training artifacts” is a public
pre-release, not private access control. Its listed assets include a 722,729,765
byte checkpoint and CPython processed train/validation/test files. Asset names
and sizes were inspected via GitHub metadata only; contents, consent, full
history, secret exposure and redistribution rights were not exhaustively
reviewed. The owner should independently audit them before further reuse or
redistribution. No release assets or visibility settings were modified. Six
historical root checkpoint files are tracked despite current ignore patterns;
they remain intact. Veyra-005 source fixture SHA-256:
`c4b65a92e7e0da0d2848e8b3c5a9aac5f79f0999e705bef74d5db2c57f54a407`.

Local verification after reconciliation: **351 passed, 2 skipped** (missing
optional V2 checkpoint and unavailable isolated SymPy); isolation-required
security subset **26 passed**. Targeted serious-error lint and Studio Python
syntax checks passed. The current commit SHA is available with
`git rev-parse HEAD`; hosted verification must be checked for that exact SHA.
Real Qwen model artifacts were not downloaded; the documented upstream hashes
are metadata, not hashes measured from local weights. No real generated output
or coding benchmark is available. The synthetic architecture test uses random
Qwen3 weights and an invented test tokenizer/template only.

### Subsequent master movement and provenance correction

Hosted verification [run 48367940787](https://github.com/eliosmernica15/veyra-labs/actions/runs/48367940787)
completed successfully for merge commit `a049e21843b208516d25d34b00de19d094ab82af`.
Master subsequently advanced to `38936f41f5fb7c734f76d6fc9c141c973ca4fa2b`;
a trial merge produced 20 conflicting files and was aborted to avoid integrating
unreviewed security-sensitive code. The latest master still needs a deliberate
reconciliation; the successful prior CI is not proof for that newer tree.

Instruction training now rejects absent or malformed source digests, missing or
malformed source metadata and reserved example domains unless explicitly in
non-promotable smoke mode. This validates the shape of a caller's attestation;
it does not authenticate the attestor, verify authorship or independently hash
the original input. Processed dataset `.pkl` files use Python pickle and must
be trusted **before** loading: provenance checks occur after deserialization and
cannot make untrusted pickle safe. Independent review and a safe data format
remain necessary.
