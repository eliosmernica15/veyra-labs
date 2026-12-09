# PR #7 Reconciliation — deliberate, not automatic

PR #7 (`arena/b3ed8339-veyra-labs`, ASCEND-0→4 + Genesis) is **OPEN and CONFLICTING**
against `main`, overlapping this lineage on ~224 files including security-sensitive ones
(`agent/core/approval_system.py`, `loop.py`, `terminal_security.py`, `workspace_sandbox.py`,
`services/api/main.py`, `ml/models/transformer.py`, tests). Its own body states it must not be
auto-merged. This session therefore does **not** merge it, force anything, or rewrite history.
Instead, PR #7's verified-good ideas were inspected on the branch and **ported as fresh,
tested implementations** into this branch, while master's PR #6 security hardening stays intact:

| PR #7 element (inspected on branch) | Disposition in ASCEND-5 |
|---|---|
| Stale-bytecode debugger defect (same-second .pyc reuse scoring correct fixes as failing) | **Ported**: `CodeEngine.reproduction_first_debug` disables bytecode + fresh temp dirs; regression-tested |
| Scaling laws + hardware feasibility tiers (ASCEND-2) | **Ported**: `ml/scaling/` (stdlib power-law fit, Tier A measured / B-C documented-only) |
| Corpus dedup/quality/mixture entropy (ASCEND-3.1/3.2) | **Ported/extended**: `ml/data/quality.py` (real entropy-adjacent gates, contamination, license matrix) + existing licensed-corpus pipeline kept |
| Tokenizer research discipline (byte-exact round-trip or reject) | **Ported as policy**: exact round-trip in evaluation; small-vocab honesty (no claiming 32K vocabularies from tiny corpora) |
| Native vs system-amplified benchmark separation (ASCEND-1) | **Ported strictly**: `ml/evaluation/benchmarks.py` channels never blended |
| Simulated metrics (fixed 0.95 round-trip, hardcoded 0.787 quality) | **Rejected**: this branch's principle is measured-or-unavailable everywhere |
| 3D React Studio (`apps/studio-3d`) | **Deferred**: would need the merge; Streamlit Studio expanded instead (18 real sections) |
| Veyra-005/006/007/008 checkpoint metadata dirs | **Not imported**: weights live on that branch only; registry records the lineage gap (see ASCEND5_PHASE0_AUDIT) |
| GRPO/DPO/LoRA training modules | **Reimplemented natively** for current architectures (`ml/training/{lora,dpo,grpo}.py`), tested |

**Remaining for a human-reviewed merge of #7:** React Studio, Genesis checkpoint artifacts,
conflict resolution in agent/security files with dual review, and re-running both suites after.
Nothing on PR #7 was deleted or overwritten by this work.
