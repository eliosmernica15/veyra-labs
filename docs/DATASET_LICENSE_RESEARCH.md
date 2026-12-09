# Dataset & License Research (ASCEND-5 §6, plan-2 §4/§5)

No dataset was downloaded this session (sandbox network reaches only GitHub/PyPI/npm; Hugging Face
is unreachable, and plan rules forbid bypassing access controls). What shipped instead is the
**gate machinery** every future acquisition must pass, plus a traceable manifest
(`docs/research_manifest.json`).

## Gates shipped
- Existing licensed-corpus pipeline preserved (`ml/data/prepare_licensed_corpus.py`): human
  `rights_verified`, SHA-256 + git-blob pinning, exact/near dedup, document-level splits.
- New: `ml/data/quality.py` — language identification (incl. Albanian heuristics),
  8-gram contamination check vs evaluation sets (gate fails on any overlap),
  license-compatibility matrix (permissive vs NC/restrictive vs conditional vs unclassified).
- Distillation gate: `TeacherRecord.rights_verified` must be human-set before any teacher
  output enters training (`ml/distillation`).

## Candidate datasets (as published; verify live before use — full URLs in research_manifest.json)
| Dataset | Intended use | Published license | Caveat |
|---|---|---|---|
| nvidia/OpenCodeInstruct | code SFT | CC BY 4.0 | audit upstream problem rights |
| SWE-bench/SWE-smith | repo repair SFT | MIT | per-sample upstream code licenses vary — inspect |
| bigcode/the-stack-v2 | code pretraining | gated/agreement-based | do **not** assume bulk rights |
| nvidia/OpenMathInstruct-2 | math SFT | CC BY 4.0 | audit upstream sources |
| project-numina/NuminaMath-CoT | math reasoning | Apache-2.0 | mixed upstream (exams/forums/generated) |
| Team-ACE/ToolACE | tool-use SFT | Apache-2.0 | verify version |
| argilla/apigen-function-calling | tool-use SFT | verify current terms | — |
| AgentGym/AgentGym-RL-Data-ID | agent RL research | **CC BY-NC 4.0** | excluded from commercial-intended artifacts |
| HuggingFaceFW/fineweb-edu | continued pretraining | verify subsets | sample-level provenance required |

Free ≠ open ≠ commercial ≠ distillation-permitted: each acquisition needs the registry-style
rights record (publisher, revision, license URL, attribution, redistribution, derivative terms)
before download approval. Training/eval leakage is prevented by document-level disjoint splits
(existing pipeline) + the new 8-gram contamination gate.
