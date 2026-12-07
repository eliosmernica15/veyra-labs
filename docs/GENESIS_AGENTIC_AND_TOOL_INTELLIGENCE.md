# GENESIS-10: Typed Tool Intelligence, Long-Horizon DAGs & Security Invariants

## 1. 16 Schema-Validated Typed Tools (`TypedToolRegistry` in `agent/core/veyra_code_v2.py`)
1. `fs_read_file` (sandboxed read)
2. `fs_list_dir` (sandboxed directory listing)
3. `fs_write_file` (**HMAC human approval required**)
4. `code_search_regex` (indexed workspace regex search)
5. `repo_index_refresh` (incremental SHA-256 polyglot AST/CFG/DFG index)
6. `repo_blast_radius` (transitive dependency impact)
7. `math_evaluate_exact` (`SafeMathVerifier`)
8. `sympy_solve_equation` (`SymPyMathLab` root-verified solver)
9. `sympy_calculus` (symbolic differentiate / integrate / limit)
10. `logic_dpll_entailment` (`PropositionalLogicVerifier` CNF prover)
11. `algo_dijkstra_shortest_path` (Dijkstra + dual optimality certificate)
12. `algo_dinic_max_flow` (Dinic max-flow == min-cut duality certificate)
13. `algo_convex_hull_2d` (Andrew 2D convex hull + orientation certificate)
14. `python_sandbox_verify` (AST-checked isolated subprocess test runner)
15. `json_schema_validator` (deterministic required-key validator)
16. `shell_approved_command` (**HMAC human approval required**)

## 2. Long-Horizon Acyclic Task Graph (`LongHorizonTaskDAG`)
Validates DAG acyclicity via NetworkX, executes nodes in deterministic topological order, enforces bounded retries on transient errors, skips downstream dependents cleanly when an upstream node fails or lacks approval, and pairs with the 12 verifier-backed specialist roles in `agent/core/orchestrator.py`.

## 3. Unchanged Security Non-Negotiables
- `AGENT_AUTONOMOUS_EXECUTION = False` remains strictly enforced and regression-tested.
- Unapproved mutating calls (`fs_write_file`, `shell_approved_command`) are deterministically rejected with `requires_approval: True`.
