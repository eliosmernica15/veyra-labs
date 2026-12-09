# GENESIS-8 & GENESIS-9: Veyra Code 2.0 & End-to-End Veyra Build Engine

## 1. Incremental Polyglot Repository Intelligence (`agent/core/veyra_code_v2.py`)
`PolyglotRepositoryIndexer` upgrades Phase 7's Python-only static scanner with:
- **SHA-256 Incremental Caching**: Re-parses **only** modified files on `refresh_index()` (`parsed = 0, cache_hits = N` on warm runs) and prunes deleted files automatically.
- **6-Language Symbol & Import Extraction**: Python (`ast`), TypeScript/JavaScript, Rust, Go, C/C++, and SQL DDL.
- **Intra-Procedural Control-Flow & Data-Flow**: Computes exact cyclomatic complexity and def-use / unresolved-global sets per Python function/method.
- **Transitive Blast Radius (`compute_blast_radius`)**: Traverses reverse edges in the NetworkX dependency DAG to quantify direct and transitive impact before refactoring.

## 2. Reproduction-First Scientific Debugging (`ReproductionFirstDebugger`)
Enforces strict three-phase verification inside `WorkspaceSandbox`:
1. Runs the reproduction pytest target **before** patching and rejects the workflow if the test already passes (proving the bug was actually reproduced).
2. Applies the candidate patch.
3. Re-runs the pytest verification target; if any test fails, **automatically rolls back** the file to its exact pre-patch bytes.

## 3. Persistent End-to-End Project Builder (`VeyraBuildEngine`)
Transforms structured `BuildProjectManifest` specifications into multi-file tested software packages across 5 persisted stages (`requirements_decomposition` -> `architecture_blueprint` -> `file_scaffolding` -> `Automated_verification` -> `delivery_packaging`), writing `.veyra_build_state.json` after each stage for crash-safe state recovery while preserving `AGENT_AUTONOMOUS_EXECUTION = False`.
