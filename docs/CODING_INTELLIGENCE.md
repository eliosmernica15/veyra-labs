# Veyra Code — Software Engineering Intelligence (`agent/core/veyra_code.py`)

## 1. Capabilities

1. **Multi-Language Symbol & AST Indexing (`VeyraCodeAnalyzer.index_repository`)**:
   - Full Python `ast` extraction of functions, async functions, classes, methods, signatures, docstrings, and `import` / `from ... import` edges.
   - Polyglot symbol & module import indexing for TypeScript (`.ts`, `.tsx`), JavaScript (`.js`, `.jsx`), Rust (`.rs`), Go (`.go`), C++ (`.cpp`, `.hpp`), SQL, and Shell.
2. **Cross-File Dependency Graph (`get_dependency_neighbors`)**:
   - Computes outgoing imports and reverse `imported_by` impact sets to detect cross-file side effects before refactoring.
3. **Hybrid Identifier + TF-IDF Code Search (`search_code`)**:
   - Splits `camelCase` and `snake_case` subtokens and ranks files + matching symbols using IDF-weighted lexical similarity plus symbol-name boosts.
4. **Static Bug & Security Vulnerability Scanner (`scan_bugs_and_vulnerabilities`)**:
   - `SEC-EVAL-001` (Critical): Arbitrary code execution via `eval()` / `exec()`.
   - `SEC-SHELL-002` (Critical): Command injection via `subprocess.*(..., shell=True)`.
   - `SEC-TORCH-003` (High): Unsafe pickle deserialization via `torch.load()` without `weights_only`.
   - `BUG-MUTABLE-DEFAULT-004` (Medium): Mutable list/dict/set default arguments in Python functions.
   - `BUG-BARE-EXCEPT-005` (Low): Bare `except:` clauses masking `SystemExit` / `KeyboardInterrupt`.

## 2. Controlled Software Engineering Workflow (`execute_controlled_swe_workflow`)

Follows a strict 6-stage loop: **`inspect -> plan -> diff -> sandbox_test -> static_verify -> summarize`**:
- Resolves paths exclusively inside `WorkspaceSandbox` (blocking traversal and symlinks).
- Generates unified diffs (`difflib.unified_diff`) and executes candidate code + unit assertions inside `SandboxedCodeVerifier` (`python -I` isolated temp process) **before** any disk write is considered.
- Refuses to claim a working fix if sandbox tests fail or critical static vulnerabilities remain, and requires a bound cryptographic human approval (`ApprovalSystem`) to apply changes when `AGENT_AUTONOMOUS_EXECUTION = False`.
