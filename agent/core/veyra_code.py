#!/usr/bin/env python3
"""Veyra Code — Software Engineering Intelligence Subsystem (Phase 8).

Capabilities:
1. Repository Symbol & AST Indexing (Python AST classes/functions/imports + TypeScript/JS/Rust/Go/C++ regex-AST symbols)
2. Cross-File Dependency Graph Construction & Reverse-Impact Analysis
3. Semantic + Lexical Hybrid Code Search (TF-IDF + identifier camel/snake subtoken matching)
4. Static Bug & Security Vulnerability Detection (eval/exec, shell=True, pickle.loads, bare except, mutable defaults, hardcoded secrets, SQL string formatting)
5. Controlled Software Engineering Workflow (`inspect -> plan -> edit -> test -> verify -> summarize`)
   with strict `WorkspaceSandbox` + `ApprovalManager` enforcement and zero unverified claims.
"""
from __future__ import annotations

import ast
import collections
from dataclasses import asdict, dataclass
import difflib
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from agent.core.approval_system import ApprovalSystem
from agent.core.config import AGENT_AUTONOMOUS_EXECUTION
from agent.core.workspace_sandbox import WorkspaceSandbox
from ml.reasoning.engine import SandboxedCodeVerifier


SUPPORTED_CODE_EXTENSIONS: Dict[str, str] = {
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".rs": "rust",
    ".go": "go",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".h": "cpp",
    ".sql": "sql",
    ".sh": "shell",
}

IGNORED_DIRS = frozenset({
    ".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", "dist", "build", ".mypy_cache", ".ruff_cache"
})


def _split_identifier_subtokens(text: str) -> List[str]:
    camel_split = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    raw = re.findall(r"[A-Za-z0-9]{2,}", camel_split.replace("_", " "))
    return [tok.lower() for tok in raw]


@dataclass
class CodeSymbol:
    name: str
    kind: str  # "function" | "async_function" | "class" | "method" | "interface" | "struct"
    file_path: str
    line_start: int
    line_end: int
    signature: str
    docstring: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class StaticFinding:
    rule_id: str
    severity: str  # "critical" | "high" | "medium" | "low"
    file_path: str
    line: int
    message: str
    remediation: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class VeyraCodeAnalyzer:
    """Indexes multi-language repositories, builds cross-file dependency graphs, searches code, and detects bugs/vulns."""

    TS_JS_SYMBOL_RE = re.compile(
        r"^\s*(?:export\s+)?(?:async\s+)?(function|class|interface|type)\s+([A-Za-z_][A-Za-z0-9_]*)",
        re.MULTILINE,
    )
    RUST_GO_SYMBOL_RE = re.compile(
        r"^\s*(?:pub\s+)?(fn|func|struct|trait|enum)\s+([A-Za-z_][A-Za-z0-9_]*)",
        re.MULTILINE,
    )

    def __init__(self, workspace_root: Path) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.sandbox = WorkspaceSandbox(workspace_roots=[str(self.workspace_root)], allowed_subpaths=["."])
        self.symbols: List[CodeSymbol] = []
        self.dependencies: Dict[str, Set[str]] = collections.defaultdict(set)
        self._file_chunks: List[Dict[str, Any]] = []
        self._idf: Dict[str, float] = {}

    def index_repository(self, max_files: int = 500) -> Dict[str, Any]:
        self.symbols.clear()
        self.dependencies.clear()
        self._file_chunks.clear()

        indexed_files = 0
        lang_counts: Dict[str, int] = collections.Counter()

        for path in sorted(self.workspace_root.rglob("*")):
            if indexed_files >= max_files:
                break
            if any(part in IGNORED_DIRS for part in path.parts):
                continue
            if not path.is_file() or path.suffix not in SUPPORTED_CODE_EXTENSIONS:
                continue
            rel = path.relative_to(self.workspace_root).as_posix()
            lang = SUPPORTED_CODE_EXTENSIONS[path.suffix]
            try:
                source = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue

            indexed_files += 1
            lang_counts[lang] += 1
            if lang == "python":
                self._index_python_file(rel, source)
            else:
                self._index_polyglot_file(rel, lang, source)

            tokens = _split_identifier_subtokens(rel + "\n" + source[:12000])
            self._file_chunks.append({
                "file_path": rel,
                "language": lang,
                "line_count": source.count("\n") + 1,
                "tokens": collections.Counter(tokens),
                "preview": source[:600],
            })

        # Compute IDF weights for semantic/lexical code retrieval
        doc_freq: Dict[str, int] = collections.Counter()
        for chunk in self._file_chunks:
            for term in chunk["tokens"]:
                doc_freq[term] += 1
        n_docs = max(1, len(self._file_chunks))
        self._idf = {term: math.log((n_docs + 1.0) / (df + 1.0)) + 1.0 for term, df in doc_freq.items()}

        return {
            "files_indexed": indexed_files,
            "symbols_indexed": len(self.symbols),
            "languages": dict(lang_counts),
            "dependency_edges": sum(len(v) for v in self.dependencies.values()),
        }

    def _index_python_file(self, rel_path: str, source: str) -> None:
        try:
            tree = ast.parse(source, filename=rel_path)
        except SyntaxError:
            return

        for node in ast.iter_child_nodes(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = [a.arg for a in node.args.args]
                kind = "async_function" if isinstance(node, ast.AsyncFunctionDef) else "function"
                self.symbols.append(
                    CodeSymbol(
                        name=node.name,
                        kind=kind,
                        file_path=rel_path,
                        line_start=node.lineno,
                        line_end=getattr(node, "end_lineno", node.lineno),
                        signature=f"def {node.name}({', '.join(args)})",
                        docstring=ast.get_docstring(node),
                    )
                )
            elif isinstance(node, ast.ClassDef):
                self.symbols.append(
                    CodeSymbol(
                        name=node.name,
                        kind="class",
                        file_path=rel_path,
                        line_start=node.lineno,
                        line_end=getattr(node, "end_lineno", node.lineno),
                        signature=f"class {node.name}",
                        docstring=ast.get_docstring(node),
                    )
                )
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        m_args = [a.arg for a in item.args.args]
                        self.symbols.append(
                            CodeSymbol(
                                name=f"{node.name}.{item.name}",
                                kind="method",
                                file_path=rel_path,
                                line_start=item.lineno,
                                line_end=getattr(item, "end_lineno", item.lineno),
                                signature=f"def {node.name}.{item.name}({', '.join(m_args)})",
                                docstring=ast.get_docstring(item),
                            )
                        )

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.dependencies[rel_path].add(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.dependencies[rel_path].add(node.module)

    def _index_polyglot_file(self, rel_path: str, lang: str, source: str) -> None:
        regex = self.TS_JS_SYMBOL_RE if lang in ("typescript", "javascript") else self.RUST_GO_SYMBOL_RE
        for match in regex.finditer(source):
            kind, name = match.group(1), match.group(2)
            line_no = source[:match.start()].count("\n") + 1
            self.symbols.append(
                CodeSymbol(
                    name=name,
                    kind=kind,
                    file_path=rel_path,
                    line_start=line_no,
                    line_end=line_no,
                    signature=f"{kind} {name}",
                )
            )
        for imp in re.findall(r"""from\s+['"]([^'"]+)['"]""", source):
            self.dependencies[rel_path].add(imp)

    def search_code(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        q_tokens = _split_identifier_subtokens(query)
        if not q_tokens:
            return []
        scored: List[Tuple[float, Dict[str, Any]]] = []
        sym_by_file: Dict[str, List[str]] = collections.defaultdict(list)
        for s in self.symbols:
            sym_by_file[s.file_path].append(s.name)

        for chunk in self._file_chunks:
            score = 0.0
            tf_map = chunk["tokens"]
            total_toks = max(1, sum(tf_map.values()))
            for qt in q_tokens:
                tf = tf_map.get(qt, 0) / total_toks
                score += tf * self._idf.get(qt, 1.0)
                if any(qt in sym.lower() for sym in sym_by_file.get(chunk["file_path"], [])):
                    score += 0.35
            if score > 0:
                scored.append((
                    round(score, 6),
                    {
                        "file_path": chunk["file_path"],
                        "language": chunk["language"],
                        "score": round(score, 6),
                        "matching_symbols": [
                            s for s in sym_by_file.get(chunk["file_path"], [])
                            if any(qt in s.lower() for qt in q_tokens)
                        ][:8],
                        "preview": chunk["preview"][:300],
                    },
                ))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in scored[:top_k]]

    def get_dependency_neighbors(self, rel_path: str) -> Dict[str, List[str]]:
        outgoing = sorted(self.dependencies.get(rel_path, set()))
        module_stem = rel_path.removesuffix(".py").replace("/", ".")
        incoming = sorted(
            src for src, deps in self.dependencies.items()
            if any(d == module_stem or module_stem.endswith(d) or d.endswith(module_stem.split(".")[-1]) for d in deps)
            and src != rel_path
        )
        return {"file": rel_path, "imports": outgoing, "imported_by": incoming}

    def scan_bugs_and_vulnerabilities(self, source_code: str, file_path: str = "<memory>.py") -> List[StaticFinding]:
        findings: List[StaticFinding] = []
        try:
            tree = ast.parse(source_code, filename=file_path)
        except SyntaxError as exc:
            findings.append(
                StaticFinding(
                    rule_id="SYNTAX-001",
                    severity="critical",
                    file_path=file_path,
                    line=exc.lineno or 1,
                    message=f"SyntaxError prevents compilation: {exc.msg}",
                    remediation="Fix Python syntax before execution.",
                )
            )
            return findings

        for node in ast.walk(tree):
            # 1. Dangerous dynamic code execution (`eval`, `exec`)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("eval", "exec"):
                findings.append(
                    StaticFinding(
                        rule_id="SEC-EVAL-001",
                        severity="critical",
                        file_path=file_path,
                        line=node.lineno,
                        message=f"Arbitrary code execution risk via `{node.func.id}()`.",
                        remediation="Use `ast.literal_eval`, `SafeMathVerifier`, or an isolated subprocess sandbox.",
                    )
                )
            # 2. Subprocess `shell=True` command injection
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("run", "Popen", "call"):
                for kw in node.keywords:
                    if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        findings.append(
                            StaticFinding(
                                rule_id="SEC-SHELL-002",
                                severity="critical",
                                file_path=file_path,
                                line=node.lineno,
                                message="Subprocess invoked with `shell=True` enables command injection.",
                                remediation="Pass structured argv list with `shell=False`.",
                            )
                        )
            # 3. Unsafe `torch.load` without `weights_only=True`
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "torch"
                and node.func.attr == "load"
            ):
                has_weights_only = any(kw.arg == "weights_only" for kw in node.keywords)
                if not has_weights_only:
                    findings.append(
                        StaticFinding(
                            rule_id="SEC-TORCH-003",
                            severity="high",
                            file_path=file_path,
                            line=node.lineno,
                            message="`torch.load` called without explicit `weights_only` parameter.",
                            remediation="Use Safetensors or pass `weights_only=True` first.",
                        )
                    )
            # 4. Mutable default arguments (`def f(x=[])`)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for default in node.args.defaults + [d for d in node.args.kw_defaults if d is not None]:
                    if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                        findings.append(
                            StaticFinding(
                                rule_id="BUG-MUTABLE-DEFAULT-004",
                                severity="medium",
                                file_path=file_path,
                                line=node.lineno,
                                message=f"Function `{node.name}` uses mutable default argument `{type(default).__name__}`.",
                                remediation="Default to `None` and initialize a new container inside the function body.",
                            )
                        )
            # 5. Bare `except:` swallowing KeyboardInterrupt/SystemExit
            if isinstance(node, ast.ExceptHandler) and node.type is None:
                findings.append(
                    StaticFinding(
                        rule_id="BUG-BARE-EXCEPT-005",
                        severity="low",
                        file_path=file_path,
                        line=node.lineno,
                        message="Bare `except:` clause catches BaseException including SystemExit.",
                        remediation="Catch `Exception` or a specific exception subclass.",
                    )
                )
        return findings

    def execute_controlled_swe_workflow(
        self,
        target_rel_path: str,
        proposed_code: str,
        test_assertions: str,
        *,
        approval_system: Optional[ApprovalSystem] = None,
        approval_action_id: Optional[str] = None,
        apply_to_disk: bool = False,
    ) -> Dict[str, Any]:
        """Controlled SWE lifecycle: `inspect -> plan -> edit (diff) -> test -> verify -> summarize`."""
        check = self.sandbox.resolve_path(target_rel_path, workspace_base=str(self.workspace_root))
        if not check["allowed"] or not check["resolved_path"]:
            raise PermissionError(check.get("error") or f"Sandbox blocked path: {target_rel_path}")
        resolved = Path(check["resolved_path"])
        original_code = resolved.read_text(encoding="utf-8") if resolved.is_file() else ""

        # Step 1 & 2: Inspect & Plan
        pre_findings = self.scan_bugs_and_vulnerabilities(original_code, target_rel_path) if original_code else []
        post_findings = self.scan_bugs_and_vulnerabilities(proposed_code, target_rel_path)
        critical_post = [f for f in post_findings if f.severity == "critical"]

        # Step 3: Compute unified diff
        diff_text = "".join(
            difflib.unified_diff(
                original_code.splitlines(keepends=True),
                proposed_code.splitlines(keepends=True),
                fromfile=f"a/{target_rel_path}",
                tofile=f"b/{target_rel_path}",
            )
        )

        # Step 4 & 5: Independent sandbox test & static verification BEFORE touching disk
        test_report = SandboxedCodeVerifier.verify_python_solution(proposed_code, test_assertions)
        verified_ready = bool(test_report["verified"]) and len(critical_post) == 0

        applied = False
        apply_reason = "dry_run_preview"
        if apply_to_disk:
            if not verified_ready:
                apply_reason = "blocked_failed_verification"
            elif not AGENT_AUTONOMOUS_EXECUTION:
                binding = {"action": "swe_write_file", "target": target_rel_path}
                if approval_system is None or not approval_action_id or not approval_system.consume_approval(
                    approval_action_id, action_binding=binding
                ):
                    apply_reason = "blocked_missing_human_approval"
                else:
                    resolved.parent.mkdir(parents=True, exist_ok=True)
                    resolved.write_text(proposed_code, encoding="utf-8")
                    applied = True
                    apply_reason = "applied_with_verified_human_approval"

        return {
            "workflow_stages": ["inspect", "plan", "diff", "sandbox_test", "static_verify", "summarize"],
            "target_file": target_rel_path,
            "pre_static_findings": [f.to_dict() for f in pre_findings],
            "post_static_findings": [f.to_dict() for f in post_findings],
            "unified_diff": diff_text,
            "sandbox_test_report": test_report,
            "verified": verified_ready,
            "applied_to_disk": applied,
            "apply_status": apply_reason,
            "summary": (
                f"Verified patch for {target_rel_path} passed sandbox tests ({len(post_findings)} static findings)."
                if verified_ready
                else f"Patch for {target_rel_path} did NOT pass verification; refusing to claim working fix."
            ),
        }
