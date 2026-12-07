#!/usr/bin/env python3
"""Agent framework: workspace sandbox with strict path resolution, symlink/junction blocking, and race-safe checks."""
from __future__ import annotations

import os
import pathlib
import stat
from typing import Any, Dict, List, Optional, Set


class WorkspaceSandbox:
    """Strict workspace boundary enforcement for agent file operations.

    The agent must never receive unrestricted filesystem access. All paths
    are inspected before canonical resolution to block symlink/junction traversal
    and resolved to canonical absolute paths that must remain within explicitly
    authorized workspace roots and subpaths.
    """

    def __init__(
        self,
        workspace_roots: Optional[List[str]] = None,
        allowed_subpaths: Optional[List[str]] = None,
        allow_symlinks: bool = False,
    ):
        self.workspace_roots: List[pathlib.Path] = []
        if workspace_roots is None:
            workspace_roots = ["."]
        for root in workspace_roots:
            resolved = self._resolve_root(str(root))
            if resolved is not None:
                self.workspace_roots.append(resolved)

        self.allowed_subpaths: Set[str] = set()
        if allowed_subpaths is None:
            allowed_subpaths = [
                ".",
                "ml/",
                "datasets/",
                "configs/",
                "tests/",
                "agent/",
                "docs/",
                "services/",
                "apps/",
            ]
        for sub in allowed_subpaths:
            normalized = sub.replace("\\", "/").rstrip("/")
            self.allowed_subpaths.add("." if normalized in ("", ".") else normalized)
        self.allow_symlinks = allow_symlinks

    def _resolve_root(self, root_path: str) -> Optional[pathlib.Path]:
        try:
            path = pathlib.Path(root_path)
            if not path.exists():
                parent = path.parent.resolve()
                if parent.exists():
                    return (parent / path.name).resolve()
                return pathlib.Path(os.path.abspath(str(path))).resolve()
            return path.resolve()
        except Exception:
            return None

    def _is_path_contained(self, target: pathlib.Path, root: pathlib.Path) -> bool:
        try:
            target_resolved = target.resolve()
            root_resolved = root.resolve()
            return target_resolved.is_relative_to(root_resolved)
        except Exception:
            return False

    def _is_junction(self, path: pathlib.Path) -> bool:
        try:
            if os.name == "nt":
                import ctypes
                kernel32 = ctypes.windll.kernel32
                attrs = kernel32.GetFileAttributesW(str(path))
                if attrs != -1:
                    FILE_ATTRIBUTE_REPARSE_POINT = 0x400
                    return bool(attrs & FILE_ATTRIBUTE_REPARSE_POINT)
        except Exception:
            pass
        return False

    def _check_unresolved_symlink_chain(self, lexical_path: pathlib.Path, stop_at: Optional[pathlib.Path] = None) -> bool:
        """Inspect every component of an UNRESOLVED path using lstat/is_symlink before resolve().

        This closes the bug where calling .resolve() first dereferences symlinks before checking them.
        """
        try:
            abs_lexical = pathlib.Path(os.path.abspath(str(lexical_path)))
            stop_resolved = stop_at.resolve() if stop_at is not None else None

            # Walk from root downward through every existing component
            parts = abs_lexical.parts
            current = pathlib.Path(parts[0])
            for part in parts[1:]:
                current = current / part
                # Only enforce symlink checks inside or below the workspace root (system /tmp -> /private/tmp on macOS etc. above root shouldn't break tempdirs)
                if stop_resolved is not None:
                    try:
                        # If current hasn't reached workspace root yet, skip system root symlinks
                        if len(current.parts) <= len(stop_resolved.parts) and current.resolve() == pathlib.Path(*stop_resolved.parts[:len(current.parts)]).resolve():
                            if current.resolve() != stop_resolved:
                                continue
                    except Exception:
                        pass
                try:
                    st = os.lstat(str(current))
                    if stat.S_ISLNK(st.st_mode) or self._is_junction(current):
                        return True
                except FileNotFoundError:
                    # Non-existent leaf components cannot be symlinks yet
                    continue
                except OSError:
                    return True
        except Exception:
            return True
        return False

    def resolve_path(self, file_path: str, workspace_base: Optional[str] = None) -> Dict[str, Any]:
        """Resolve a file path and check workspace boundary, subpath, and symlink compliance."""
        result: Dict[str, Any] = {
            "resolved_path": None,
            "allowed": False,
            "within_subpath": False,
            "symlink_detected": False,
            "error": None,
        }
        if not isinstance(file_path, str) or "\x00" in file_path or not file_path.strip():
            result["error"] = "Invalid empty or NUL-containing path"
            return result

        normalized_input = file_path.replace("\\", "/") if os.name != "nt" and "\\" in file_path else file_path

        # Determine base workspace root
        base: Optional[pathlib.Path] = None
        if workspace_base is not None:
            base_candidate = pathlib.Path(workspace_base)
            base = base_candidate.resolve() if base_candidate.exists() else (self.workspace_roots[0] if self.workspace_roots else None)
        else:
            base = self.workspace_roots[0] if self.workspace_roots else None

        if base is None:
            result["error"] = "No workspace base available for resolution"
            return result

        is_abs = normalized_input.startswith("/") or normalized_input.startswith("\\") or (
            len(normalized_input) >= 2 and normalized_input[1] == ":"
        )

        if is_abs:
            lexical_target = pathlib.Path(normalized_input)
        else:
            lexical_target = base / normalized_input

        # Step 1: Check for symlinks/junctions BEFORE .resolve() dereferences them
        symlink_detected = self._check_unresolved_symlink_chain(lexical_target, stop_at=base)
        result["symlink_detected"] = symlink_detected
        if symlink_detected and not self.allow_symlinks:
            result["allowed"] = False
            result["error"] = (
                f"Symlink/junction traversal blocked: '{file_path}' traverses a symlink or reparse point."
            )
            return result

        # Step 2: Canonicalize path
        try:
            target = lexical_target.resolve()
        except Exception as exc:
            result["error"] = f"Failed to resolve path '{file_path}': {exc}"
            return result

        result["resolved_path"] = str(target)

        # Step 3: Canonical workspace root containment
        matching_root: Optional[pathlib.Path] = None
        for root in self.workspace_roots:
            if self._is_path_contained(target, root):
                matching_root = root
                break
        if matching_root is None:
            result["allowed"] = False
            result["error"] = (
                f"Path traversal attempt blocked: '{file_path}' resolves to '{target}' outside authorized workspace roots."
            )
            return result

        # Step 4: Subpath check relative to matching root
        within_subpath = self._check_subpath(target, matching_root)
        result["within_subpath"] = within_subpath
        if not within_subpath:
            result["allowed"] = False
            result["error"] = f"Path '{file_path}' (resolved: {target}) not within allowed subpaths."
            return result

        result["allowed"] = True
        return result

    def _check_subpath(self, resolved_target: pathlib.Path, workspace_root: pathlib.Path) -> bool:
        if not self.allowed_subpaths:
            return True
        try:
            rel_path = resolved_target.resolve().relative_to(workspace_root.resolve()).as_posix()
        except ValueError:
            return False

        if "." in self.allowed_subpaths:
            return not rel_path.startswith("..")

        if rel_path == ".":
            return False

        for sub in self.allowed_subpaths:
            sub_clean = sub.rstrip("/")
            if rel_path == sub_clean or rel_path.startswith(sub_clean + "/"):
                return True
        return False

    def open_safe_read(self, file_path: str, workspace_base: Optional[str] = None) -> bytes:
        """Race-minimized read using O_NOFOLLOW where supported by OS."""
        check = self.resolve_path(file_path, workspace_base)
        if not check["allowed"] or not check["resolved_path"]:
            raise PermissionError(check.get("error") or "Workspace access denied")
        flags = os.O_RDONLY
        if hasattr(os, "O_NOFOLLOW") and not self.allow_symlinks:
            flags |= os.O_NOFOLLOW
        fd = os.open(check["resolved_path"], flags)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise PermissionError(f"Target is not a regular file: {file_path}")
            chunks = []
            while True:
                chunk = os.read(fd, 65536)
                if not chunk:
                    break
                chunks.append(chunk)
            return b"".join(chunks)
        finally:
            os.close(fd)

    def is_path_allowed(self, file_path: str, workspace_base: Optional[str] = None) -> bool:
        result = self.resolve_path(file_path, workspace_base)
        return bool(result["allowed"] and result["within_subpath"] and result["error"] is None)

    def get_workspace_roots(self) -> List[str]:
        return [str(r) for r in self.workspace_roots]
