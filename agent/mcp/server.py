#!/usr/bin/env python3
"""Model Context Protocol server for Veyra tools (ASCEND-5 §12).

Exposes deterministic Veyra tools over MCP-shaped JSON-RPC
(``tools/list``, ``tools/call``) with JSON-Schema argument validation,
per-tool permission tiers and an audit trail. Side-effecting tools are
never registered: every exposed tool is read/compute-only, so no
approval receipt is needed and none can be self-granted. Run as
``python -m agent.mcp.server`` for stdio transport.
"""
from __future__ import annotations

import json
import sys
import time
from typing import Any, Dict, List, Optional

TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {"name": "veyra.math_solve", "description": "Solve an arithmetic/algebra/calculus request exactly.",
     "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
     "permission": "read"},
    {"name": "veyra.spatial_mesh", "description": "Generate a procedural mesh and return its verification report.",
     "inputSchema": {"type": "object", "properties": {"primitive": {"type": "string",
                      "enum": ["cube", "sphere", "cylinder", "torus"]}}, "required": ["primitive"]},
     "permission": "read"},
    {"name": "veyra.analyze_python", "description": "Static analysis of Python source (syntax, functions, complexity).",
     "inputSchema": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
     "permission": "read"},
    {"name": "veyra.router_plan", "description": "Return the transparent routing plan for a request.",
     "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
     "permission": "read"},
    {"name": "veyra.hardware", "description": "Detected hardware and model feasibility summary.",
     "inputSchema": {"type": "object", "properties": {}}, "permission": "read"},
]

_KNOWN = {t["name"] for t in TOOL_SCHEMAS}


def _validate(schema: Dict[str, Any], args: Dict[str, Any]) -> Optional[str]:
    for required in schema.get("inputSchema", {}).get("required", []):
        if required not in args:
            return f"missing required argument: {required}"
    props = schema.get("inputSchema", {}).get("properties", {})
    for key, spec in props.items():
        if key in args:
            enum = spec.get("enum")
            if enum and args[key] not in enum:
                return f"argument {key} must be one of {enum}"
            if spec.get("type") == "string" and not isinstance(args[key], str):
                return f"argument {key} must be a string"
    return None


class VeyraMCPServer:
    def __init__(self, *, retrieval_engine: Any = None):
        self.retrieval_engine = retrieval_engine
        self.audit: List[Dict[str, Any]] = []

    def handle(self, request: Dict[str, Any]) -> Dict[str, Any]:
        method = request.get("method", "")
        req_id = request.get("id")
        params = request.get("params") or {}
        try:
            if method == "tools/list":
                return self._ok(req_id, {"tools": TOOL_SCHEMAS})
            if method == "tools/call":
                result = self.call_tool(params.get("name", ""), params.get("arguments") or {})
                return self._ok(req_id, result)
            if method == "ping":
                return self._ok(req_id, {"status": "ok", "server": "veyra-mcp", "protocol": "2024-11-05-shape"})
            return self._err(req_id, -32601, f"method not found: {method}")
        except Exception as exc:
            return self._err(req_id, -32603, f"internal error: {exc}")

    @staticmethod
    def _ok(req_id: Any, result: Any) -> Dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    @staticmethod
    def _err(req_id: Any, code: int, message: str) -> Dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        if name not in _KNOWN:
            return {"content": [{"type": "text", "text": f"unknown tool {name}"}], "isError": True}
        schema = next(t for t in TOOL_SCHEMAS if t["name"] == name)
        error = _validate(schema, arguments)
        started = time.time()
        if error:
            self._log(name, False, error)
            return {"content": [{"type": "text", "text": error}], "isError": True}
        payload = self._dispatch(name, arguments)
        self._log(name, True, "")
        return {"content": [{"type": "text", "text": json.dumps(payload, default=str)}],
                "structuredContent": payload, "duration_seconds": time.time() - started}

    def _log(self, tool: str, ok: bool, detail: str) -> None:
        self.audit.append({"ts": time.time(), "tool": tool, "ok": ok, "detail": detail})

    def _dispatch(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        if name == "veyra.math_solve":
            from ml.tools.math_engine import MathEngine
            return MathEngine().solve(args["text"])
        if name == "veyra.spatial_mesh":
            from ml.spatial3d.engine import cube_mesh, sphere_mesh, cylinder_mesh, torus_mesh, mesh_report
            mesh = {"cube": cube_mesh, "sphere": sphere_mesh, "cylinder": cylinder_mesh,
                    "torus": torus_mesh}[args["primitive"]]()
            return mesh_report(mesh)
        if name == "veyra.analyze_python":
            from ml.tools.code_engine import analyze_python
            return analyze_python(args["code"])
        if name == "veyra.router_plan":
            from ml.model_router.router import ModelRouter
            return ModelRouter().plan(args["text"]).to_dict()
        if name == "veyra.hardware":
            from ml.hardware.inspector import detect_hardware
            return detect_hardware()
        raise AssertionError(name)  # unreachable; _KNOWN gates this


def serve_stdio(server: Optional[VeyraMCPServer] = None) -> None:
    server = server or VeyraMCPServer()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError:
            continue
        response = server.handle(request)
        sys.stdout.write(json.dumps(response) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    serve_stdio()
