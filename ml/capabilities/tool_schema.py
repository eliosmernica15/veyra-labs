"""Strict function-calling schema validation and repair."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolParam:
    name: str
    typ: str = "string"
    required: bool = True
    description: str = ""


@dataclass
class ToolSchema:
    name: str
    description: str = ""
    parameters: list[ToolParam] = field(default_factory=list)

    def json_schema(self) -> dict[str, Any]:
        props = {}
        required = []
        for p in self.parameters:
            props[p.name] = {"type": p.typ, "description": p.description}
            if p.required:
                required.append(p.name)
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {"type": "object", "properties": props, "required": required},
        }


@dataclass
class ValidationResult:
    ok: bool
    name: str
    arguments: dict[str, Any]
    errors: list[str] = field(default_factory=list)


def validate_tool_call(
    name: str,
    arguments: dict[str, Any] | str,
    schema: ToolSchema,
) -> ValidationResult:
    errors: list[str] = []
    if name != schema.name:
        errors.append(f"name mismatch: {name} != {schema.name}")
    args: dict[str, Any]
    if isinstance(arguments, str):
        try:
            args = json.loads(arguments)
        except json.JSONDecodeError as e:
            return ValidationResult(False, name, {}, [f"invalid json: {e}"])
    else:
        args = dict(arguments)

    for p in schema.parameters:
        if p.required and p.name not in args:
            errors.append(f"missing required: {p.name}")
            continue
        if p.name not in args:
            continue
        val = args[p.name]
        if p.typ == "string" and not isinstance(val, str):
            errors.append(f"{p.name} expected string")
        elif p.typ == "number" and not isinstance(val, (int, float)):
            errors.append(f"{p.name} expected number")
        elif p.typ == "boolean" and not isinstance(val, bool):
            errors.append(f"{p.name} expected boolean")
        elif p.typ == "object" and not isinstance(val, dict):
            errors.append(f"{p.name} expected object")
        elif p.typ == "array" and not isinstance(val, list):
            errors.append(f"{p.name} expected array")

    unknown = set(args) - {p.name for p in schema.parameters}
    if unknown:
        errors.append(f"unknown args: {sorted(unknown)}")

    return ValidationResult(ok=not errors, name=name, arguments=args, errors=errors)


def repair_arguments(arguments: dict[str, Any], schema: ToolSchema) -> dict[str, Any]:
    """Best-effort coercion into schema types."""
    out: dict[str, Any] = {}
    for p in schema.parameters:
        if p.name not in arguments:
            continue
        val = arguments[p.name]
        if p.typ == "string":
            out[p.name] = str(val)
        elif p.typ == "number":
            try:
                out[p.name] = float(val)
            except (TypeError, ValueError):
                continue
        elif p.typ == "boolean":
            if isinstance(val, bool):
                out[p.name] = val
            elif str(val).lower() in {"1", "true", "yes"}:
                out[p.name] = True
            elif str(val).lower() in {"0", "false", "no"}:
                out[p.name] = False
        else:
            out[p.name] = val
    return out
