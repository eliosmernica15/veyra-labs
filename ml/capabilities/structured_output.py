"""Structured JSON output validation and lightweight repair."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class StructuredResult:
    ok: bool
    data: Any | None
    errors: tuple[str, ...]
    raw: str


def extract_json_block(text: str) -> str | None:
    fenced = re.search(r"```json\s*(.*?)\s*```", text, re.DOTALL | re.I)
    if fenced:
        return fenced.group(1).strip()
    # balanced-ish first object/array
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        end = text.rfind(closer)
        if start != -1 and end != -1 and end > start:
            return text[start : end + 1]
    return None


def validate_against_schema(data: Any, schema: dict[str, Any]) -> list[str]:
    """Minimal subset of JSON Schema (type/required/properties)."""
    errors: list[str] = []
    expected_type = schema.get("type")
    type_map = {"object": dict, "array": list, "string": str, "number": (int, float), "integer": int, "boolean": bool}
    if expected_type in type_map and not isinstance(data, type_map[expected_type]):
        errors.append(f"expected type {expected_type}")
        return errors
    if expected_type == "object" and isinstance(data, dict):
        for key in schema.get("required", []):
            if key not in data:
                errors.append(f"missing required:{key}")
        props = schema.get("properties", {})
        for key, subschema in props.items():
            if key in data and "type" in subschema:
                nested = validate_against_schema(data[key], subschema)
                errors.extend(f"{key}.{err}" for err in nested)
    return errors


def parse_structured(text: str, schema: dict[str, Any] | None = None) -> StructuredResult:
    block = extract_json_block(text) or text.strip()
    try:
        data = json.loads(block)
    except json.JSONDecodeError as exc:
        repaired = _light_repair(block)
        try:
            data = json.loads(repaired)
            block = repaired
        except json.JSONDecodeError:
            return StructuredResult(False, None, (f"json_error:{exc}",), text)
    errors = validate_against_schema(data, schema) if schema else []
    return StructuredResult(ok=not errors, data=data, errors=tuple(errors), raw=block)


def _light_repair(text: str) -> str:
    # trailing commas
    text = re.sub(r",\s*([}\]])", r"\1", text)
    # single quotes → double for simple keys/values
    if "'" in text and '"' not in text:
        text = text.replace("'", '"')
    return text
