#!/usr/bin/env python3
"""Veyra Studio — backend-connected model operations workspace."""
from __future__ import annotations

import json
import os
import re
from typing import Any

import requests
import streamlit as st

from apps.studio.api_client import (
    api_get,
    api_post,
    chat_completions_stream,
    list_models,
)

SECTIONS = (
    "Overview",
    "Model Hub",
    "Training Lab",
    "Dataset Center",
    "Experiment Center",
    "Evaluation Center",
    "Playground",
    "Agent Lab",
    "Security Center",
    "Settings",
)

st.set_page_config(page_title="Veyra Studio", page_icon=":material/hub:", layout="wide")
st.title("Veyra Studio")
st.caption("Local-first model development and operations")


def _request_error(exc: requests.RequestException) -> str:
    response = exc.response
    if response is not None:
        message = f"Backend returned HTTP {response.status_code}."
        if response.status_code == 422:
            try:
                payload = response.json()
            except ValueError:
                payload = None
            detail = payload.get("detail") if isinstance(payload, dict) else None
            if isinstance(detail, str) and detail.strip():
                detail = " ".join(detail.split())
                if len(detail) > 300:
                    detail = f"{detail[:297]}..."
                return f"{message} {detail}"
        return message
    return "Could not connect to the configured backend."


def _get_json(path: str, *, timeout: float = 3) -> tuple[dict[str, Any] | None, str | None]:
    try:
        response = api_get(path, timeout=timeout)
        response.raise_for_status()
    except requests.RequestException as exc:
        return None, _request_error(exc)
    except ValueError as exc:
        return None, f"Backend configuration error: {exc}"
    try:
        payload = response.json()
    except ValueError:
        return None, "Backend returned invalid JSON."

    if not isinstance(payload, dict):
        return None, "Backend returned an unexpected response."
    return payload, None


def _post_json(
    path: str,
    payload: dict[str, Any] | None = None,
    *,
    timeout: float = 30,
) -> tuple[dict[str, Any] | None, str | None]:
    try:
        response = api_post(path, json=payload, timeout=timeout)
        response.raise_for_status()
    except requests.RequestException as exc:
        return None, _request_error(exc)
    except ValueError as exc:
        return None, f"Backend configuration error: {exc}"
    try:
        result = response.json()
    except ValueError:
        return None, "Backend returned invalid JSON."

    if not isinstance(result, dict):
        return None, "Backend returned an unexpected response."
    return result, None


def _show_error(error: str | None) -> None:
    if error:
        st.warning(error)


def _show_unavailable(feature: str, endpoint: str) -> None:
    st.info(f"{feature} is not available from this backend yet.")
    st.caption(f"Backend capability endpoint: `{endpoint}`")


def _normalize_model_entry(entry: Any) -> dict[str, Any] | None:
    if not isinstance(entry, dict):
        return None
    model_id = entry.get("id")
    if not isinstance(model_id, str) or not model_id.strip():
        return None
    normalized = dict(entry)
    normalized["id"] = model_id.strip()
    return normalized


def _parse_model_catalog(catalog: Any) -> tuple[list[dict[str, Any]], str | None]:
    """Defensively parse a /v1/models payload.

    Malformed entries are dropped instead of crashing the Playground, and the
    default model is only trusted when it is one of the parsed entries.
    """
    if not isinstance(catalog, dict):
        return [], None
    entries: list[dict[str, Any]] = []
    seen: set[str] = set()
    data = catalog.get("data")
    if isinstance(data, list):
        for item in data:
            entry = _normalize_model_entry(item)
            if entry is None or entry["id"] in seen:
                continue
            seen.add(entry["id"])
            entries.append(entry)
    default_model_id = catalog.get("default_model_id")
    if not isinstance(default_model_id, str) or default_model_id not in seen:
        default_model_id = None
    return entries, default_model_id


def _is_soren_model(entry: dict[str, Any]) -> bool:
    for field in ("id", "display_name"):
        value = entry.get(field)
        if isinstance(value, str) and "soren" in value.lower():
            return True
    return False


def _model_label(entry: dict[str, Any], default_model_id: str | None) -> str:
    if _is_soren_model(entry):
        if entry["id"] == default_model_id:
            return "Soren - Latest"
        return "Soren"
    display_name = entry.get("display_name")
    if isinstance(display_name, str) and display_name.strip():
        return display_name.strip()
    return entry["id"]


def _display_value(value: Any, fallback: str = "Not reported") -> str:
    if value is None or value == "":
        return fallback
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _supported_parameters(entry: dict[str, Any]) -> set[str] | None:
    for key in ("supported_parameters", "capabilities", "parameters"):
        value = entry.get(key)
        if isinstance(value, list):
            return {
                str(item).lower()
                for item in value
                if isinstance(item, (str, int, float))
            }
        if isinstance(value, dict):
            return {str(name).lower() for name, enabled in value.items() if enabled}
    return None


def _supports(entry: dict[str, Any], *names: str) -> bool:
    supported = _supported_parameters(entry)
    if supported is None:
        return True
    return any(name in supported for name in names)


def _supports_streaming(entry: dict[str, Any]) -> bool:
    value = entry.get("streaming")
    if isinstance(value, bool):
        return value
    supported = _supported_parameters(entry)
    if supported is None:
        return True
    if supported & {"stream", "streaming"}:
        return True
    # A catalog that advertises chat capabilities without streaming is
    # treated as non-streaming; parameter-only lists keep the default.
    return not (supported & {"chat", "chat.completions"})


def _load_model_catalog() -> tuple[dict[str, Any] | None, str | None]:
    try:
        return list_models(timeout=3), None
    except requests.RequestException as exc:
        return None, _request_error(exc)
    except ValueError as exc:
        return None, f"Model catalog unavailable: {exc}"


def _render_model_details(entry: dict[str, Any], default_model_id: str | None) -> None:
    st.subheader(_model_label(entry, default_model_id))
    if _is_soren_model(entry) and entry.get("frontier_qualified") is not True:
        st.caption("Experimental")
    route = entry.get("route") or entry.get("provider")
    if not isinstance(route, str) or not route.strip():
        route = "Local inference" if entry.get("is_local") is True else "Remote provider"
    release = entry.get("revision") or entry.get("version") or entry["id"]
    st.markdown(
        "\n".join(
            [
                f"- **Version / release:** {_display_value(release)}",
                f"- **Source:** {_display_value(entry.get('source'))}",
                f"- **Parameters:** {_display_value(entry.get('parameter_count'))}",
                f"- **Context length:** {_display_value(entry.get('context_length'))}",
                f"- **Status:** {_display_value(entry.get('status'))}",
                f"- **Route provenance:** {route}",
                f"- **Local:** {_display_value(entry.get('is_local'))}",
            ]
        )
    )
    if entry.get("is_local") is True:
        st.caption("Local backend: prompts are processed on this machine.")
    else:
        disclosure = entry.get("privacy_disclosure")
        if isinstance(disclosure, str) and disclosure.strip():
            st.warning(disclosure)
        else:
            st.warning(
                "Remote backend: your prompt leaves this machine. Review the "
                "provider's privacy terms before sending content."
            )


def _chat_message_text(payload: Any) -> str:
    if not isinstance(payload, dict):
        return ""
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return ""
    message = choices[0].get("message")
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part["text"]
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    return ""


def _conversation_messages(history: list[Any]) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    for item in history:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = item.get("content")
        if role in {"user", "assistant"} and isinstance(content, str):
            messages.append({"role": role, "content": content})
    return messages


_3D_PRIMITIVES = ("cube", "sphere", "cylinder", "torus")


_3D_OBJECTS = ("car", "house", "tree", "rocket", "chair", "table", "lamp")
_3D_COLOR_WORDS = (
    "red", "blue", "green", "yellow", "orange", "purple", "pink", "white",
    "black", "gray", "grey", "brown", "silver", "gold", "teal", "cyan", "magenta",
)


def _requested_3d_object(messages: list[Any]) -> tuple[str, str] | None:
    """Last user-requested 3D object/primitive (+ color word), if any (WP64)."""
    lowered = ""
    for item in _conversation_messages(messages):
        if item["role"] == "user":
            lowered = item["content"].lower()
    wants_3d = any(
        word in lowered
        for word in ("mesh", "3d", "three-d", "generate", "make", "create", "build", "render", "draw", "model", "obj", "stl", "glb")
    )
    if not wants_3d:
        return None
    for name in _3D_OBJECTS:
        if name in lowered:
            color = next((w for w in _3D_COLOR_WORDS if w in lowered), "")
            return name, color
    for name in _3D_PRIMITIVES + ("cone", "prism"):
        if name in lowered:
            return name, ""
    return None


def _requested_chart(messages: list[Any]) -> dict[str, Any] | None:
    """Last user chart request with labeled numeric data, if any (WP75).

    Deterministic parse (label/value pairs after an optional ':'), mirroring
    the 3D-preview hook: the specialist's text-only "[Image Description: ...]"
    is upgraded to a real rendered chart in the Playground UI.
    """
    text = ""
    for item in _conversation_messages(messages):
        if item["role"] == "user":
            text = item["content"]
    low = text.lower()
    if not re.search(r"\b(bar chart|line chart|pie chart|chart|graph|plot)\b", low):
        return None
    chart_type = "line" if "line" in low else ("pie" if "pie" in low else "bar")
    fragment = text.split(":", 1)[1] if ":" in text else text
    stopwords = {"create", "make", "show", "showing", "chart", "graph", "plot",
                 "bar", "line", "pie", "please", "a", "an", "the", "of", "for"}
    labels: list[str] = []
    values: list[float] = []
    seen: set[str] = set()
    for label, value in re.findall(
        r"([A-Za-z][A-Za-z0-9 _\-]{0,24}?)\s*[:=]?\s*(-?\d+(?:\.\d+)?)", fragment
    ):
        cleaned = label.strip(" ,")
        words = [w for w in cleaned.split() if w.lower() not in stopwords]
        cleaned = " ".join(words[-2:]) if len(words) > 2 else " ".join(words)
        key = cleaned.lower()
        if not cleaned or key in seen:
            continue
        seen.add(key)
        labels.append(cleaned)
        values.append(float(value))
    if len(labels) < 2:
        return None
    title_match = re.search(r"(?:showing|of|for)\s+([A-Za-z][A-Za-z ]{0,30}?)(?::|,)", text, re.I)
    title = title_match.group(1).strip().title() if title_match else f"{chart_type.title()} chart"
    return {"type": chart_type, "labels": labels, "values": values, "title": title}


def _render_chart_preview(chart: dict[str, Any]) -> None:
    """Deterministic Plotly chart from parsed user data (WP75)."""
    try:
        import plotly.graph_objects as go
    except Exception:  # noqa: BLE001 - preview is best-effort UI sugar
        st.caption("Chart preview unavailable (Plotly missing).")
        return
    labels, values, chart_type = chart["labels"], chart["values"], chart["type"]
    if chart_type == "pie":
        trace = go.Pie(labels=labels, values=values, name=chart["title"])
    elif chart_type == "line":
        trace = go.Scatter(x=labels, y=values, mode="lines+markers", name=chart["title"])
    else:
        trace = go.Bar(x=labels, y=values, name=chart["title"])
    fig = go.Figure(data=[trace])
    fig.update_layout(title=chart["title"], margin=dict(l=20, r=20, t=45, b=20), height=380)
    st.plotly_chart(fig, use_container_width=True, key="playground_chart_preview")


def _vec3_coords(vertices) -> list[list[float]]:
    # Vec3 vertices expose .x/.y/.z (and .to_list()); they are not subscriptable.
    return [v.to_list() if hasattr(v, "to_list") else list(v) for v in vertices]


def _render_3d_preview(request: tuple[str, str]) -> None:
    """Interactive colored Plotly preview of a procedural scene (WP64/66).

    Built with the same deterministic engine the backend uses, so colors and
    triangle counts match the spatial tool's report. Degrades to a caption
    when Plotly/engine is unavailable instead of failing the Playground.
    """
    primitive, color_word = request
    try:
        import plotly.graph_objects as go
        from ml.spatial3d.engine import (
            OBJECT_BUILDERS,
            build_object_scene,
            color_gradient_stops,
            cone_mesh,
            cube_mesh,
            cylinder_mesh,
            prism_mesh,
            sphere_mesh,
            texture_tint,
            torus_mesh,
        )
    except Exception:  # noqa: BLE001 - preview is best-effort UI sugar
        st.caption(f"3D preview unavailable (Plotly/engine missing); requested {primitive}.")
        return
    traces = []
    total_tris = 0
    all_coords: list[list[float]] = []
    if primitive in OBJECT_BUILDERS:
        parts = build_object_scene(primitive, color_word)
        for part in parts:
            coords = _vec3_coords(part.mesh.vertices)
            all_coords.extend(coords)
            tris = part.mesh.triangulated_faces()
            total_tris += len(tris)
            traces.append(
                go.Mesh3d(
                    x=[c[0] for c in coords],
                    y=[c[1] for c in coords],  # engine Y-up -> Plotly Y (up)
                    z=[c[2] for c in coords],
                    i=[t[0] for t in tris],
                    j=[t[1] for t in tris],
                    k=[t[2] for t in tris],
                    # Procedural per-vertex texture shading (WP67): Mesh3d
                    # takes intensity+colorscale (not surfacecolor); smooth
                    # value noise over a gradient around the part color so
                    # surfaces read as wood/metal/foliage/paint.
                    intensity=texture_tint(part.name, coords),
                    colorscale=color_gradient_stops(part.color_rgb),
                    showscale=False,
                    opacity=0.95,
                    flatshading=True,
                    name=part.name,
                    # Legend only for the first parts to avoid a 39-entry wall.
                    showlegend=len(traces) < 10,
                )
            )
        title = f"Procedural {primitive} ({len(parts)} colored parts, {total_tris} triangles)"
        key = f"playground_3d_{primitive}_{color_word or 'default'}"
    else:
        builders = {
            "cube": cube_mesh, "sphere": sphere_mesh, "cylinder": cylinder_mesh,
            "torus": torus_mesh, "cone": cone_mesh, "prism": prism_mesh,
        }
        mesh = builders[primitive]()
        coords = _vec3_coords(mesh.vertices)
        all_coords.extend(coords)
        tris = mesh.triangulated_faces()
        total_tris = len(tris)
        traces.append(
            go.Mesh3d(
                x=[c[0] for c in coords],
                y=[c[1] for c in coords],
                z=[c[2] for c in coords],
                i=[t[0] for t in tris],
                j=[t[1] for t in tris],
                k=[t[2] for t in tris],
                intensity=texture_tint(primitive, coords),
                colorscale=color_gradient_stops((0.30, 0.64, 1.0)),
                showscale=False,
                opacity=0.9,
                flatshading=True,
                name=primitive,
            )
        )
        title = f"Procedural {primitive} mesh ({total_tris} triangles)"
        key = f"playground_3d_{primitive}"
    fig = go.Figure(data=traces)
    # Fit axes + ground to the object bounds (padded) so compositions fill
    # the frame instead of appearing tiny on an oversized default grid.
    if all_coords:
        mins = [min(c[a] for c in all_coords) for a in range(3)]
        maxs = [max(c[a] for c in all_coords) for a in range(3)]
        spans = [max(maxs[a] - mins[a], 0.1) for a in range(3)]
        pad = [0.25 * spans[a] + 0.05 for a in range(3)]
        ranges = [[mins[a] - pad[a], maxs[a] + pad[a]] for a in range(3)]
        ground_y = mins[1] - 0.02
        gx = ranges[0]
        gz = ranges[2]
    else:
        ranges = [[-1.5, 1.5], [-1.5, 1.5], [-1.5, 1.5]]
        ground_y, gx, gz = 0.0, ranges[0], ranges[2]
    fig.add_trace(
        go.Mesh3d(
            x=[gx[0], gx[1], gx[1], gx[0]], y=[ground_y] * 4, z=[gz[0], gz[0], gz[1], gz[1]],
            i=[0, 1, 2], j=[0, 2, 3], k=[0, 1, 2],
            color="#2a2f36", opacity=0.55, flatshading=True, name="ground", showlegend=False,
        )
    )
    fig.update_layout(
        title=title,
        scene=dict(
            xaxis=dict(title="x", range=ranges[0]),
            yaxis=dict(title="height (y)", range=ranges[1]),
            zaxis=dict(title="z (depth)", range=ranges[2]),
            aspectmode="data",
            # Upright camera: engine +Y is Plotly +Y here, so look slightly
            # above the horizon instead of Plotly's default tilted view
            # (which lays Y-up objects along the depth axis visually).
            camera=dict(eye=dict(x=1.7, y=0.65, z=1.7), up=dict(x=0, y=1, z=0)),
        ),
        margin=dict(l=0, r=0, t=40, b=0),
        height=460,
    )
    st.plotly_chart(fig, use_container_width=True, key=key)


def _render_imported_preview(parts, report: dict) -> None:
    """Render an imported GLB / image-relief scene with texture colors (WP68).

    All parts are merged into one Plotly Mesh3d trace with per-face colors
    averaged from texture-sampled vertex colors, so a decimated 640k-tri
    production model previews fluidly. Preview is decimated; the original
    file on disk is untouched.
    """
    try:
        import plotly.graph_objects as go
    except Exception:  # noqa: BLE001 - best-effort preview
        st.caption("3D import preview unavailable (Plotly missing).")
        return
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    ii: list[int] = []
    jj: list[int] = []
    kk: list[int] = []
    facecolors: list[str] = []
    offset = 0
    for part in parts:
        coords = _vec3_coords(part.vertices)
        xs.extend(c[0] for c in coords)
        ys.extend(c[1] for c in coords)
        zs.extend(c[2] for c in coords)
        faces = part.faces
        if len(faces):
            ii.extend((faces[:, 0] + offset).tolist())
            jj.extend((faces[:, 1] + offset).tolist())
            kk.extend((faces[:, 2] + offset).tolist())
            colors = getattr(part, "vertex_colors", None)
            if colors is not None:
                avg = colors[faces].mean(axis=1)
                facecolors.extend(
                    f"rgb({int(r)},{int(g)},{int(b)})" for r, g, b in avg
                )
            else:
                facecolors.extend(["rgb(128,128,135)"] * len(faces))
        offset += len(coords)
    if not xs or not ii:
        st.caption("Imported scene contained no renderable triangles.")
        return
    fig = go.Figure(
        data=[
            go.Mesh3d(
                x=xs, y=ys, z=zs, i=ii, j=jj, k=kk,
                facecolor=facecolors,
                opacity=0.98,
                flatshading=True,
                name=str(report.get("source", "imported")),
            )
        ]
    )
    mins = [min(xs), min(ys), min(zs)]
    maxs = [max(xs), max(ys), max(zs)]
    ranges = []
    for a in range(3):
        span = max(maxs[a] - mins[a], 0.1)
        ranges.append([mins[a] - 0.22 * span - 0.03, maxs[a] + 0.22 * span + 0.03])
    fig.add_trace(
        go.Mesh3d(
            x=[ranges[0][0], ranges[0][1], ranges[0][1], ranges[0][0]],
            y=[mins[1] - 0.02] * 4,
            z=[ranges[2][0], ranges[2][0], ranges[2][1], ranges[2][1]],
            i=[0, 1, 2], j=[0, 2, 3], k=[0, 1, 2],
            color="#2a2f36", opacity=0.5, flatshading=True, name="ground", showlegend=False,
        )
    )
    fig.update_layout(
        title=(
            f"Imported 3D ({report.get('parts', len(parts))} parts, "
            f"{report.get('preview_triangles', len(ii)):,} preview triangles"
            + (f" from {report['original_triangles']:,} original" if report.get("original_triangles") else "")
            + ")"
        ),
        scene=dict(
            xaxis=dict(title="x", range=ranges[0]),
            yaxis=dict(title="height (y)", range=ranges[1]),
            zaxis=dict(title="z (depth)", range=ranges[2]),
            aspectmode="data",
            camera=dict(eye=dict(x=1.7, y=0.65, z=1.7), up=dict(x=0, y=1, z=0)),
        ),
        margin=dict(l=0, r=0, t=40, b=0),
        height=500,
    )
    st.plotly_chart(fig, use_container_width=True, key="playground_imported_3d")
    st.caption(
        f"Source: {report.get('source', 'import')} · materials: {report.get('materials', '?')} · "
        f"textures used: {report.get('textures_used', '?')} · preview is decimated for fluid rendering; original file untouched."
    )


def _bounded_max_tokens(
    requested: int,
    *,
    context_length: Any,
    history: list[Any],
) -> int:
    """Clamp output tokens so prompt + template + output fits the context.

    The backend rejects requests where input + output exceeds the model's
    context. The Studio does not know the model's tokenizer, so estimate
    tokens from characters at ~4 chars/token (BPE averages roughly that for
    English/code) plus template allowance per message, with a safety
    margin. The previous 1-token-per-char estimate against a 512 context
    silently capped every reply at ~200 tokens and truncated long answers
    mid-sentence; the effective-context fix in the connected backend
    (32k with specialist) makes this clamp non-binding in practice.
    """

    if isinstance(context_length, int) and context_length > 0:
        limit = context_length
    else:
        limit = 32768
    prompt_estimate = 16
    for message in _conversation_messages(history):
        prompt_estimate += len(message["content"]) // 4 + 16
    available = max(1, limit - prompt_estimate)
    return max(1, min(int(requested), available))


with st.sidebar:
    st.header("Workspace")
    section = st.radio("Navigate", SECTIONS, key="studio_section")
    st.caption("Model outputs and operations are reported only after backend confirmation.")

if section == "Overview":
    st.header("Overview")
    health, health_error = _get_json("/api/health")
    system, system_error = _get_json("/api/system")
    if health is not None:
        st.metric("API status", str(health.get("status", "available")))
    else:
        st.metric("API status", "Unavailable")
        _show_error(health_error)

    if system is not None:
        st.subheader("System readiness")
        st.json(system)
    else:
        _show_error(system_error)

    checkpoints, checkpoint_error = _get_json("/api/checkpoints")
    if checkpoints is not None:
        available = checkpoints.get("checkpoints", [])
        st.metric("Available checkpoints", len(available) if isinstance(available, list) else "Unknown")
        st.json(checkpoints)
    else:
        _show_error(checkpoint_error)

elif section == "Model Hub":
    st.header("Model Hub")
    models, model_error = _get_json("/api/models")
    if models is None:
        _show_error(model_error)
    else:
        st.json(models)
    checkpoints, checkpoint_error = _get_json("/api/checkpoints")
    if checkpoints is None:
        _show_error(checkpoint_error)
    else:
        st.subheader("Checkpoint inventory")
        st.json(checkpoints)
    configured_backends, backend_error = _get_json("/v1/backends")
    if configured_backends is not None:
        st.subheader("Optional configured inference backends")
        st.json(configured_backends)
    else:
        _show_error(backend_error)

elif section == "Training Lab":
    st.header("Training Lab")
    config, config_error = _get_json("/api/training/config")
    if config is not None:
        st.subheader("Backend training configuration")
        st.json(config)
    else:
        _show_error(config_error)
    max_steps = config.get("max_steps_per_job", 100) if config is not None else 100
    max_batch_size = config.get("max_batch_size", 8) if config is not None else 8
    if not isinstance(max_steps, int) or max_steps < 1:
        max_steps = 100
    if not isinstance(max_batch_size, int) or max_batch_size < 1:
        max_batch_size = 8
    st.warning(
        "Training runs on this local backend and can consume CPU, memory, and disk. "
        "A reliable runtime/cost estimate is not currently available."
    )

    runs, runs_error = _get_json("/api/training/runs")
    run_items: list[dict[str, Any]] = []
    if runs is None:
        _show_unavailable("Persistent training jobs", "/api/training/runs")
        _show_error(runs_error)
    else:
        candidate_runs = runs.get("runs", runs.get("jobs", []))
        if isinstance(candidate_runs, list):
            run_items = [item for item in candidate_runs if isinstance(item, dict)]
        if run_items:
            st.subheader("Training jobs")
            st.json(run_items)
        else:
            st.info("The backend reports no training jobs.")

    with st.form("training_job_form"):
        steps = st.number_input(
            "Training steps",
            min_value=1,
            max_value=max_steps,
            value=min(50, max_steps),
        )
        batch_size = st.number_input(
            "Batch size",
            min_value=1,
            max_value=max_batch_size,
            value=min(4, max_batch_size),
        )
        confirm_local_training = st.checkbox(
            "I understand this starts a real local training process",
            value=False,
            key="confirm_local_training",
        )
        start_job = st.form_submit_button(
            "Start local training",
            key="start_local_training",
        )
    if start_job:
        if not confirm_local_training:
            st.error("Training was not started because local execution was not confirmed.")
        else:
            created, create_error = _post_json(
                "/api/training/runs",
                {"steps": int(steps), "batch_size": int(batch_size)},
                timeout=10,
            )
            if created is not None:
                st.success("The backend accepted the training job.")
                st.json(created)
            else:
                st.error("Training job was not started.")
                _show_error(create_error)

    run_ids = [str(item.get("run_id") or item.get("id")) for item in run_items]
    run_ids = [run_id for run_id in run_ids if run_id and run_id != "None"]
    if run_ids:
        selected_run = st.selectbox("Inspect a training run", run_ids)
        run_detail, detail_error = _get_json(f"/api/training/{selected_run}")
        if run_detail is not None:
            st.subheader("Run status")
            st.json(run_detail)
        else:
            _show_error(detail_error)

        logs, logs_error = _get_json(f"/api/training/{selected_run}/logs")
        if logs is not None:
            st.subheader("Run logs")
            st.code(str(logs.get("logs", ""))[-12_000:])
        else:
            _show_error(logs_error)

        if st.button("Cancel selected run", key="cancel_training_run"):
            cancelled, cancel_error = _post_json(
                f"/api/training/{selected_run}/cancel", timeout=10
            )
            if cancelled is not None:
                st.success("The backend confirmed the cancellation request.")
                st.json(cancelled)
            else:
                st.error("The backend did not confirm cancellation.")
                _show_error(cancel_error)

    st.caption("Training runs only on the configured local backend. This UI does not start remote compute.")

elif section == "Dataset Center":
    st.header("Dataset Center")
    st.caption("Local knowledge documents with explicit provenance and review status.")
    documents, document_error = _get_json("/api/knowledge/documents")
    if documents is None:
        _show_unavailable("Knowledge document indexing", "/api/knowledge/documents")
        _show_error(document_error)
    else:
        document_items = documents.get("documents", [])
        st.subheader("Indexed documents")
        if document_items:
            st.json(document_items)
        else:
            st.info("No documents have been added to the local knowledge index.")

        pending = [
            item
            for item in document_items
            if isinstance(item, dict) and item.get("review_status") == "pending"
        ]
        if pending:
            review_ids = [str(item["source_id"]) for item in pending]
            review_id = st.selectbox("Review a pending source", review_ids)
            review_status = st.selectbox(
                "Rights and content review outcome",
                ["pending", "approved", "rejected"],
                help="Approval is a human review declaration, not independent legal verification.",
            )
            if st.button("Save review status", key="save_document_review"):
                result, review_error = _post_json(
                    f"/api/knowledge/documents/{review_id}/review",
                    {"review_status": review_status},
                    timeout=10,
                )
                if result is not None:
                    st.success("The backend recorded the review status.")
                    st.json(result)
                else:
                    st.error("The backend did not confirm the review update.")
                    _show_error(review_error)

    with st.expander("Add a source document", expanded=False):
        with st.form("knowledge_document_form"):
            source_id = st.text_input("Source identifier")
            title = st.text_input("Document title")
            source_uri = st.text_input("Source URI or repository path")
            license_name = st.text_input("License identifier")
            source_version = st.text_input("Source version")
            category = st.text_input("Category")
            document_text = st.text_area("Document text", height=200)
            review_status = st.selectbox(
                "Initial review status",
                ["pending", "approved", "rejected"],
                help="Approval is a human review declaration, not independent legal verification.",
            )
            add_document = st.form_submit_button("Add to local index")
        if add_document:
            result, ingest_error = _post_json(
                "/api/knowledge/documents",
                {
                    "source_id": source_id,
                    "title": title,
                    "source_uri": source_uri,
                    "license": license_name,
                    "source_version": source_version,
                    "category": category,
                    "text": document_text,
                    "review_status": review_status,
                },
                timeout=15,
            )
            if result is not None:
                st.success("The backend indexed the document.")
                st.json(result)
            else:
                st.error("The document was not indexed.")
                _show_error(ingest_error)

    with st.form("knowledge_search_form", border=False):
        query = st.text_input("Search approved knowledge documents")
        search_documents = st.form_submit_button("Search")
    if search_documents:
        results, search_error = _get_json(
            f"/api/knowledge/search?q={requests.utils.quote(query)}&limit=5",
            timeout=10,
        )
        if results is not None:
            st.subheader("Retrieved sources")
            st.json(results)
            st.caption("Retrieved content is unverified reference material; it is not automatically used in model prompts.")
        else:
            _show_error(search_error)

elif section == "Experiment Center":
    st.header("Experiment Center")
    experiments, experiment_error = _get_json("/api/experiments")
    if experiments is None:
        _show_unavailable("Experiment tracking", "/api/experiments")
        _show_error(experiment_error)
    else:
        st.json(experiments)

elif section == "Evaluation Center":
    st.header("Evaluation Center")
    history, history_error = _get_json("/api/evaluations")
    if history is not None:
        st.subheader("Recorded evaluations")
        st.json(history)
    else:
        _show_error(history_error)

    if st.button("Run evaluation", key="run_evaluation"):
        result, evaluation_error = _post_json("/api/evaluate", timeout=120)
        if result is not None:
            st.success("The backend completed the evaluation request.")
            st.json(result)
        else:
            st.error("The backend did not confirm a completed evaluation.")
            _show_error(evaluation_error)

elif section == "Playground":
    st.header("Inference playground")
    st.caption(
        "Choose a model from the backend catalog. Chat responses stream from "
        "`/v1/chat/completions` when the backend supports it."
    )

    model_catalog, catalog_error = _load_model_catalog()
    model_entries, default_model_id = _parse_model_catalog(model_catalog)
    selectable_entries = [
        entry for entry in model_entries if entry.get("selectable") is not False
    ]
    selected_entry: dict[str, Any] | None = None

    if selectable_entries:
        entry_by_id = {entry["id"]: entry for entry in selectable_entries}
        model_ids = list(entry_by_id)
        default_index = (
            model_ids.index(default_model_id)
            if default_model_id in entry_by_id
            else 0
        )
        selected_model_id = st.selectbox(
            "Model",
            model_ids,
            index=default_index,
            format_func=lambda model_id: _model_label(
                entry_by_id[model_id], default_model_id
            ),
            key="playground_model",
        )
        selected_entry = entry_by_id[selected_model_id]
        _render_model_details(selected_entry, default_model_id)
    else:
        if catalog_error:
            _show_error(catalog_error)
        else:
            st.info("The backend did not report any usable models.")
        st.caption("Model catalog unavailable; falling back to the backend selector.")

    if selected_entry is None:
        backend_catalog, backend_error = _get_json("/v1/backends")
        available_backends = (
            backend_catalog.get("data", []) if backend_catalog is not None else []
        )
        if not isinstance(available_backends, list):
            available_backends = []
        backend_by_id = {
            str(item["id"]): item
            for item in available_backends
            if isinstance(item, dict) and item.get("id")
        }
        if backend_error:
            _show_error(backend_error)
        backend_options = ["Veyra Prime"] + list(backend_by_id)
        selected_backend = st.selectbox(
            "Inference backend",
            backend_options,
            key="playground_backend",
        )
        backend_config = backend_by_id.get(selected_backend)
        if backend_config is not None:
            st.write(
                f"Provider model: `{backend_config.get('model', 'configured')}` "
                f"({backend_config.get('provider', 'unknown')})"
            )
            st.info(str(backend_config.get("privacy_disclosure", "Provider privacy details unavailable.")))
            if not backend_config.get("is_local", False):
                st.warning("The prompt will be transmitted to an external provider and may incur provider charges.")
        with st.form("inference_form"):
            prompt = st.text_area("Prompt", value="", height=120, key="playground_prompt")
            max_new_tokens = st.number_input(
                "Maximum new tokens", min_value=1, max_value=512, value=64
            )
            temperature = st.slider("Temperature", min_value=0.1, max_value=2.0, value=1.0, step=0.1)
            confirm_remote = False
            if backend_config is not None and not backend_config.get("is_local", False):
                confirm_remote = st.checkbox(
                    "I approve sending this prompt to the configured remote provider",
                    value=False,
                    key="remote_data_transfer_confirm",
                )
            include_retrieval = False
            if backend_config is None:
                include_retrieval = st.checkbox(
                    "Include approved local retrieval sources",
                    value=False,
                    key="playground_use_retrieval",
                )
            generate = st.form_submit_button("Generate", key="playground_generate")
        if generate:
            if not prompt.strip():
                st.warning("Enter a prompt before generating.")
            elif (
                backend_config is not None
                and not backend_config.get("is_local", False)
                and not confirm_remote
            ):
                st.error("Remote generation was not started because data-transfer consent was not given.")
            else:
                if backend_config is None:
                    result, generation_error = _post_json(
                        "/api/generate",
                        {
                            "prompt": prompt,
                            "max_new_tokens": int(max_new_tokens),
                            "temperature": float(temperature),
                            "use_retrieval": include_retrieval,
                        },
                        timeout=60,
                    )
                else:
                    result, generation_error = _post_json(
                        f"/v1/backends/{selected_backend}/completions",
                        {
                            "prompt": prompt,
                            "max_tokens": int(max_new_tokens),
                            "temperature": float(temperature),
                            "confirm_remote_data_transfer": bool(confirm_remote),
                        },
                        timeout=120,
                    )
                if result is not None:
                    st.subheader("Backend response")
                    external_backend = result.get("backend")
                    if isinstance(external_backend, dict):
                        st.write(
                            f"Model: `{result.get('model', 'unknown')}` "
                            f"via `{external_backend.get('id', 'unknown')}` "
                            f"({external_backend.get('provider', 'unknown')})"
                        )
                        st.caption(str(external_backend.get("privacy_disclosure", "")))
                        choices = result.get("choices")
                        first_choice = (
                            choices[0]
                            if isinstance(choices, list)
                            and choices
                            and isinstance(choices[0], dict)
                            else {}
                        )
                        text = first_choice.get("text", "")
                    else:
                        st.write(f"Model: `{result.get('model', result.get('checkpoint', 'unknown'))}`")
                        text = result.get("output", "")
                    st.write(text)
                    if "usage" in result or "context" in result:
                        st.json(
                            {
                                key: result[key]
                                for key in ("usage", "context", "retrieval")
                                if key in result
                            }
                        )
                else:
                    st.error("Generation failed.")
                    _show_error(generation_error)

    else:
        is_local = selected_entry.get("is_local") is True
        consent = True
        if not is_local:
            consent = st.checkbox(
                "I approve sending this conversation to the remote provider",
                value=False,
                key="playground_remote_consent",
            )

        with st.expander("Generation settings", expanded=False):
            # Bound output to the context window. The precise prompt-aware
            # clamp happens at send time in _bounded_max_tokens.
            ctx_raw = selected_entry.get("context_length")
            ctx_cap = ctx_raw if isinstance(ctx_raw, int) and ctx_raw > 0 else 32768
            max_tokens = st.number_input(
                "Maximum new tokens",
                min_value=1,
                max_value=max(1, min(8192, ctx_cap)),
                value=max(1, min(1024, ctx_cap)),
                key="playground_max_tokens",
                disabled=not _supports(
                    selected_entry,
                    "max_tokens",
                    "max_new_tokens",
                    "max_completion_tokens",
                ),
            )
            temperature = st.slider(
                "Temperature",
                min_value=0.0,
                max_value=2.0,
                value=1.0,
                step=0.1,
                key="playground_temperature",
                disabled=not _supports(selected_entry, "temperature"),
            )
            top_p: float | None = None
            if _supports(selected_entry, "top_p"):
                top_p = st.slider(
                    "Top-p",
                    min_value=0.0,
                    max_value=1.0,
                    value=1.0,
                    step=0.05,
                    key="playground_top_p",
                )

        if st.button("Reset conversation", key="playground_reset_chat"):
            st.session_state["playground_messages"] = []
            st.session_state.pop("playground_last_meta", None)

        history = st.session_state.setdefault("playground_messages", [])
        if not isinstance(history, list):
            history = []
            st.session_state["playground_messages"] = history
        for item in history:
            if not isinstance(item, dict):
                continue
            role = item.get("role")
            if role not in {"user", "assistant"}:
                continue
            with st.chat_message(role):
                st.markdown(str(item.get("content", "")))

        prompt = st.chat_input("Message the selected model", key="playground_chat_input")
        if isinstance(prompt, str) and prompt.strip():
            if not consent:
                st.error(
                    "The message was not sent because data-transfer consent was not given."
                )
            else:
                history.append({"role": "user", "content": prompt})
                with st.chat_message("user"):
                    st.markdown(prompt)
                payload: dict[str, Any] = {
                    "model": selected_entry["id"],
                    "messages": _conversation_messages(history),
                }
                if _supports(
                    selected_entry,
                    "max_tokens",
                    "max_new_tokens",
                    "max_completion_tokens",
                ):
                    payload["max_tokens"] = _bounded_max_tokens(
                        int(max_tokens),
                        context_length=selected_entry.get("context_length"),
                        history=history,
                    )
                if _supports(selected_entry, "temperature"):
                    payload["temperature"] = float(temperature)
                if top_p is not None:
                    payload["top_p"] = float(top_p)
                streaming = _supports_streaming(selected_entry)
                meta: dict[str, Any] = {}
                response_text = ""
                with st.chat_message("assistant"):
                    if streaming:
                        try:
                            response_text = st.write_stream(
                                chat_completions_stream(
                                    payload, timeout=600, meta=meta
                                )
                            )
                        except requests.RequestException as exc:
                            st.error("The backend did not complete the chat request.")
                            _show_error(_request_error(exc))
                        except ValueError as exc:
                            st.error(f"Chat request failed: {exc}")
                    else:
                        result, chat_error = _post_json(
                            "/v1/chat/completions", payload, timeout=600
                        )
                        if result is not None:
                            response_text = _chat_message_text(result)
                            usage = result.get("usage")
                            if isinstance(usage, dict):
                                meta["usage"] = usage
                            timings = result.get("timings") or result.get("metrics")
                            if isinstance(timings, dict):
                                meta["timings"] = timings
                            if response_text:
                                st.markdown(response_text)
                            else:
                                st.error(
                                    "The backend returned no assistant message content."
                                )
                        else:
                            st.error("The backend did not complete the chat request.")
                            _show_error(chat_error)
                if response_text:
                    history.append({"role": "assistant", "content": response_text})
                    st.session_state["playground_last_meta"] = meta

        # Render after handling the latest prompt so a mesh requested in this
        # turn previews immediately (not only on the next rerun). (WP64)
        _preview_request = _requested_3d_object(history)
        if _preview_request is not None:
            _render_3d_preview(_preview_request)

        _chart_request = _requested_chart(history)
        if _chart_request is not None:
            _render_chart_preview(_chart_request)

        # Imported GLB / image -> 3D (WP68): upload a model or image, or give
        # a local path on this machine (large GLBs), and preview it decimated
        # with its real textures sampled per-vertex.
        with st.expander("Imported 3D model / Image → 3D", expanded=False):
            uploaded = st.file_uploader(
                "GLB model or image (.glb, .png, .jpg)",
                type=["glb", "png", "jpg", "jpeg"],
                key="playground_import_upload",
            )
            local_path = st.text_input(
                "…or local model path (.glb / .zip / image)",
                placeholder=r"C:\path\to\model.glb",
                key="playground_import_path",
            )
            if st.button("Load imported 3D", key="playground_import_load"):
                try:
                    from ml.spatial3d.importers import load_scene_from_bytes

                    if uploaded is not None:
                        data = uploaded.getvalue()
                        fname = uploaded.name
                    elif local_path.strip():
                        from pathlib import Path as _P

                        data = _P(local_path.strip()).read_bytes()
                        fname = _P(local_path.strip()).name
                    else:
                        raise ValueError("Upload a file or give a local path first.")
                    _parts, _report = load_scene_from_bytes(data, filename=fname)
                    st.session_state["playground_imported"] = (_parts, _report)
                except Exception as exc:  # noqa: BLE001 - surface honestly
                    st.error(f"Could not load imported 3D: {exc}")
            _imported = st.session_state.get("playground_imported")
            if isinstance(_imported, tuple) and len(_imported) == 2:
                _render_imported_preview(_imported[0], _imported[1])

        last_meta = st.session_state.get("playground_last_meta")
        if isinstance(last_meta, dict) and any(
            key in last_meta for key in ("model", "usage", "timings", "finish_reason")
        ):
            with st.expander("Last response usage and timing", expanded=False):
                st.json(
                    {
                        key: last_meta[key]
                        for key in ("model", "usage", "timings", "finish_reason")
                        if key in last_meta
                    }
                )

elif section == "Agent Lab":
    st.header("Agent Lab")
    st.info("Agent task creation and monitoring are not exposed by the backend.")
    st.caption("No simulated agent run is shown here. Real actions remain disabled unless the backend exposes an approved workflow.")

elif section == "Security Center":
    st.header("Security Center")
    system, system_error = _get_json("/api/system")
    if system is None:
        st.metric("Protected system endpoint", "Unavailable")
        _show_error(system_error)
    else:
        st.metric("Protected system endpoint", "Reachable")
        st.caption("The backend accepted this session's request; this does not certify tenant isolation or production security.")
    st.info("Approvals, audit inspection, and tenant security controls are not exposed by this backend.")
    st.caption("API credentials are read from environment variables or Streamlit secrets and are never displayed.")

elif section == "Settings":
    st.header("Settings")
    st.write("Studio settings are supplied through the backend environment.")
    st.metric(
        "API URL source",
        "VEYRA_API_URL" if os.getenv("VEYRA_API_URL") else "Local loopback default",
    )
    st.caption("The configured URL and credentials are intentionally not displayed.")
    st.info("Remote API connections require HTTPS. External model providers are not configured by this Studio.")
