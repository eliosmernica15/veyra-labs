#!/usr/bin/env python3
"""Veyra Studio — research & operations environment (ASCEND-5 §9).

Every metric comes from the live backend (or local files) — no fake
charts, no simulated training. The agent workspace no longer calls
``authorize_action`` programmatically on page load (audit gap): an
action is proposed on button click, approved only on a second explicit
button click, and its receipt is consumed in a no-side-effect demonstration.
``AGENT_AUTONOMOUS_EXECUTION`` remains False throughout.
"""
from __future__ import annotations

import os
from pathlib import Path

import requests
import streamlit as st

from apps.studio.api_cache import read_status

API = os.getenv("VEYRA_BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(page_title="Veyra Studio", layout="wide")
st.title("Veyra Studio — ASCEND-6")


def _api_headers() -> dict:
    key = os.getenv("VEYRA_API_KEY")
    return {"Authorization": f"Bearer {key}"} if key else {}


def api_get(path: str, timeout: int = 10):
    def fetch():
        try:
            r = requests.get(f"{API}{path}", timeout=timeout, headers=_api_headers())
            return r.json() if r.status_code == 200 else {"error": f"{r.status_code}: {r.text[:300]}"}
        except Exception as exc:
            return {"error": f"backend unreachable at {API}: {exc}"}
    # Per-session only; read_status excludes user data and never caches failures.
    cache = st.session_state.setdefault("_status_cache", {})
    return read_status(cache, path, fetch)



def uuid4_short() -> str:
    import uuid
    return uuid.uuid4().hex[:8]


def api_post(path: str, payload: dict | None = None, timeout: int = 60):
    try:
        r = requests.post(f"{API}{path}", json=payload or {}, timeout=timeout, headers=_api_headers())
        return (r.json() if r.status_code == 200 else {"error": f"{r.status_code}: {r.text[:500]}"}), r.status_code
    except Exception as exc:
        return {"error": f"backend unreachable at {API}: {exc}"}, 0


TAB_NAMES = ["Overview", "Model Registry", "Architecture", "Training", "Datasets",
             "Tokenizer", "Reasoning Eval", "Mathematics", "Coding Eval", "Multimodal",
             "Benchmark Comparison", "Inference Playground", "Memory", "Agent Workspace",
             "Logs", "Hardware", "Configuration", "Security", "3D & CAD"]
tabs = st.tabs(TAB_NAMES)

with st.sidebar:
    st.header("System (backend)")
    if st.button("Refresh status panels"):
        st.session_state.pop("_status_cache", None)
    st.caption("Status panels are cached for up to 15 seconds per session.")
    st.json(api_get("/api/system", timeout=5))

# 1 ---------------------------------------------------------------- Overview
with tabs[0]:
    st.subheader("Overview")
    st.write("Veyra Prime research platform. Native-model capability is "
             "smoke-scale and reported honestly; deterministic tools carry "
             "exact workloads. See Security tab for invariants.")
    checkpoints = api_get("/api/checkpoints").get("checkpoints", [])
    registry = api_get("/api/registry")
    col1, col2, col3 = st.columns(3)
    col1.metric("Checkpoints on disk", len([c for c in checkpoints if "error" not in c]))
    col2.metric("Registry models", registry.get("summary", {}).get("total", "n/a"))
    col3.metric("Native registry records", registry.get("summary", {}).get("by_origin", {}).get("veyra-native", "n/a"))
    for cp in checkpoints[:6]:
        st.code(f"{cp.get('path')}  step={cp.get('step')} arch={cp.get('arch_version')} sha256={(cp.get('sha256') or '')[:16]}…"
                if "error" not in cp else f"{cp.get('path')} ERROR {cp.get('error')}")

# 2 ---------------------------------------------------------------- Registry
with tabs[1]:
    st.subheader("Model Registry (lineage is explicit)")
    data = api_get("/api/registry")
    st.json(data.get("summary", data))
    for m in data.get("models", []):
        with st.expander(f"{m['model_id']} — {m['status']} ({m['origin']})"):
            st.json({k: m[k] for k in ("name", "publisher", "architecture_version", "parameter_count",
                                       "license", "sha256", "local_path", "known_limitations") if k in m})

# 3 ---------------------------------------------------------------- Architecture
with tabs[2]:
    st.subheader("Architecture")
    st.write("**Legacy (veyra-legacy-v1):** learnable positions, LayerNorm/GELU — preserved for historical checkpoints.")
    st.write("**VeyraPrimeV2 (veyra-v2):** RoPE actually applied, RMSNorm, SwiGLU, Grouped-Query Attention, "
             "scaled-dot-product attention, KV cache, seeded deterministic decoding (`ml/models/transformer_v2.py`).")
    arch = api_get("/api/checkpoints").get("checkpoints", [])
    st.json([{"path": c.get("path"), "arch": c.get("arch_version"), "vocab": c.get("vocab_size"),
              "context": c.get("context_length")} for c in arch if "error" not in c])

# 4 ---------------------------------------------------------------- Training
with tabs[3]:
    st.subheader("Training")
    st.json(api_get("/api/training/config"))
    st.write("Warmup-cosine LR, gradient accumulation, anomaly monitoring (NaN/grad/EOS-collapse) and "
             "exclusive checkpointing are available via `ml/training/train_loop.py` / `train_v2.py`. No simulated progress is shown here — run a job to produce real artifacts.")
    if st.button("Run evaluation on loaded checkpoint"):
        result, code = api_post("/api/evaluate", timeout=180)
        st.json(result) if code == 200 else st.error(str(result))

# 5 ---------------------------------------------------------------- Datasets
with tabs[4]:
    st.subheader("Datasets")
    manifest = Path("datasets/source_research_manifest.json")
    if manifest.exists():
        st.json(__import__("json").loads(manifest.read_text()))
    processed = sorted(Path("datasets/processed").glob("*")) if Path("datasets/processed").exists() else []
    st.write(f"Processed artifacts on disk: {len(processed)}")
    for p in processed[:20]:
        st.code(f"{p.name}  ({p.stat().st_size} bytes)")

# 6 ---------------------------------------------------------------- Tokenizer
with tabs[5]:
    st.subheader("Tokenizer")
    text = st.text_input("Probe text:", value="The quick brown fox jumps over the lazy dog.")
    if st.button("Round-trip probe"):
        try:
            from ml.tokenizer.train_tokenizer import load_tokenizer
            tok = load_tokenizer(Path("datasets/processed/tokenizer.json"))
            decoded = tok.decode(tok.encode(text, add_special_tokens=False).ids)
            st.code(f"decoded: {decoded!r}\nexact: {decoded == text}  (leading-space = ByteLevel prefix, documented)")
            st.write(f"vocab size: {tok.get_vocab_size()}")
        except Exception as exc:
            st.error(str(exc))

# 7 ---------------------------------------------------------------- Reasoning
with tabs[6]:
    st.subheader("Reasoning Evaluation (native channel)")
    prompt = st.text_area("Reasoning prompt:", value="What is 2 x 2? Explain briefly.")
    if st.button("Ask native model"):
        result, code = api_post("/api/generate", {"prompt": prompt, "max_new_tokens": 32, "temperature": 0.0})
        st.code(str(result.get("output", result))) if code == 200 else st.error(str(result))
    st.caption("Native reasoning quality is bounded by checkpoint training; tool-assisted channels are separate tabs.")

# 8 ---------------------------------------------------------------- Mathematics
with tabs[7]:
    st.subheader("Mathematics (deterministic tool channel)")
    q = st.text_input("Math question:", value="What is 847 x 936?")
    if st.button("Solve exactly"):
        result, code = api_post("/api/math/solve", {"text": q})
        st.json(result) if code == 200 else st.error(str(result))
    if st.button("Run tool-assisted math benchmark (seeded unseen operands)"):
        result, code = api_post("/api/benchmarks/math", {"seed": 12345})
        st.json(result) if code == 200 else st.error(str(result))
    st.write("**Science and units**")
    science_q = st.text_input("Science question:", value="convert 100 km/h to m/s")
    if st.button("Compute science result"):
        result, code = api_post("/api/science/solve", {"text": science_q})
        st.json(result) if code == 200 else st.error(str(result))
    st.caption("Numerical estimates and CAS results are not formal proofs. Lean, Z3 and Isabelle are not run implicitly.")

# 9 ---------------------------------------------------------------- Coding
with tabs[8]:
    st.subheader("Coding (fail-closed isolated execution)")
    st.caption("Linux namespace isolation is required; unsupported hosts return unavailable rather than running code without isolation.")
    code_text = st.text_area("Python code:", value="def add(a, b):\n    return a + b\n", height=140)
    tests = st.text_area("Optional test harness appended:", value="assert add(2, 3) == 5\n", height=80)
    if st.button("Execute in sandbox"):
        result, code_ = api_post("/api/code/run", {"code": code_text, "test_code": tests or None, "timeout_seconds": 10})
        st.json(result) if code_ == 200 else st.error(str(result))

# 10 --------------------------------------------------------------- Multimodal
with tabs[9]:
    st.subheader("Multimodal inspection")
    st.write("Deterministic inspection works today. VLM, ASR and image models in the catalog are research "
             "candidates only; no specialist model is loaded or evaluated through this interface.")
    st.json(api_get("/api/foundations").get("specialists", []))

# 11 --------------------------------------------------------------- Benchmarks
with tabs[10]:
    st.subheader("Benchmark Comparison — native vs tool-assisted (never blended)")
    if st.button("Native consistency suite (20 repeats, greedy)"):
        with st.spinner("Running 20x repeated generations..."):
            result, code = api_post("/api/benchmarks/consistency", {"repeats": 20}, timeout=600)
        if code == 200:
            st.metric("Native mean exact correctness", round(result.get("mean_exact_correctness", 0), 3))
            st.metric("Native mean consistency", round(result.get("mean_consistency", 0), 3))
            st.json({k: result[k] for k in ("repeats", "questions", "mean_invalid_rate") if k in result})
        else:
            st.error(str(result))
    if st.button("Tool-assisted math benchmark"):
        result, code = api_post("/api/benchmarks/math", {"seed": 12345})
        st.json(result) if code == 200 else st.error(str(result))

# 12 --------------------------------------------------------------- Playground
with tabs[11]:
    st.subheader("Inference Playground (unified router)")
    prompt = st.text_input("Prompt:", value="What is 12 x 13?")
    temperature = st.slider("Temperature (0 = greedy)", 0.0, 2.0, 0.0, 0.1)
    seed = st.number_input("Seed (reproducibility)", value=42, step=1)
    if st.button("Send via router"):
        result, code = api_post("/api/chat", {"prompt": prompt, "temperature": temperature, "seed": int(seed)})
        if code == 200:
            st.success(f"channel: {result.get('channel')} | provenance: {result.get('provenance')}")
            st.code(str(result.get("answer", "")))
            st.json(result.get("route", {}))
        else:
            st.error(str(result))

# 13 --------------------------------------------------------------- Memory
with tabs[12]:
    st.subheader("Memory (scoped, user-controlled)")
    scope = st.selectbox("Scope", ["conversation", "project", "knowledge", "task", "user"])
    owner = st.text_input("Owner id:", value="default")
    key = st.text_input("Key:", value="preferred_language")
    content = st.text_input("Content:", value="Python")
    consent = st.checkbox("I consent to storing this memory", value=False)
    if st.button("Remember"):
        if not consent:
            st.warning("Confirm consent before storing memory.")
        result, code = api_post("/api/memory", {"scope": scope, "owner_id": owner, "key": key, "content": content, "consent": consent}) if consent else ({"error": "consent required"}, 0)
        st.json(result) if code == 200 else st.error(str(result))
    query = st.text_input("Search memory:", value="language preference")
    if st.button("Search"):
        result, code = api_post("/api/memory/search", {"query": query, "owner_id": owner})
        st.json(result) if code == 200 else st.error(str(result))

# 14 --------------------------------------------------------------- Agent
with tabs[13]:
    st.subheader("Agent Workspace — approval-gated, never autonomous")
    try:
        from agent.core.config import AGENT_AUTONOMOUS_EXECUTION, AGENT_MOCK_ONLY, AGENT_PERMISSION_LEVEL
        st.warning(f"AGENT_AUTONOMOUS_EXECUTION = {AGENT_AUTONOMOUS_EXECUTION} (invariant) | "
                   f"MOCK_ONLY = {AGENT_MOCK_ONLY} | permission = {AGENT_PERMISSION_LEVEL}")
    except Exception as exc:
        st.error(str(exc))
    goal = st.text_input("Goal (plan only — execution of side effects stays approval-gated):",
                         value="What is 847 x 936?")
    plan_owner = st.text_input("User-memory owner for this plan:", value="default", key="plan_memory_owner")
    st.caption("Memory steps search this owner's user scope only; owner IDs are not authentication.")
    if st.button("Create plan"):
        result, code = api_post("/api/orchestrator/plan", {"goal": goal})
        st.json(result) if code == 200 else st.error(str(result))
    checkpoint_enabled = st.checkbox("Save local plan checkpoints (may contain the goal)", value=False)
    if st.button("Run read/compute-only plan"):
        result, code = api_post("/api/orchestrator/run", {"goal": goal, "checkpoint": checkpoint_enabled, "owner_id": plan_owner})
        if code == 200:
            st.json(result)
            if result.get("checkpoints"):
                st.session_state.last_plan_checkpoint = result["checkpoints"][-1]
        else:
            st.error(str(result))
    checkpoint_id = st.text_input("Checkpoint ID to resume", value=st.session_state.get("last_plan_checkpoint", ""))
    if st.button("Resume selected plan explicitly"):
        result, code = api_post("/api/orchestrator/resume", {"checkpoint_id": checkpoint_id, "confirm_resume": True, "owner_id": plan_owner})
        st.json(result) if code == 200 else st.error(str(result))
    st.caption("Checkpoints detect accidental corruption, not malicious tampering. Resume never approves side effects.")
    st.write("---")
    st.write("**Action approval flow (explicit human clicks only):**")
    st.caption("1) Propose → creates a pending approval bound to the exact action. "
               "2) Approve (your click, your name) → receipt issued. 3) Execute → consumes the receipt. "
               "Nothing is approved on page load.")
    action_desc = st.text_input("Proposed action description:", value="read_file demo (sandboxed tools demo)")
    if "pending_approval_id" not in st.session_state:
        st.session_state.pending_approval_id = None
    if st.button("1. Propose action"):
        try:
            from agent.core.approval_system import ApprovalSystem
            if "approval_system" not in st.session_state:
                st.session_state.approval_system = ApprovalSystem()
            system = st.session_state.approval_system
            binding = {"task_id": "studio", "description": action_desc, "details": {}}
            req = system.request_approval(f"studio-{uuid4_short()}", action_desc, "restricted",
                                          "Studio human-initiated proposal", action_binding=binding)
            st.session_state.pending_approval_id = req["approval_id"]
            st.session_state.pending_binding = binding
            st.session_state.approved = False
            st.success(f"Proposed. approval_id={st.session_state.pending_approval_id} (status pending)")
        except Exception as exc:
            st.error(str(exc))
    if st.session_state.get("pending_approval_id"):
        approver = st.text_input("Approved by (your name/id):", value="studio-user")
        if st.button("2. Approve as human"):
            try:
                system = st.session_state.approval_system
                grant = system.approve_action(st.session_state.pending_approval_id, approver,
                                              "Approved in Studio by explicit button click")
                st.session_state.approved = grant.get("approved") is True
                if st.session_state.approved:
                    st.success(f"Approval: {grant}")
                else:
                    st.error(f"Approval not granted: {grant.get('reason', 'unknown reason')}")
            except Exception as exc:
                st.error(str(exc))
        if st.session_state.get("approved"):
            if st.button("3. Execute with receipt (consumes approval)"):
                try:
                    system = st.session_state.approval_system
                    consumed = system.consume_approval(st.session_state.pending_approval_id, st.session_state.pending_binding)
                    if consumed:
                        st.info("Receipt consumed. This is a demonstration only; Studio performed no file or terminal action.")
                    else:
                        st.error("Receipt was expired, already consumed, or did not match this action. Nothing was executed.")
                    st.session_state.approved = False
                    st.session_state.pending_approval_id = None
                except Exception as exc:
                    st.error(str(exc))


# 15 --------------------------------------------------------------- Logs
with tabs[14]:
    st.subheader("Logs / Audit")
    st.json(api_get("/api/evaluations"))
    st.caption("Agent audit chains are verifiable via agent.core.audit_crypto; training artifacts land in checkpoints/ exclusively (never overwritten).")

# 16 --------------------------------------------------------------- Hardware
with tabs[15]:
    st.subheader("Hardware (detected, live)")
    st.json(api_get("/api/hardware"))

# 17 --------------------------------------------------------------- Configuration
with tabs[16]:
    st.subheader("Configuration")
    st.json(api_get("/api/training/config"))
    st.code(f"backend: {API}\ncheckpoint_dir: {os.getenv('VEYRA_CHECKPOINT_DIR', 'checkpoints')}")

# 18 --------------------------------------------------------------- Security
with tabs[17]:
    st.subheader("Security posture")
    try:
        from agent.core.config import AGENT_AUTONOMOUS_EXECUTION
        st.metric("AGENT_AUTONOMOUS_EXECUTION", str(AGENT_AUTONOMOUS_EXECUTION))
    except Exception as exc:
        st.error(str(exc))
    st.write("- Approval receipts are bound to the exact action and single-use.")
    st.write("- Checkpoint loads use weights_only=True; safetensors preferred.")
    st.write("- API binds 127.0.0.1 by default; Bearer key required when VEYRA_API_KEY is set.")
    st.write("- Code execution requires Linux user/mount/PID/network isolation, bounded scratch storage, dropped capabilities and resource limits; it fails closed if unavailable.")
    st.write("- Namespace isolation is not a VM; use stronger isolation for adversarial multi-tenant deployments.")
    st.write("- Memory rejects apparent secrets; retrieval returns attributed evidence only.")
    st.caption("Model reload is not exposed through this Studio interface.")


# 19 --------------------------------------------------------------- 3D & CAD
with tabs[18]:
    import base64
    from apps.studio.viewer import viewer_html

    st.subheader("3D & CAD — inspectable procedural geometry")
    st.caption("Offline Three.js viewer. Drag to orbit, scroll to zoom. Geometry is procedural; no 3D foundation model is loaded.")
    left, right = st.columns([2, 1])
    with right:
        primitive = st.selectbox("Primitive", ["cube", "sphere", "cylinder", "torus"], key="spatial_primitive")
        size = st.number_input("Size (relative units)", min_value=0.01, max_value=1000.0, value=2.0, step=0.1, key="spatial_size")
        st.caption("Cube: edge length; sphere: radius; cylinder: height; torus: major radius.")
        if st.button("Generate and inspect mesh"):
            result, code = api_post("/api/spatial/mesh", {"primitive": primitive, "size": size})
            if code == 200:
                st.session_state.spatial_preview = result
                st.session_state.spatial_spec = {"primitive": primitive, "size": size}
                st.session_state.pop("spatial_export", None)
            else:
                st.error(str(result))
    preview = st.session_state.get("spatial_preview")
    with left:
        if preview:
            try:
                html = viewer_html(preview["geometry"])
                if hasattr(st, "iframe"):
                    st.iframe(html, height=460, alt="Interactive 3D mesh viewer")
                else:  # Streamlit 1.35+ before st.iframe was introduced
                    import streamlit.components.v1 as components
                    components.html(html, height=460, scrolling=False)
            except (ValueError, OSError) as exc:
                st.error(f"Viewer unavailable: {exc}")
        else:
            st.info("Choose a primitive and select Generate and inspect mesh.")
    if preview:
        st.write("**Basic mesh checks**")
        validation = preview.get("validation", {})
        cols = st.columns(4)
        cols[0].metric("Triangles", validation.get("triangles", "n/a"))
        cols[1].metric("Volume", f"{validation.get('volume', 0):.4g}")
        cols[2].metric("Watertight", str(validation.get("checks", {}).get("watertight", False)))
        cols[3].metric("Boundary edges", validation.get("boundary_edges", "n/a"))
        st.caption("Topology and winding checks do not detect self-intersections, wall thickness or guarantee printability. Verify in a CAD kernel and slicer.")
        with st.expander("Full basic validation and overhang heuristic"):
            st.json({"validation": validation, "overhang": preview.get("overhang", {})})
        fmt = st.selectbox("Export format", ["glb", "gltf", "obj", "stl", "ply", "3mf"], key="spatial_export_format")
        if st.button("Prepare export"):
            result, code = api_post("/api/spatial/export", {**st.session_state.spatial_spec, "format": fmt})
            if code == 200:
                st.session_state.spatial_export = result
            else:
                st.error(str(result))
        exported = st.session_state.get("spatial_export")
        if exported and exported.get("format") == fmt:
            st.download_button(f"Download .{fmt}", data=base64.b64decode(exported["content_base64"]),
                               file_name=f"veyra_mesh.{fmt}", mime="application/octet-stream")
            st.caption(f"SHA-256 {exported['sha256']} · {exported['bytes']} bytes · {exported['roundtrip_note']}")

    st.divider()
    st.write("**Parametric CAD primitive (millimetres)**")
    st.caption("STEP is generated only when CadQuery is available inside the isolated runtime. No STEP is claimed otherwise.")
    cad_kind = st.selectbox("CAD shape", ["box", "cylinder", "rounded_plate"], key="cad_kind")
    a, b, c, d = st.columns(4)
    with a: length = st.number_input("Length mm", min_value=0.1, max_value=10000.0, value=10.0)
    with b: width = st.number_input("Width mm", min_value=0.1, max_value=10000.0, value=6.0)
    with c: height = st.number_input("Height / thickness mm", min_value=0.1, max_value=10000.0, value=2.0)
    with d: radius = st.number_input("Radius mm", min_value=0.1, max_value=10000.0, value=1.0)
    params = ({"length": length, "width": width, "height": height} if cad_kind == "box" else
              {"radius": radius, "height": height} if cad_kind == "cylinder" else
              {"length": length, "width": width, "thickness": height, "corner_radius": radius})
    if st.button("Build CAD in isolation"):
        result, code = api_post("/api/cad/build", {"kind": cad_kind, "params": params}, timeout=45)
        if code == 200:
            st.session_state.cad_result = result
        else:
            st.error(str(result))
    cad_result = st.session_state.get("cad_result")
    if cad_result:
        st.json({k: v for k, v in cad_result.items() if k not in ("step_base64", "script")})
        with st.expander("CadQuery script (review before use)"):
            st.code(cad_result.get("script", ""), language="python")
        if cad_result.get("step_exported") and cad_result.get("step_base64"):
            st.download_button("Download isolated STEP", data=base64.b64decode(cad_result["step_base64"]),
                               file_name="veyra_part.step", mime="application/step")
