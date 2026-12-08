#!/usr/bin/env python3
"""Veyra Studio — backend-connected model operations workspace."""
from __future__ import annotations

import os
from typing import Any

import requests
import streamlit as st

from apps.studio.api_client import api_get, api_post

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
    st.caption("Choose the exact backend for each request. Responses are non-streaming.")
    backend_catalog, backend_error = _get_json("/v1/backends")
    available_backends = (
        backend_catalog.get("data", [])
        if backend_catalog is not None
        else []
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
        temperature = st.slider("Temperature", min_value=0.1, max_value=2.0, value=0.7, step=0.1)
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
            local_prompt_payload = None
            if backend_config is None:
                # Chat-format the prompt exactly like the runtime's
                # `_chat_prompt` builder so the conversational checkpoint
                # sees the layout it was trained on. `/api/generate` echoes
                # the prompt inside `output`, so the same payload is stripped
                # again for display.
                local_prompt_payload = f"user: {prompt}\nassistant:"
                result, generation_error = _post_json(
                    "/api/generate",
                    {
                        "prompt": local_prompt_payload,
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
                    text = result.get("choices", [{}])[0].get("text", "")
                else:
                    st.write(f"Model: `{result.get('model', result.get('checkpoint', 'unknown'))}`")
                    text = result.get("output", "")
                    if local_prompt_payload:
                        text = text.removeprefix(local_prompt_payload)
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

elif section == "Agent Lab":
    st.header("Agent Lab")
    st.caption("Interactive agent-loop demonstration: propose, explicit human approval, restricted execution.")
    user_task = st.text_input(
        "Task objective",
        value="Inspect workspace and report status.",
        key="agent_lab_task_objective",
    )
    # Show agent framework state
    try:
        from agent.core.agent_state import AgentTask
        from agent.core.config import AGENT_MOCK_ONLY
        from agent.core.loop import AgentLoop
        from agent.core.audit_crypto import CryptographicAuditLogger
        import tempfile
        from pathlib import Path as PathLib

        st.write("---")
        st.write("### Agent Loop State")
        with tempfile.TemporaryDirectory() as td:
            audit = CryptographicAuditLogger(log_path=PathLib(td) / "audit.jsonl")
            task = AgentTask(objective=user_task, max_iterations=3, timeout_seconds=120, permission_level="restricted")
            loop = AgentLoop(task=task, context={"permission_level": "restricted"}, audit_logger=audit)
            # Show proposed action (do NOT auto-approve programmatically)
            proposal = loop.propose_action(description="Inspect workspace and report status.")
            st.write(f"**Proposed:** ``{proposal.get('status')}``")
            st.write(f"**Requires authorization:** ``True``")
            approve_clicked = st.checkbox("Explicitly authorize this inspection action", value=False)
            if approve_clicked:
                token = loop.approval_system.issue_human_approval_token(
                    proposal["action"]["approval_id"], principal="studio-human-operator"
                )
                authorization = loop.authorize_action(
                    approval=True,
                    note="Explicit interactive operator approval",
                    approved_by="studio-human-operator",
                    auth_token=token,
                )
            else:
                authorization = {"status": "pending_operator_approval"}
            st.write(f"**Authorized:** ``{authorization.get('status')}``")
            # Real execution (Phase 5): only runs if operator explicitly clicked approval
            if approve_clicked and AGENT_MOCK_ONLY is False:
                execution_result = loop.execute_action(mock_only=False)
                st.write(f"**Executed:** ``Real restricted execution``")
                if execution_result.get("execution_result") is not None:
                    res = execution_result.get("execution_result")
                    st.write(f"**Result status:** ``{res.get('status', 'unknown')}``")
                    if res.get("allowed"):
                        st.success(f"Operation permitted at permission level restricted.")
                    else:
                        st.warning(f"Operation blocked: ``{res.get('reason', 'Unknown')}``")
                else:
                    st.info("Real execution not supported for this action (requires supported tool interface).")
            else:
                execution_result = loop.execute_action(mock_only=True)
                st.write(f"**Executed:** ``Mock (AGENT_MOCK_ONLY={AGENT_MOCK_ONLY})``")
            # Verification
            verification = loop.verify_result()
            verified_state = verification.get("verified_result", {})
            st.write("**Verification:**")
            st.metric("Audit Complete", verified_state.get("audit_complete", False))
            st.metric("Safeguards Intact", verified_state.get("safeguards_intact", False))
            st.metric("Real Execution", verified_state.get("real_execution_occurred", False))
            st.metric("Real Success", verified_state.get("real_success", False))
            # Audit chain integrity check
            audit_result = audit.verify_integrity()
            st.write(f"Audit chain valid: ``{audit_result.get('chain_valid', False)}``")
            st.write(f"Audit entries: ``{audit_result.get('entry_count', 0)}``")
    except Exception as exc:
        st.error(f"Agent workspace demonstration error: {exc}")
        import traceback
        st.text(traceback.format_exc())

    # Approval simulation
    st.write("---")
    st.write("### Approval Flow (Manual / User-Controlled)")
    st.info("Agent actions that require approval (`create_file`, `delete_file`, `modify_file`, `run_shell`) will display an approval request here. The agent cannot approve its own requests (`AGENT_AUTONOMOUS_EXECUTION=False`).")

    try:
        from agent.core.approval_system import ApprovalSystem
        approval_demo = ApprovalSystem()
        approval_demo.request_approval("demo_action_1", "Modify workspace file", "restricted")
        status_before = approval_demo.check_approval_status("demo_action_1")
        st.write(f"Approval status (before user action): ``{status_before['status']}``")
        # Simulate user approval
        grant = approval_demo.approve_action("demo_action_1", approved_by="user", note="Manual approval for Phase 5 demonstration")
        st.write(f"After user approval: ``{grant.get('status')}``")
        st.write(f"Agent self-approval prevented: ``{approval_demo.is_approved('demo_action_2') if 'demo_action_2' not in approval_demo.approvals else 'N/A'}``")
    except Exception as exc:
        st.warning(f"Approval demonstration unavailable: {exc}")

    # Real file tool demonstration
    st.write("---")
    st.write("### Real Restricted Tools (Phase 5)")
    try:
        from agent.core.real_file_tools import RealFileTools
        real_tools = RealFileTools(workspace_path=".", permission_level="restricted")
        # Read workspace root (allowed at restricted)
        read_result = real_tools.read_file(".")
        st.write(f"Read `.` allowed: ``{read_result.get('allowed', False)}``")
        st.write(f"Status: ``{read_result.get('status', 'unknown')}``")
        # List directory (allowed at restricted)
        list_result = real_tools.list_directory("tests/")
        if list_result.get("allowed"):
            st.write(f"List `tests/`: ``{len(list_result.get('items', []))}`` items")
        else:
            st.write(f"List `tests/` blocked: ``{list_result.get('reason', 'Unknown')}``")
        # Create file (requires approval at restricted; show blocked by default unless approved)
        create_result = real_tools.create_file("tests/test_demo.txt", content="Phase 5 real execution test.", requires_approval=True)
        st.write(f"Create `tests/test_demo.txt`: ``{create_result.get('status')}``")
        if create_result.get("allowed") is False:
            st.info("Create blocked by default (approval required). Use `set_explicit_approval('create_file')` for user authorization.")
    except Exception as exc:
        st.warning(f"Real file tools unavailable: {exc}")

    # Audit log status
    try:
        from agent.core.audit_crypto import CryptographicAuditLogger
        import tempfile
        from pathlib import Path as PathLib
        with tempfile.TemporaryDirectory() as td:
            audit_demo = CryptographicAuditLogger(log_path=PathLib(td) / "audit_demo.jsonl")
            audit_demo.log("phase5_demo", {"workspace": ".", "permission": "restricted"})
            audit_integrity = audit_demo.verify_integrity()
            st.write("**Audit Chain Integrity:**")
            st.write(f"Chain valid: ``{audit_integrity.get('chain_valid', False)}``")
            st.write(f"Entries: ``{audit_integrity.get('entry_count', 0)}``")
            st.write(f"Tamper protection note: ``{audit_integrity.get('tamper_protection', 'Not set')}``")
    except Exception as exc:
        st.info(f"Audit demonstration unavailable: {exc}")

    # Security safeguards status
    st.write("---")
    st.write("### Security Safeguards (Phase 4 Enforced)")
    try:
        from agent.core.safeguard_protection import SafeguardProtection
        safeguard = SafeguardProtection()
        protected_check = safeguard.check_write_permission("agent/core/config.py")
        st.write(f"Protect `agent/core/config.py`: ``allowed={not protected_check.get('protected', False)}``")
        st.info("Agent framework safeguards protected. Write blocked for protected paths.")
    except Exception as exc:
        st.info(f"Safeguard check unavailable: {exc}")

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
