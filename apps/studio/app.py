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
        data = configured_backends.get("data", [])
        if data:
            st.json(configured_backends)
        else:
            st.caption(
                "None configured. Set VEYRA_OPENAI_COMPATIBLE_URL and "
                "VEYRA_OPENAI_COMPATIBLE_MODEL for frontier or local 4-bit chat."
            )
    elif backend_error:
        st.info("Optional backends are unavailable until the API mounts /v1/backends.")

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
        "Defaults to the best available backend (Ollama `veyra` / OpenAI-compatible). "
        "`/api/generate` also prefers that backend automatically."
    )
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
    if backend_error and backend_catalog is None:
        st.info(
            "Could not load `/v1/backends`. `/api/generate` will still try Ollama autodiscover, "
            "then fall back to Veyra Prime."
        )
    elif not backend_by_id:
        st.info(
            "No OpenAI-compatible backend listed yet. Run `./scripts/run_studio.sh` "
            "(installs/creates Ollama `veyra`) or set VEYRA_OPENAI_COMPATIBLE_*."
        )

    # Prefer quantized backends; Prime is an explicit opt-in research path.
    backend_options = list(backend_by_id)
    if backend_options:
        backend_options = backend_options + ["Veyra Prime (research only)"]
    else:
        backend_options = ["Auto (best available)", "Veyra Prime (research only)"]

    # Reset stale session selection that forced the research warning.
    prior = st.session_state.get("playground_backend")
    if prior == "Veyra Prime" or (
        isinstance(prior, str) and prior not in backend_options
    ):
        st.session_state["playground_backend"] = backend_options[0]

    selected_backend = st.selectbox(
        "Inference backend",
        backend_options,
        index=0,
        key="playground_backend",
    )
    use_prime = selected_backend.startswith("Veyra Prime")
    use_auto = selected_backend.startswith("Auto")
    backend_config = None if (use_prime or use_auto) else backend_by_id.get(selected_backend)

    if backend_config is not None:
        st.success(
            f"Using `{backend_config.get('model', 'configured')}` "
            f"({backend_config.get('provider', 'unknown')}) — usable Mac chat."
        )
        st.caption(str(backend_config.get("privacy_disclosure", "")))
    elif use_auto:
        st.success("Auto mode: `/api/generate` prefers Ollama/frontier, then Prime.")
    else:
        st.warning(
            "Research checkpoint selected. Output may be weak/repetitive. "
            "Switch back to the Ollama/`veyra` backend for usable chat."
        )

    with st.form("inference_form"):
        prompt = st.text_area("Prompt", value="", height=120, key="playground_prompt")
        default_tokens = 64 if use_prime else 256
        max_new_tokens = st.number_input(
            "Maximum new tokens", min_value=1, max_value=2048, value=default_tokens
        )
        temperature = st.slider(
            "Temperature",
            min_value=0.1,
            max_value=2.0,
            value=0.7 if not use_prime else 0.9,
            step=0.1,
        )
        confirm_remote = False
        if backend_config is not None and not backend_config.get("is_local", False):
            confirm_remote = st.checkbox(
                "I approve sending this prompt to the configured remote provider",
                value=False,
                key="remote_data_transfer_confirm",
            )
        include_retrieval = False
        if use_prime:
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
                        "force_local_prime": bool(use_prime),
                    },
                    timeout=180,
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
                    timeout=180,
                )
            if result is not None:
                st.subheader("Backend response")
                external_backend = result.get("backend")
                if isinstance(external_backend, dict) and result.get("choices"):
                    st.write(
                        f"Model: `{result.get('model', 'unknown')}` "
                        f"via `{external_backend.get('id', 'unknown')}` "
                        f"({external_backend.get('provider', 'unknown')})"
                    )
                    st.caption(str(external_backend.get("privacy_disclosure", "")))
                    text = result.get("choices", [{}])[0].get("text", "")
                else:
                    model_label = result.get("model") or result.get("checkpoint") or "unknown"
                    st.write(f"Model: `{model_label}` · tier `{result.get('model_tier', 'n/a')}`")
                    if isinstance(external_backend, dict):
                        st.caption(
                            f"{external_backend.get('model', '')} · "
                            f"{external_backend.get('privacy_disclosure', '')}"
                        )
                    text = result.get("output", "")
                    quality = result.get("quality") if isinstance(result.get("quality"), dict) else {}
                    if quality.get("collapsed"):
                        st.error(
                            "Local decode collapsed into repetitive tokens. "
                            "Switch to the Ollama/`veyra` backend."
                        )
                    if result.get("warning"):
                        st.warning(str(result["warning"]))
                st.write(text)
                meta_keys = ("usage", "context", "retrieval", "quality", "model_tier", "backend")
                if any(key in result for key in meta_keys):
                    st.json({key: result[key] for key in meta_keys if key in result})
            else:
                st.error("Generation failed.")
                _show_error(generation_error)

elif section == "Agent Lab":
    st.header("Agent Lab")
    st.caption(
        "Ultra agent algorithms over the best backend (Ollama `veyra` preferred). "
        "Tool/computer/code actions are proposals only — autonomous execution stays off."
    )
    caps, caps_error = _get_json("/api/v2/capabilities")
    if caps is not None:
        summary = caps.get("summary") if isinstance(caps.get("summary"), dict) else {}
        st.write(
            f"Capability surface: **{summary.get('total', '?')}** "
            f"(tier `{summary.get('tier', 'n/a')}`)"
        )
    else:
        _show_error(caps_error)

    modes = [
        "ultra_agent",
        "adaptive",
        "mcts_sc",
        "self_refine",
        "htn",
        "verify_cascade",
        "tot",
        "cove",
        "reflexion",
        "lats",
        "ensemble",
    ]
    with st.form("agent_lab_form"):
        message = st.text_area("Task / question", height=120, key="agent_lab_message")
        mode = st.selectbox("Algorithm", modes, index=0, key="agent_lab_mode")
        run_agent = st.form_submit_button("Run ultra agent", key="agent_lab_run")
    if run_agent:
        if not message.strip():
            st.warning("Enter a task first.")
        elif mode == "ultra_agent":
            result, err = _post_json(
                "/api/v2/agent/think",
                {"message": message},
                timeout=300,
            )
            if result is None:
                st.error("Agent think failed.")
                _show_error(err)
            else:
                st.subheader(result.get("strategy", "ultra_agent"))
                st.write(result.get("answer", ""))
                st.json(
                    {
                        k: result.get(k)
                        for k in (
                            "confidence",
                            "backend",
                            "tool_calls",
                            "computer_actions",
                            "code_cells",
                            "search_queries",
                            "meta",
                            "autonomous_execution",
                        )
                        if k in result
                    }
                )
        else:
            result, err = _post_json(
                "/api/v2/ultra",
                {"question": message, "mode": mode, "max_depth": 2, "branches": 2},
                timeout=300,
            )
            if result is None:
                st.error("Ultra reasoning failed.")
                _show_error(err)
            else:
                st.subheader(result.get("mode", mode))
                st.write(result.get("final_answer") or result.get("answer") or "")
                st.json({k: v for k, v in result.items() if k not in {"final_answer", "answer"}})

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
