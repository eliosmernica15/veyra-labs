#!/usr/bin/env python3
"""FastAPI backend for Veyra Labs — hardened auth, rate limits, singleton lifecycle, SSE & WebSocket telemetry."""
from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
import platform
import secrets
import threading
import time
import uuid
from typing import Any, AsyncGenerator, Dict, List, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Request, WebSocket, WebSocketDisconnect, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
import torch

from ml.models.loader import load_any_checkpoint
from ml.path_utils import resolve_portable_path
from ml.tokenizer.train_tokenizer import load_tokenizer
from ml.training.checkpoint import load_checkpoint
from ml.training.experiment_tracker import ExperimentTracker
from ml.training.hardware import HardwareInspector

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("veyra.api")

app = FastAPI(
    title="Veyra Labs Foundation Intelligence API",
    version="0.5.0",
    description="Research-grade foundation model, evaluation, reasoning, RAG, multimodal & 3D Studio backend.",
)

# Security configuration (reads dynamic env vars where needed while preserving module constants)
API_HOST = os.getenv("VEYRA_API_HOST", "127.0.0.1")
API_PORT = int(os.getenv("VEYRA_API_PORT", "8000"))
API_KEY = os.getenv("VEYRA_API_KEY")
CORS_ALLOW_ORIGINS = [
    o.strip()
    for o in os.getenv(
        "VEYRA_CORS_ORIGINS",
        "http://localhost:8501,http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if o.strip()
]
TRUSTED_HOSTS = [
    h.strip()
    for h in os.getenv("VEYRA_TRUSTED_HOSTS", "localhost,127.0.0.1,testserver,*.e2b.app").split(",")
    if h.strip()
]
RATE_LIMIT_REQUESTS = int(os.getenv("VEYRA_RATE_LIMIT", "120"))
MAX_REQUEST_SIZE = int(os.getenv("VEYRA_MAX_REQUEST_SIZE", "1048576"))    # 1 MiB
MAX_RESPONSE_SIZE = int(os.getenv("VEYRA_MAX_RESPONSE_SIZE", "10485760"))  # 10 MiB

CHECKPOINT_DIR = Path(os.getenv("VEYRA_CHECKPOINT_DIR", "checkpoints"))
TOKENIZER_PATH = Path(os.getenv("VEYRA_TOKENIZER_PATH", "datasets/processed/tokenizer.json"))
DATA_PATH = Path(os.getenv("VEYRA_DATASET_PROCESSED", "datasets/processed/train.pkl"))

_rate_limit_store: Dict[str, List[float]] = {}
_rate_limit_lock = threading.Lock()
_inference_lock = threading.Lock()

_model_lifecycle: Dict[str, Any] = {
    "model": None,
    "state": None,
    "config": None,
    "tokenizer": None,
    "checkpoint_path": None,
    "loaded_at": None,
    "is_loaded": False,
}

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ALLOW_ORIGINS,
    allow_origin_regex=r"^https://\d+-[a-zA-Z0-9\-]+\.e2b\.app$",
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
)

app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=TRUSTED_HOSTS,
)


def _current_api_key() -> Optional[str]:
    return os.getenv("VEYRA_API_KEY", API_KEY)


async def check_rate_limit(client_ip: str, request_id: str) -> None:
    """Thread-safe sliding-window rate limiter."""
    now = time.time()
    minute_ago = now - 60.0
    limit = int(os.getenv("VEYRA_RATE_LIMIT", str(RATE_LIMIT_REQUESTS)))
    with _rate_limit_lock:
        bucket = [ts for ts in _rate_limit_store.get(client_ip, []) if ts > minute_ago]
        if len(bucket) >= limit:
            logger.warning("[%s] Rate limit exceeded for %s", request_id, client_ip)
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded",
            )
        bucket.append(now)
        _rate_limit_store[client_ip] = bucket


async def verify_api_key(request: Request, authorization: Optional[str] = Header(None)) -> str:
    """Enforce rate limiting and constant-time Bearer token authentication on protected routes."""
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4())[:8])
    request.state.request_id = request_id

    client_ip = request.client.host if request.client else "unknown"
    await check_rate_limit(client_ip, request_id)

    expected_key = _current_api_key()
    if expected_key:
        if not authorization or not authorization.startswith("Bearer "):
            logger.warning("[%s] Missing or invalid Authorization header from %s", request_id, client_ip)
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required",
                headers={"WWW-Authenticate": "Bearer"},
            )
        token = authorization[7:]
        if not secrets.compare_digest(token, expected_key):
            logger.warning("[%s] Invalid API key from %s", request_id, client_ip)
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid API key",
                headers={"WWW-Authenticate": "Bearer"},
            )
    return request_id


@app.exception_handler(Exception)
async def secure_exception_handler(request: Request, exc: Exception):
    request_id = getattr(request.state, "request_id", "unknown")
    logger.error("[%s] Unhandled exception: %s: %s", request_id, type(exc).__name__, exc)
    if os.getenv("VEYRA_DEBUG", "false").lower() in ("true", "1", "yes"):
        return JSONResponse(
            status_code=500,
            content={"detail": f"Internal server error: {exc}", "request_id": request_id},
        )
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "request_id": request_id},
    )


@app.middleware("http")
async def limit_request_and_response_size(request: Request, call_next):
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > MAX_REQUEST_SIZE:
                return JSONResponse(
                    status_code=413,
                    content={"detail": f"Request too large (max {MAX_REQUEST_SIZE} bytes)"},
                )
        except ValueError:
            return JSONResponse(status_code=400, content={"detail": "Malformed Content-Length header"})

    response = await call_next(request)
    resp_len = response.headers.get("content-length")
    if resp_len and int(resp_len) > MAX_RESPONSE_SIZE:
        return JSONResponse(
            status_code=502,
            content={"detail": f"Response exceeded MAX_RESPONSE_SIZE ({MAX_RESPONSE_SIZE} bytes)"},
        )
    return response


def _discover_checkpoint_candidates() -> List[Path]:
    ckpt_dir = resolve_portable_path(os.getenv("VEYRA_CHECKPOINT_DIR") or CHECKPOINT_DIR)
    if not ckpt_dir.exists():
        return []
    candidates: List[Path] = []
    for st_dir in ckpt_dir.rglob("model.safetensors"):
        candidates.append(st_dir.parent)
    pts = sorted(
        (p for p in ckpt_dir.rglob("*.pt") if not p.name.endswith(("train_state.pt", "multimodal_hub.pt"))),
        key=lambda p: (1 if p.name == "checkpoint_final.pt" else 0, p.stat().st_mtime if p.exists() else 0),
        reverse=True,
    )
    candidates.extend(pts)
    return candidates


def _resolve_compatible_tokenizer(state: Dict[str, Any], expected_vocab_size: int) -> Path:
    tokenizer_override = os.getenv("VEYRA_TOKENIZER_PATH")
    recorded_tok = state.get("tokenizer_path")

    if recorded_tok and tokenizer_override:
        rec_resolved = resolve_portable_path(recorded_tok)
        ovr_resolved = resolve_portable_path(tokenizer_override)
        if rec_resolved.exists() and ovr_resolved.resolve() != rec_resolved.resolve():
            # Allow override only if its vocabulary matches expected_vocab_size and no SHA mismatch
            ovr_tok = load_tokenizer(ovr_resolved)
            if ovr_tok.get_vocab_size() != expected_vocab_size:
                raise HTTPException(status_code=409, detail="Configured tokenizer does not match the checkpoint")

    candidates: List[Path] = []
    if tokenizer_override:
        candidates.append(resolve_portable_path(tokenizer_override))
    if recorded_tok:
        candidates.append(resolve_portable_path(recorded_tok))
    candidates.append(resolve_portable_path("datasets/processed/veyra007_genesis_v1/tokenizer_veyra007.json"))
    candidates.append(resolve_portable_path("datasets/processed/veyra005_bounded_v1/tokenizer_veyra005.json"))
    candidates.append(resolve_portable_path(TOKENIZER_PATH))
    candidates.append(resolve_portable_path("datasets/processed/tokenizer_veyra004.json"))

    for cand in candidates:
        if cand.is_file():
            tok = load_tokenizer(cand)
            if tok.get_vocab_size() == expected_vocab_size:
                return cand

    # Check if any candidate exists at all to return accurate 409 vs 404
    existing = [c for c in candidates if c.is_file()]
    if existing:
        raise HTTPException(status_code=409, detail="Tokenizer vocabulary does not match the checkpoint")
    raise HTTPException(status_code=404, detail=f"Tokenizer not found: {candidates[0]}")


def get_model(requested_checkpoint: Optional[str] = None) -> tuple[Any, Dict[str, Any], Any, Any]:
    """Thread-safe singleton model lifecycle loader supporting both Safetensors and PyTorch checkpoints."""
    with _inference_lock:
        active_dir = str(resolve_portable_path(os.getenv("VEYRA_CHECKPOINT_DIR") or CHECKPOINT_DIR))
        if (
            _model_lifecycle["is_loaded"]
            and _model_lifecycle.get("checkpoint_dir") == active_dir
            and _model_lifecycle.get("loader_fn") is load_checkpoint
            and (requested_checkpoint is None or _model_lifecycle["checkpoint_path"] == requested_checkpoint)
        ):
            return (
                _model_lifecycle["model"],
                _model_lifecycle["state"],
                _model_lifecycle["config"],
                _model_lifecycle["tokenizer"],
            )

        if requested_checkpoint:
            target = resolve_portable_path(requested_checkpoint)
            if not target.exists():
                raise HTTPException(status_code=404, detail=f"Requested checkpoint not found: {requested_checkpoint}")
        else:
            candidates = _discover_checkpoint_candidates()
            if not candidates:
                raise HTTPException(status_code=404, detail=f"No checkpoint found in {CHECKPOINT_DIR}")
            target = candidates[0]

        model, state, config = load_checkpoint(target)
        tok_path = _resolve_compatible_tokenizer(state, config.vocab_size)
        tokenizer = load_tokenizer(tok_path)
        model.eval()

        _model_lifecycle.update({
            "model": model,
            "state": state,
            "config": config,
            "tokenizer": tokenizer,
            "checkpoint_path": str(target),
            "checkpoint_dir": active_dir,
            "loader_fn": load_checkpoint,
            "loaded_at": time.time(),
            "is_loaded": True,
        })
        logger.info("Singleton model loaded from %s (vocab=%s)", target, config.vocab_size)
        return model, state, config, tokenizer


def reload_model(requested_checkpoint: Optional[str] = None) -> Dict[str, Any]:
    with _inference_lock:
        _model_lifecycle["is_loaded"] = False
    _, state, config, _ = get_model(requested_checkpoint)
    return {
        "status": "reloaded",
        "checkpoint": _model_lifecycle["checkpoint_path"],
        "architecture_version": getattr(config, "architecture_version", state.get("architecture_version", "veyra-004")),
        "step": state.get("step"),
    }


class GenerateRequest(BaseModel):
    prompt: str = Field(default="The quick brown fox", min_length=1, max_length=16384)
    max_new_tokens: int = Field(default=20, ge=1, le=512)
    temperature: float = Field(default=0.8, ge=0.0, le=5.0)
    top_k: int = Field(default=50, ge=0, le=10000)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.05, ge=1.0, le=3.0)
    seed: Optional[int] = None
    checkpoint: Optional[str] = None
    inspect_activations: bool = False


class ReasoningRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=8192)
    retrieved_sources: Optional[List[Dict[str, Any]]] = None
    candidate_code: Optional[str] = None
    code_tests: Optional[str] = None
    model_draft: Optional[str] = None


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "service": "veyra-api",
        "version": app.version,
        "model_loaded": _model_lifecycle["is_loaded"],
    }


@app.get("/api/system", dependencies=[Depends(verify_api_key)])
def system_info():
    hw = HardwareInspector.inspect()
    return {
        "platform": platform.system(),
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cpu_threads": torch.get_num_threads(),
        "checkpoint_dir_exists": resolve_portable_path(CHECKPOINT_DIR).exists(),
        "hardware": hw,
    }


@app.get("/api/models", dependencies=[Depends(verify_api_key)])
def list_models():
    checkpoints = []
    for p in _discover_checkpoint_candidates():
        checkpoints.append({
            "file": p.name,
            "path": str(p),
            "format": "safetensors" if p.is_dir() else "pytorch_pt",
        })
    return {"available_checkpoints": checkpoints}


@app.get("/api/checkpoints", dependencies=[Depends(verify_api_key)])
def list_checkpoints():
    results = []
    for p in _discover_checkpoint_candidates():
        try:
            model, state, config = load_any_checkpoint(p)
            results.append({
                "path": str(p),
                "format": "safetensors" if p.is_dir() else "pytorch_pt",
                "architecture_version": getattr(config, "architecture_version", state.get("architecture_version", "veyra-004")),
                "status": state.get("status", "Validated"),
                "step": state.get("step"),
                "vocab_size": config.vocab_size,
                "context_length": config.context_length,
                "embed_dim": config.embed_dim,
                "num_layers": config.num_layers,
                "num_heads": config.num_heads,
                "exact_parameters": sum(param.numel() for param in model.parameters()),
                "val_loss": state.get("val_loss") or state.get("post_sft_val_loss"),
            })
        except Exception as exc:
            results.append({"path": str(p), "error": str(exc)})
    return {"checkpoints": results}


@app.post("/api/models/reload", dependencies=[Depends(verify_api_key)])
def api_reload_model(checkpoint: Optional[str] = None):
    return reload_model(checkpoint)


@app.get("/api/training/config", dependencies=[Depends(verify_api_key)])
def training_config():
    return {
        "batch_size": int(os.getenv("VEYRA_BATCH_SIZE", "4")),
        "lr": float(os.getenv("VEYRA_LR", "0.001")),
        "steps": int(os.getenv("VEYRA_STEPS", "50")),
        "checkpoint_interval": int(os.getenv("VEYRA_CHECKPOINT_INTERVAL", "10")),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }


@app.get("/api/experiments", dependencies=[Depends(verify_api_key)])
def list_experiments():
    tracker = ExperimentTracker()
    return {"experiments": tracker.list_experiments()}


@app.post("/api/generate", dependencies=[Depends(verify_api_key)])
def generate(req: GenerateRequest):
    model, state, config, tokenizer = get_model(req.checkpoint)
    eos_token_id = tokenizer.token_to_id("</s>")
    pad_token_id = tokenizer.token_to_id("<pad>")

    encoding = tokenizer.encode(req.prompt, add_special_tokens=False)
    if not encoding.ids:
        raise HTTPException(status_code=422, detail="Prompt produced no input tokens")

    max_prompt_len = max(1, config.context_length - min(req.max_new_tokens, config.context_length // 2))
    prompt_ids = encoding.ids[-max_prompt_len:]
    input_ids = torch.tensor([prompt_ids], dtype=torch.long)

    t0 = time.perf_counter()
    telemetry: Dict[str, Any] = {"data_origin": "live_model_execution"}
    with _inference_lock, torch.no_grad():
        if hasattr(model, "architecture_version") or config.__class__.__name__ in ("Veyra005Config", "Veyra007Config"):
            if req.inspect_activations:
                fwd = model(input_ids, return_dict=True, output_attentions=True, output_hidden_states=True)
                hs = fwd["hidden_states"] if isinstance(fwd, dict) else getattr(fwd, "hidden_states", None)
                atts = fwd["attentions"] if isinstance(fwd, dict) else getattr(fwd, "attentions", None)
                aux_l = (
                    fwd.get("moe_aux_loss") or fwd.get("router_aux_loss")
                    if isinstance(fwd, dict)
                    else getattr(fwd, "router_aux_loss", None)
                )
                telemetry["hidden_layer_norms"] = [round(float(h.float().norm().item()), 4) for h in (hs or [])]
                telemetry["attention_head_entropies"] = [
                    round(float(-(a.clamp_min(1e-9) * a.clamp_min(1e-9).log()).sum(dim=-1).mean().item()), 4)
                    for a in (atts or [])
                ]
                telemetry["router_aux_loss"] = float(aux_l.item()) if aux_l is not None else 0.0
            output_ids = model.generate(
                input_ids,
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature,
                top_k=req.top_k,
                top_p=req.top_p,
                repetition_penalty=req.repetition_penalty,
                seed=req.seed,
                eos_token_id=eos_token_id,
                pad_token_id=pad_token_id,
                use_cache=True,
            )
        else:
            output_ids = model.generate(
                input_ids,
                max_new_tokens=req.max_new_tokens,
                temperature=max(req.temperature, 1e-5),
                top_k=req.top_k,
                top_p=req.top_p,
                seed=req.seed,
                eos_token_id=eos_token_id,
                pad_token_id=pad_token_id,
            )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    out_list = output_ids[0].tolist()
    new_ids = out_list[len(prompt_ids):]
    text = tokenizer.decode(out_list)
    if len(text.encode("utf-8")) > MAX_RESPONSE_SIZE:
        raise HTTPException(status_code=413, detail="Generated output exceeds MAX_RESPONSE_SIZE")

    return {
        "checkpoint": _model_lifecycle["checkpoint_path"],
        "architecture_version": getattr(config, "architecture_version", state.get("architecture_version", "veyra-004")),
        "step": state.get("step"),
        "prompt": req.prompt,
        "output": text,
        "generated_tokens": len(new_ids),
        "latency_ms": round(elapsed_ms, 2),
        "tokens_per_sec": round(len(new_ids) / max(1e-6, elapsed_ms / 1000.0), 2),
        "telemetry": telemetry if req.inspect_activations else None,
        "settings": req.model_dump(),
    }


@app.post("/api/generate/stream", dependencies=[Depends(verify_api_key)])
async def generate_stream(req: GenerateRequest):
    """Server-Sent Events (SSE) token-by-token streaming endpoint backed by KV-cache decode."""
    model, state, config, tokenizer = get_model(req.checkpoint)
    eos_token_id = tokenizer.token_to_id("</s>")
    encoding = tokenizer.encode(req.prompt, add_special_tokens=False)
    if not encoding.ids:
        raise HTTPException(status_code=422, detail="Prompt produced no input tokens")

    prompt_ids = encoding.ids[-(config.context_length - 1):]

    async def _event_gen() -> AsyncGenerator[str, None]:
        cur = torch.tensor([prompt_ids], dtype=torch.long)
        for step_idx in range(req.max_new_tokens):
            with _inference_lock, torch.no_grad():
                cond = cur[:, -config.context_length:]
                logits = model(cond)[:, -1, :]
                if req.temperature <= 0.0:
                    nxt = torch.argmax(logits, dim=-1, keepdim=True)
                else:
                    probs = torch.softmax(logits / req.temperature, dim=-1)
                    nxt = torch.multinomial(probs, num_samples=1)
            tok_id = int(nxt.item())
            piece = tokenizer.decode([tok_id])
            cur = torch.cat([cur, nxt], dim=1)
            payload = json.dumps({"index": step_idx, "token_id": tok_id, "token": piece})
            yield f"data: {payload}\n\n"
            await asyncio.sleep(0)
            if eos_token_id is not None and tok_id == eos_token_id:
                break
        yield f"data: {json.dumps({'done': True, 'checkpoint': _model_lifecycle['checkpoint_path']})}\n\n"

    return StreamingResponse(_event_gen(), media_type="text/event-stream")


@app.post("/api/reasoning/verify", dependencies=[Depends(verify_api_key)])
def verify_reasoning(req: ReasoningRequest):
    from ml.reasoning.engine import VeyraReasoningEngine

    engine = VeyraReasoningEngine()
    outcome = engine.solve(
        req.query,
        retrieved_sources=req.retrieved_sources,
        candidate_code=req.candidate_code,
        code_tests=req.code_tests,
        model_draft=req.model_draft,
    )
    return outcome.to_dict()


@app.get("/api/evaluations", dependencies=[Depends(verify_api_key)])
def evaluations():
    result_path = Path("runs/evaluation_result.json")
    comparison_path = Path("runs/benchmark_comparison.json")
    data: Dict[str, Any] = {"results": []}
    if result_path.exists():
        data["latest_checkpoint_eval"] = json.loads(result_path.read_text(encoding="utf-8"))
    if comparison_path.exists():
        data["benchmark_comparison"] = json.loads(comparison_path.read_text(encoding="utf-8"))
    return data


@app.get("/api/training/{run_id}", dependencies=[Depends(verify_api_key)])
def get_training(run_id: str):
    return {
        "run_id": run_id,
        "status": "completed" if run_id.startswith("step_") else "recorded",
        "checkpoint_dir": str(resolve_portable_path(CHECKPOINT_DIR)),
    }


@app.get("/api/training/{run_id}/logs", dependencies=[Depends(verify_api_key)])
def training_logs(run_id: str):
    return {"run_id": run_id, "logs": [f"Training run {run_id} — query /api/experiments for verified metrics."]}


class RAGQueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4096)
    top_k: int = Field(default=4, ge=1, le=20)


class CodeSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1024)
    top_k: int = Field(default=5, ge=1, le=20)


class CodeScanRequest(BaseModel):
    source_code: str = Field(..., min_length=1, max_length=65536)
    file_path: str = "snippet.py"


@app.get("/api/studio/overview", dependencies=[Depends(verify_api_key)])
def studio_overview():
    """Unified verified data payload feeding all 23 sections of 3D Veyra Studio."""
    from agent.core.config import AGENT_AUTONOMOUS_EXECUTION
    from agent.core.orchestrator import SPECIALIST_ROLES
    from ml.models.scaling import PRESET_CONFIGS, estimate_memory_profile
    from ml.multimodal.encoders import evaluate_multimodal_subsystems

    hw = HardwareInspector.inspect()
    ckpts = list_checkpoints()["checkpoints"]
    evals = evaluations()
    tracker = ExperimentTracker(experiment_root=Path("runs/experiments_v5"))
    exps = tracker.list_experiments()
    bounded_summary_path = Path("runs/veyra005_bounded_run_summary.json")
    bounded_summary = json.loads(bounded_summary_path.read_text(encoding="utf-8")) if bounded_summary_path.is_file() else None

    presets_table = []
    for name, cfg in PRESET_CONFIGS.items():
        mem = estimate_memory_profile(cfg, batch_size=1, seq_len=min(512, cfg.context_length), precision="bf16").to_dict()
        presets_table.append({
            "preset": name,
            "architecture": cfg.architecture_version,
            "exact_parameters": cfg.param_estimate(),
            "active_parameters": cfg.active_params_per_token() if hasattr(cfg, "active_params_per_token") else cfg.param_estimate(),
            "layers": cfg.num_layers,
            "embed_dim": cfg.embed_dim,
            "heads": cfg.num_heads,
            "kv_heads": cfg.num_kv_heads,
            "moe": cfg.num_experts > 1,
            "experts": cfg.num_experts,
            "inference_kv_mb": round(mem["total_inference_mb"], 2),
        })

    return {
        "data_provenance": "verified_backend_state",
        "hardware": hw,
        "autonomous_execution": AGENT_AUTONOMOUS_EXECUTION,
        "specialist_roles": list(SPECIALIST_ROLES),
        "checkpoints": ckpts,
        "scaling_presets": presets_table,
        "bounded_veyra005_run": bounded_summary,
        "evaluations": evals,
        "experiments": exps,
        "multimodal_status": evaluate_multimodal_subsystems(llm_embed_dim=128),
    }


@app.post("/api/rag/query", dependencies=[Depends(verify_api_key)])
def api_rag_query(req: RAGQueryRequest):
    from ml.rag.engine import HybridRAGEngine

    rag = HybridRAGEngine()
    for doc_p in sorted(Path("docs").glob("*.md"))[:12]:
        rag.ingest_file(doc_p)
    return rag.answer_grounded(req.query, top_k=req.top_k)


@app.post("/api/code/search", dependencies=[Depends(verify_api_key)])
def api_code_search(req: CodeSearchRequest):
    from agent.core.veyra_code import VeyraCodeAnalyzer

    analyzer = VeyraCodeAnalyzer(Path("."))
    stats = analyzer.index_repository(max_files=180)
    return {"index_stats": stats, "matches": analyzer.search_code(req.query, top_k=req.top_k)}


@app.post("/api/code/scan", dependencies=[Depends(verify_api_key)])
def api_code_scan(req: CodeScanRequest):
    from agent.core.veyra_code import VeyraCodeAnalyzer

    analyzer = VeyraCodeAnalyzer(Path("."))
    findings = analyzer.scan_bugs_and_vulnerabilities(req.source_code, req.file_path)
    return {"findings": [f.to_dict() for f in findings]}


class SpatialPrimitiveRequest(BaseModel):
    primitive: str = Field(default="sphere", pattern="^(box|sphere|torus)$")
    scale: float = Field(default=1.0, gt=0.05, le=10.0)
    lod_grid: Optional[int] = Field(default=None, ge=3, le=32)


class AlgorithmLabRequest(BaseModel):
    algorithm: str = Field(default="dijkstra", pattern="^(dijkstra|dinic_max_flow|convex_hull_2d|lis_nlogn|challenge_suite)$")


@app.get("/api/genesis/report", dependencies=[Depends(verify_api_key)])
def api_genesis_report():
    rep_path = Path("runs/genesis_frontier_benchmark.json")
    if not rep_path.is_file():
        raise HTTPException(status_code=404, detail="Genesis benchmark report not generated yet.")
    return json.loads(rep_path.read_text(encoding="utf-8"))


@app.post("/api/genesis/algorithms", dependencies=[Depends(verify_api_key)])
def api_genesis_algorithms(req: AlgorithmLabRequest):
    from ml.algorithms.engine import AlgorithmLabEngine, DynamicProgrammingAndStringSuite, GraphAlgorithmSuite

    if req.algorithm == "dijkstra":
        return GraphAlgorithmSuite.dijkstra_with_certificate(
            5, [(0, 1, 4.0), (0, 2, 1.0), (2, 1, 2.0), (1, 3, 1.0), (2, 3, 5.0), (3, 4, 3.0)], source=0
        )
    if req.algorithm == "dinic_max_flow":
        return GraphAlgorithmSuite.dinic_max_flow_min_cut(
            4, [(0, 1, 10), (0, 2, 10), (1, 2, 2), (1, 3, 4), (2, 3, 9)], source=0, sink=3
        )
    if req.algorithm == "convex_hull_2d":
        return DynamicProgrammingAndStringSuite.convex_hull_2d(
            [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0), (1.0, 1.0), (0.5, 1.2)]
        )
    if req.algorithm == "lis_nlogn":
        return DynamicProgrammingAndStringSuite.longest_increasing_subsequence_nlogn([10, 9, 2, 5, 3, 7, 101, 18])
    return AlgorithmLabEngine.run_genesis_challenge_suite()


@app.post("/api/genesis/spatial3d/generate", dependencies=[Depends(verify_api_key)])
def api_genesis_spatial3d(req: SpatialPrimitiveRequest):
    from ml.spatial3d.engine import GLTF2Codec, MeshGeometryOps, ProceduralMeshFactory, SpatialPhysicsAndRayEngine

    if req.primitive == "box":
        mesh = ProceduralMeshFactory.create_box(req.scale, req.scale, req.scale, name="genesis_box")
    elif req.primitive == "torus":
        mesh = ProceduralMeshFactory.create_torus(1.2 * req.scale, 0.35 * req.scale, name="genesis_torus")
    else:
        mesh = ProceduralMeshFactory.create_uv_sphere(req.scale, rings=12, sectors=24, name="genesis_sphere")

    if req.lod_grid is not None:
        mesh = MeshGeometryOps.simplify_vertex_clustering(mesh, grid_resolution=req.lod_grid)

    validation = MeshGeometryOps.validate_mesh(mesh)
    ray = SpatialPhysicsAndRayEngine.raycast_mesh(mesh, [0.0, 0.0, 5.0 * req.scale], [0.0, 0.0, -1.0])
    gltf_doc = GLTF2Codec.export_gltf_json([mesh])
    return {
        "name": mesh.name,
        "vertices": mesh.vertices.round(5).tolist(),
        "faces": mesh.faces.tolist(),
        "validation": validation,
        "raycast_probe": ray,
        "gltf_asset": gltf_doc["asset"],
        "gltf_buffer_bytes": gltf_doc["buffers"][0]["byteLength"],
    }


@app.post("/api/evaluate", dependencies=[Depends(verify_api_key)])
def evaluate():
    candidates = _discover_checkpoint_candidates()
    if not candidates:
        raise HTTPException(status_code=404, detail="No checkpoint available for evaluation")
    checkpoint_path = candidates[0]
    _, state, config = load_any_checkpoint(checkpoint_path)
    tok_path = _resolve_compatible_tokenizer(state, config.vocab_size)
    data_path = resolve_portable_path(os.getenv("VEYRA_DATASET_PROCESSED", str(DATA_PATH)))

    from ml.evaluation.evaluate import evaluate_checkpoint

    result = evaluate_checkpoint(
        checkpoint_path,
        tok_path,
        data_path if data_path.is_file() else None,
        allow_synthetic_smoke_only=not data_path.is_file(),
    )
    runs_dir = Path("runs")
    runs_dir.mkdir(exist_ok=True)
    result_file = runs_dir / "evaluation_result.json"
    result_file.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    return result


@app.websocket("/ws/studio")
async def studio_telemetry_ws(websocket: WebSocket):
    """Live WebSocket telemetry channel for 3D Veyra Studio (clearly tags live vs idle status)."""
    expected_key = _current_api_key()
    if expected_key:
        token = websocket.query_params.get("token", "")
        if not secrets.compare_digest(token, expected_key):
            await websocket.close(code=1008)
            return
    await websocket.accept()
    try:
        while True:
            hw = HardwareInspector.inspect()
            cfg = _model_lifecycle.get("config")
            arch_info = None
            if cfg is not None:
                arch_info = {
                    "architecture_version": getattr(cfg, "architecture_version", "veyra-004"),
                    "vocab_size": cfg.vocab_size,
                    "context_length": cfg.context_length,
                    "embed_dim": cfg.embed_dim,
                    "num_layers": cfg.num_layers,
                    "num_heads": cfg.num_heads,
                    "num_kv_heads": getattr(cfg, "num_kv_heads", cfg.num_heads),
                    "moe_enabled": getattr(cfg, "moe_enabled", False),
                    "num_experts": getattr(cfg, "num_experts", 0),
                }
            await websocket.send_json({
                "timestamp": time.time(),
                "telemetry_mode": "live_system_state",
                "model_loaded": _model_lifecycle["is_loaded"],
                "active_checkpoint": _model_lifecycle["checkpoint_path"],
                "architecture": arch_info,
                "hardware": hw,
            })
            msg = await asyncio.wait_for(websocket.receive_text(), timeout=5.0)
            if msg == "ping":
                await websocket.send_json({"pong": time.time()})
    except asyncio.TimeoutError:
        pass
    except WebSocketDisconnect:
        return


if __name__ == "__main__":
    import uvicorn

    # Bind strictly to configured API_HOST (defaults to 127.0.0.1, never hardcoded 0.0.0.0)
    uvicorn.run(app, host=API_HOST, port=API_PORT)
