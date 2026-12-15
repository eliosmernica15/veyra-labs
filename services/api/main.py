#!/usr/bin/env python3
"""FastAPI backend for Veyra Labs — real endpoints, no fake data."""
from __future__ import annotations

import logging
import os
import secrets
import time
import uuid
from pathlib import Path
from typing import Optional, Dict, Any

from fastapi import FastAPI, HTTPException, Request, Depends, Header, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from ml.models.transformer import Config, VeyraPrime
from ml.training.checkpoint import load_checkpoint
from ml.tokenizer.train_tokenizer import load_tokenizer
from services.api.auth import Principal, principal_for_token
from services.api.backend_routes import build_backend_router
from services.api.knowledge import build_knowledge_router
from services.api.training_jobs import (
    JobConflict,
    MAX_BATCH_SIZE,
    MAX_STEPS,
    TrainingJobManager,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("veyra.api")

app = FastAPI(title="Veyra Labs API", version="0.6.0")

_training_jobs = TrainingJobManager(Path("."), Path("runs/training_jobs.sqlite3"))

# Optional local RAG index for advanced chat (lazy)
_rag_index = None

# Security configuration
API_HOST = os.getenv("VEYRA_API_HOST", "127.0.0.1")  # Default to localhost
API_PORT = int(os.getenv("VEYRA_API_PORT", "8000"))
API_KEY = os.getenv("VEYRA_API_KEY")  # Required for production; None = auth disabled for local dev
CORS_ALLOW_ORIGINS = os.getenv("VEYRA_CORS_ORIGINS", "http://localhost:8501").split(",")  # Studio default
TRUSTED_HOSTS = os.getenv("VEYRA_TRUSTED_HOSTS", "localhost,127.0.0.1,testserver").split(",")
RATE_LIMIT_REQUESTS = int(os.getenv("VEYRA_RATE_LIMIT", "100"))  # requests per minute
MAX_REQUEST_SIZE = int(os.getenv("VEYRA_MAX_REQUEST_SIZE", "1048576"))  # 1MB
MAX_RESPONSE_SIZE = int(os.getenv("VEYRA_MAX_RESPONSE_SIZE", "10485760"))  # 10MB

# Configurable paths from environment
CHECKPOINT_DIR = Path(os.getenv("VEYRA_CHECKPOINT_DIR", "checkpoints"))
TOKENIZER_PATH = Path(os.getenv("VEYRA_TOKENIZER_PATH", "datasets/processed/tokenizer.json"))
DATA_PATH = Path(os.getenv("VEYRA_DATASET_PROCESSED", "datasets/processed/train.pkl"))

# In-memory active model reference for inference/demo
_active_model: Optional[VeyraPrime] = None
_active_config: Optional[Config] = None
_active_tokenizer = None

# Rate limiting storage (simple in-memory; use Redis for production)
_rate_limit_store: Dict[str, list] = {}

# Model lifecycle management
_model_lifecycle = {
    "model": None,
    "config": None,
    "tokenizer": None,
    "checkpoint_path": None,
    "loaded_at": None,
    "is_loaded": False,
}


# Security Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ALLOW_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
)

app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=TRUSTED_HOSTS,
)


# Security utilities
def _is_loopback_host(host: str) -> bool:
    from ipaddress import ip_address

    try:
        return ip_address(host).is_loopback
    except ValueError:
        return host.casefold() in {"localhost", "testclient", "testserver"}


def _validate_server_bind(host: str, api_key: str | None) -> None:
    if not _is_loopback_host(host) and not api_key:
        raise RuntimeError("VEYRA_API_KEY is required when VEYRA_API_HOST is not loopback")


async def verify_api_key(request: Request, authorization: Optional[str] = Header(None)) -> str:
    """Verify API key if authentication is enabled."""
    # Generate request ID for audit
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4())[:8])
    request.state.request_id = request_id

    # Check rate limit
    client_ip = request.client.host if request.client else "unknown"
    await check_rate_limit(client_ip, request_id)

    principal_config = os.getenv("VEYRA_API_PRINCIPALS")
    if not API_KEY and not principal_config and not _is_loopback_host(client_ip):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="API authentication must be configured for non-loopback clients",
        )

    token: Optional[str] = None
    if authorization:
        if not authorization.startswith("Bearer "):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid Authorization header",
                headers={"WWW-Authenticate": "Bearer"},
            )
        token = authorization[7:]

    # Verify API key if configured
    if API_KEY:
        if token is None:
            logger.warning(f"[{request_id}] Missing or invalid Authorization header from {client_ip}")
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required",
                headers={"WWW-Authenticate": "Bearer"},
            )
        if not secrets.compare_digest(token, API_KEY):
            logger.warning(f"[{request_id}] Invalid API key from {client_ip}")
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid API key",
                headers={"WWW-Authenticate": "Bearer"},
            )

    try:
        principal = principal_for_token(
            token,
            api_key=API_KEY,
            principal_config=principal_config,
            default_tenant=os.getenv("VEYRA_TENANT_ID", "local"),
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    if principal is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
            headers={"WWW-Authenticate": "Bearer"},
        )
    request.state.principal = principal

    return request_id


async def check_rate_limit(client_ip: str, request_id: str) -> None:
    """Simple in-memory rate limiting."""
    now = time.time()
    minute_ago = now - 60

    if client_ip not in _rate_limit_store:
        _rate_limit_store[client_ip] = []

    # Clean old entries
    _rate_limit_store[client_ip] = [ts for ts in _rate_limit_store[client_ip] if ts > minute_ago]

    if len(_rate_limit_store[client_ip]) >= RATE_LIMIT_REQUESTS:
        logger.warning(f"[{request_id}] Rate limit exceeded for {client_ip}")
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded",
        )

    _rate_limit_store[client_ip].append(now)


def get_model() -> tuple[VeyraPrime, Config, Any]:
    """Get the loaded model, config, and tokenizer. Loads if not already loaded."""
    global _model_lifecycle

    if not _model_lifecycle["is_loaded"]:
        # Load latest checkpoint
        files = sorted(CHECKPOINT_DIR.glob("*.pt"), key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)
        if not files:
            raise HTTPException(status_code=404, detail="No checkpoint found in " + str(CHECKPOINT_DIR))

        latest = files[0]
        model, state, config = load_checkpoint(latest)

        recorded_tokenizer = state.get("tokenizer_path")
        tokenizer_override = os.getenv("VEYRA_TOKENIZER_PATH")
        if recorded_tokenizer and tokenizer_override:
            if Path(recorded_tokenizer).resolve() != Path(tokenizer_override).resolve():
                raise HTTPException(status_code=409, detail="Configured tokenizer does not match the checkpoint")

        tokenizer_path = Path(tokenizer_override or recorded_tokenizer or TOKENIZER_PATH)
        if not tokenizer_path.exists():
            raise HTTPException(status_code=404, detail="Tokenizer not found: " + str(tokenizer_path))

        tokenizer = load_tokenizer(tokenizer_path)
        if tokenizer.get_vocab_size() != config.vocab_size:
            raise HTTPException(status_code=409, detail="Tokenizer vocabulary does not match the checkpoint")

        _model_lifecycle["model"] = model
        _model_lifecycle["config"] = config
        _model_lifecycle["tokenizer"] = tokenizer
        _model_lifecycle["checkpoint_path"] = str(latest)
        _model_lifecycle["loaded_at"] = time.time()
        _model_lifecycle["is_loaded"] = True

        logger.info(f"Model loaded from {latest} (step {state.get('step')})")

    return _model_lifecycle["model"], _model_lifecycle["config"], _model_lifecycle["tokenizer"]


def reload_model() -> dict:
    """Force reload the model from latest checkpoint."""
    global _model_lifecycle
    _model_lifecycle["is_loaded"] = False
    model, config, tokenizer = get_model()
    checkpoint = Path(_model_lifecycle["checkpoint_path"])
    try:
        _, state, _ = load_checkpoint(checkpoint)
        step = state.get("step")
    except Exception:
        step = None
    return {
        "status": "reloaded",
        "checkpoint": _model_lifecycle["checkpoint_path"],
        "step": step,
    }


# Exception handler for secure error responses
@app.exception_handler(Exception)
async def secure_exception_handler(request: Request, exc: Exception):
    request_id = getattr(request.state, "request_id", "unknown")
    logger.error(f"[{request_id}] Unhandled exception: {type(exc).__name__}: {exc}")
    # Never expose internal exception details in production
    if os.getenv("VEYRA_DEBUG", "false").lower() in ("true", "1", "yes"):
        return JSONResponse(
            status_code=500,
            content={"detail": f"Internal server error: {exc}", "request_id": request_id},
        )
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "request_id": request_id},
    )


# Request size limit middleware
@app.middleware("http")
async def limit_request_size(request: Request, call_next):
    content_length = request.headers.get("content-length")
    if content_length and int(content_length) > MAX_REQUEST_SIZE:
        return JSONResponse(
            status_code=413,
            content={"detail": f"Request too large (max {MAX_REQUEST_SIZE} bytes)"},
        )
    response = await call_next(request)
    return response


class GenerateRequest(BaseModel):
    prompt: str = "The quick brown fox"
    max_new_tokens: int = Field(default=20, ge=1, le=512)
    temperature: float = 1.0
    top_k: int = Field(default=50, ge=1, le=1000)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    seed: Optional[int] = None
    use_retrieval: bool = False
    force_local_prime: bool = False


class TrainingJobRequest(BaseModel):
    model_config = {"extra": "forbid"}

    steps: int = Field(default=50, ge=1, le=MAX_STEPS, strict=True)
    batch_size: int = Field(default=4, ge=1, le=MAX_BATCH_SIZE, strict=True)


def _prefer_checkpoint(files: list[Path]) -> Path:
    """Prefer the strongest available local chat checkpoint when present."""
    preferred_names = (
        "veyra009_chat_v2.pt",
        "checkpoint_final.pt",
    )
    by_name = {p.name: p for p in files}
    for name in preferred_names:
        if name in by_name:
            return by_name[name]
    return files[0]


def detect_repetition_collapse(text: str, *, min_tokens: int = 12) -> dict[str, Any]:
    """Flag local-checkpoint collapse where one token/phrase dominates the decode."""
    tokens = [t for t in text.split() if t]
    if len(tokens) < min_tokens:
        return {"collapsed": False, "unique_ratio": 1.0, "dominant": None}
    counts: Dict[str, int] = {}
    for tok in tokens:
        counts[tok] = counts.get(tok, 0) + 1
    dominant, dominant_n = max(counts.items(), key=lambda item: item[1])
    unique_ratio = len(counts) / max(1, len(tokens))
    collapsed = dominant_n / len(tokens) >= 0.45 or unique_ratio <= 0.25
    return {
        "collapsed": collapsed,
        "unique_ratio": round(unique_ratio, 3),
        "dominant": dominant if collapsed else None,
        "dominant_share": round(dominant_n / len(tokens), 3),
    }


class AdvancedChatRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 64
    temperature: float = 0.8
    top_k: int = 50
    top_p: float = 0.95
    seed: Optional[int] = None
    enable_tools: bool = True
    enable_rag: bool = True
    rag_top_k: int = 3
    rag_root: Optional[str] = "docs"


class ReasonRequest(BaseModel):
    question: str
    strategy: str = "auto"  # auto | cot | beam | react
    samples: int = 3
    max_new_tokens: int = 64
    temperature: float = 0.9
    seed: int = 0
    revise: bool = True
    beam_width: int = 4
    max_react_steps: int = 4


class DecomposeRequest(BaseModel):
    goal: str


class TopTierRequest(BaseModel):
    message: str
    system: str = ""
    skills_dir: Optional[str] = "datasets/skills"
    strategy: Optional[str] = None  # tot|cove|reflexion|got|ltm|ensemble|router|deliberative


class UltraReasonRequest(BaseModel):
    question: str
    mode: str = "auto"  # auto|tot|cove|reflexion|got|ltm|ensemble|lats|router|mcts_sc|self_refine|htn|verify_cascade|adaptive|ultra_agent
    max_depth: int = 2
    branches: int = 2


class UltraAgentRequest(BaseModel):
    message: str
    strategy: Optional[str] = None  # direct|self_refine|htn|mcts_sc|ensemble|adaptive
    force_local_prime: bool = False


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "veyra-api"}


@app.get("/api/system")
def system_info(_request_id: str = Depends(verify_api_key)):
    import torch, platform
    return {
        "platform": platform.system(),
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cpu_threads": torch.get_num_threads() if hasattr(torch, "get_num_threads") else "unknown",
        "checkpoint_dir_exists": CHECKPOINT_DIR.exists(),
    }


@app.get("/api/models")
def list_models(_request_id: str = Depends(verify_api_key)):
    # List available checkpoints as model versions
    checkpoints = []
    if CHECKPOINT_DIR.exists():
        for p in CHECKPOINT_DIR.glob("*.pt"):
            checkpoints.append({"file": p.name, "path": str(p)})
    return {"available_checkpoints": checkpoints}


@app.get("/api/checkpoints")
def list_checkpoints(_request_id: str = Depends(verify_api_key)):
    if not CHECKPOINT_DIR.exists():
        return {"checkpoints": []}
    files = sorted(CHECKPOINT_DIR.glob("*.pt"), key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)
    results = []
    for p in files:
        try:
            _, state, config = load_checkpoint(p)
            results.append({
                "path": str(p),
                "step": state.get("step"),
                "vocab_size": config.vocab_size,
                "context_length": config.context_length,
                "embed_dim": config.embed_dim,
            })
        except Exception as e:
            results.append({"path": str(p), "error": str(e)})
    return {"checkpoints": results}


@app.get("/api/training/config")
def training_config(_request_id: str = Depends(verify_api_key)):
    return {
        "batch_size": int(os.getenv("VEYRA_BATCH_SIZE", "4")),
        "lr": float(os.getenv("VEYRA_LR", "0.001")),
        "steps": int(os.getenv("VEYRA_STEPS", "50")),
        "checkpoint_interval": int(os.getenv("VEYRA_CHECKPOINT_INTERVAL", "10")),
        "device": "cpu",  # Always CPU on this environment
        "max_steps_per_job": MAX_STEPS,
        "max_batch_size": MAX_BATCH_SIZE,
        "remote_compute": False,
    }


@app.get("/api/training/runs")
def list_training_jobs(request: Request, _principal: str = Depends(verify_api_key)):
    return {"runs": _training_jobs.list(request.state.principal.tenant_id)}


@app.post("/api/training/runs", status_code=status.HTTP_202_ACCEPTED)
def create_training_job(
    payload: TrainingJobRequest,
    request: Request,
    _principal: str = Depends(verify_api_key),
):
    try:
        return _training_jobs.create(
            payload.steps,
            payload.batch_size,
            tenant_id=request.state.principal.tenant_id,
        )
    except JobConflict as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Could not start local training job")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Could not start the local training job",
        ) from exc


def _local_prime_generate_fn(
    prompt: str,
    *,
    max_new_tokens: int = 64,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.9,
    seed: Optional[int] = None,
) -> tuple[str, dict[str, Any]]:
    """Decode with the local research checkpoint; returns (text, meta)."""
    files = sorted(CHECKPOINT_DIR.glob("*.pt"), key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)
    if not files:
        raise HTTPException(status_code=404, detail="No checkpoint found in " + str(CHECKPOINT_DIR))
    latest = _prefer_checkpoint(files)
    model, state, config = load_checkpoint(latest)
    recorded_tokenizer = state.get("tokenizer_path")
    tokenizer_override = os.getenv("VEYRA_TOKENIZER_PATH")
    if recorded_tokenizer and tokenizer_override:
        if Path(recorded_tokenizer).resolve() != Path(tokenizer_override).resolve():
            raise HTTPException(status_code=409, detail="Configured tokenizer does not match the checkpoint")
    tokenizer_path = Path(tokenizer_override or recorded_tokenizer or TOKENIZER_PATH)
    if not tokenizer_path.exists():
        raise HTTPException(status_code=404, detail="Tokenizer not found: " + str(tokenizer_path))
    tokenizer = load_tokenizer(tokenizer_path)
    if tokenizer.get_vocab_size() != config.vocab_size:
        raise HTTPException(status_code=409, detail="Tokenizer vocabulary does not match the checkpoint")
    eos_token_id = tokenizer.token_to_id("</s>")
    pad_token_id = tokenizer.token_to_id("<pad>")
    if eos_token_id is None or pad_token_id is None:
        raise HTTPException(status_code=409, detail="Tokenizer must define </s> and <pad> tokens")
    import torch
    encoding = tokenizer.encode(prompt, add_special_tokens=False)
    if not encoding.ids:
        raise HTTPException(status_code=422, detail="Prompt produced no input tokens")
    input_ids = torch.tensor([encoding.ids], dtype=torch.long)
    model.eval()
    with torch.no_grad():
        temperature = min(float(temperature), 0.9)
        top_p = min(float(top_p), 0.92)
        generate_kwargs = {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
            "seed": seed,
            "eos_token_id": eos_token_id,
            "pad_token_id": pad_token_id,
            "use_cache": True,
        }
        try:
            output_ids = model.generate(input_ids, repetition_penalty=1.15, **generate_kwargs)
        except TypeError:
            output_ids = model.generate(input_ids, **generate_kwargs)
    text = tokenizer.decode(output_ids[0].tolist())
    return text, {
        "checkpoint": str(latest),
        "step": state.get("step"),
        "model_tier": "local-research",
    }


def _best_generate_fn(
    *,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    force_local_prime: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Prefer Ollama/frontier; fall back to local Prime. Returns (fn, identity_meta)."""
    from services.api.inference_backend import prefer_openai_compatible_generate

    if not force_local_prime:
        gen, identity = prefer_openai_compatible_generate(
            max_tokens=max_new_tokens, temperature=temperature
        )
        if gen is not None and identity is not None:
            return gen, identity

    def _local(prompt: str) -> str:
        text, _meta = _local_prime_generate_fn(
            prompt, max_new_tokens=min(max_new_tokens, 128), temperature=temperature
        )
        return text

    return _local, {"model": "veyra-prime", "tier": "local-research", "is_local": True}


@app.post("/api/generate")
def generate(req: GenerateRequest, _principal: str = Depends(verify_api_key)):
    try:
        from services.api.backends import BackendError
        from services.api.inference_backend import generate_with_best_backend

        def _local_fallback(prompt: str) -> str:
            text, _meta = _local_prime_generate_fn(
                prompt,
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature,
                top_k=req.top_k,
                top_p=req.top_p,
                seed=req.seed,
            )
            return text

        try:
            best = generate_with_best_backend(
                req.prompt,
                max_tokens=req.max_new_tokens,
                temperature=req.temperature,
                force_local_prime=req.force_local_prime,
                local_fallback=_local_fallback,
            )
        except BackendError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        if best["source"] == "openai_compatible":
            payload = {
                "prompt": req.prompt,
                "output": best["output"],
                "settings": req.model_dump(),
                "model": best["model"],
                "backend": best["backend"],
                "model_tier": "quantized_or_frontier",
                "quality": detect_repetition_collapse(best["output"]),
                "honesty": "Serving the configured OpenAI-compatible / Ollama backend.",
            }
        else:
            text = best["output"]
            quality = detect_repetition_collapse(text)
            payload = {
                "prompt": req.prompt,
                "output": text,
                "settings": req.model_dump(),
                "model": best.get("model", "veyra-prime"),
                "quality": quality,
                "model_tier": "local-research",
                "honesty": (
                    "Local Veyra checkpoints are research weights, not GPT-class models. "
                    "Configure VEYRA_OPENAI_COMPATIBLE_* / Ollama for usable chat."
                ),
            }
            if best.get("warning"):
                payload["warning"] = best["warning"]
            if quality["collapsed"]:
                payload["warning"] = (
                    "Local decode collapsed into repetitive tokens. "
                    "Use a configured OpenAI-compatible backend for usable chat."
                )
        if req.use_retrieval:
            payload["retrieval"] = {
                "requested": True,
                "used": False,
                "verification_status": "unavailable_on_this_endpoint",
                "sources": [],
            }
        return payload
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(f"Generate error: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/evaluations")
def evaluations(_principal: str = Depends(verify_api_key)):
    # Return evaluation results from saved files in runs/ or from memory
    # For Phase 1, return an empty list or load from file if present
    result_path = Path("runs/evaluation_result.json")
    if result_path.exists():
        import json
        return json.loads(result_path.read_text())
    return {"results": []}


@app.get("/api/training/{run_id}")
def get_training(run_id: str, request: Request, _principal: str = Depends(verify_api_key)):
    job = _training_jobs.get(run_id, tenant_id=request.state.principal.tenant_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Training run not found")
    return job


@app.get("/api/training/{run_id}/logs")
def training_logs(run_id: str, request: Request, _principal: str = Depends(verify_api_key)):
    job, content, truncated = _training_jobs.logs(
        run_id,
        tenant_id=request.state.principal.tenant_id,
    )
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Training run not found")
    return {"run_id": run_id, "logs": content, "truncated": truncated}


@app.post("/api/training/{run_id}/cancel")
def cancel_training(run_id: str, request: Request, _principal: str = Depends(verify_api_key)):
    try:
        job = _training_jobs.cancel(
            run_id,
            tenant_id=request.state.principal.tenant_id,
        )
    except JobConflict as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Training run not found")
    return job


@app.post("/api/evaluate")
def evaluate(_principal: str = Depends(verify_api_key)):
    try:
        checkpoint_path = next(CHECKPOINT_DIR.glob("checkpoint_*.pt"), None) or CHECKPOINT_DIR / "checkpoint_final.pt"
        if not checkpoint_path or not checkpoint_path.exists():
            raise HTTPException(status_code=404, detail="No checkpoint available for evaluation")
        from ml.evaluation.evaluate import evaluate_checkpoint
        result = evaluate_checkpoint(checkpoint_path, TOKENIZER_PATH, DATA_PATH)
        # Save result
        import json
        runs_dir = Path("runs")
        runs_dir.mkdir(exist_ok=True)
        result_file = runs_dir / "evaluation_result.json"
        with open(result_file, "w") as f:
            json.dump(result, f, indent=2, default=str)
        return result
    except Exception as exc:
        logger.error(f"Evaluate error: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


def _get_rag_index(root: str | None):
    global _rag_index
    if not root:
        return None
    root_path = Path(root)
    if not root_path.exists():
        return None
    # Rebuild when root changes
    if _rag_index is None or getattr(_rag_index, "_root", None) != str(root_path.resolve()):
        from ml.retrieval.rag import LocalTextIndex
        index = LocalTextIndex()
        index.add_directory(root_path, glob="**/*.md")
        index._root = str(root_path.resolve())  # type: ignore[attr-defined]
        _rag_index = index
    return _rag_index


@app.post("/api/v2/chat")
def advanced_chat(req: AdvancedChatRequest):
    """Non-streaming advanced chat with optional RAG + tool-call extraction."""
    import json
    from ml.inference.advanced_chat import stream_chat_tokens

    files = sorted(CHECKPOINT_DIR.glob("*.pt"), key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)
    if not files:
        raise HTTPException(status_code=404, detail="No checkpoint found")
    rag = _get_rag_index(req.rag_root) if req.enable_rag else None
    final_event = None
    tool_calls = []
    try:
        for event in stream_chat_tokens(
            files[0],
            req.prompt,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_k=req.top_k,
            top_p=req.top_p,
            seed=req.seed,
            rag_index=rag,
            rag_top_k=req.rag_top_k,
            enable_tools=req.enable_tools,
        ):
            if event["type"] == "tool_calls":
                tool_calls = event["calls"]
            if event["type"] == "final":
                final_event = event
    except Exception as exc:
        logger.error(f"Advanced chat error: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))
    if final_event is None:
        raise HTTPException(status_code=500, detail="Generation produced no final event")
    return {
        "checkpoint": str(files[0]),
        "output": final_event["output"],
        "raw_output": final_event["raw_output"],
        "tool_calls": tool_calls,
        "retrieved": final_event.get("retrieved", []),
        "architecture": final_event.get("architecture"),
        "step": final_event.get("step"),
        "note": "Tool calls are parsed only; autonomous execution remains disabled",
    }


@app.post("/api/v2/chat/stream")
def advanced_chat_stream(req: AdvancedChatRequest):
    """NDJSON streaming advanced chat (token / tool_calls / final events)."""
    import json
    from ml.inference.advanced_chat import stream_chat_tokens

    files = sorted(CHECKPOINT_DIR.glob("*.pt"), key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)
    if not files:
        raise HTTPException(status_code=404, detail="No checkpoint found")
    rag = _get_rag_index(req.rag_root) if req.enable_rag else None

    def event_stream():
        try:
            for event in stream_chat_tokens(
                files[0],
                req.prompt,
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature,
                top_k=req.top_k,
                top_p=req.top_p,
                seed=req.seed,
                rag_index=rag,
                rag_top_k=req.rag_top_k,
                enable_tools=req.enable_tools,
            ):
                yield json.dumps(event, default=str) + "\n"
        except Exception as exc:
            yield json.dumps({"type": "error", "detail": str(exc)}) + "\n"

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")


@app.get("/api/v2/capabilities")
def advanced_capabilities():
    from ml.capabilities.registry import CapabilityRegistry
    registry = CapabilityRegistry()
    return {
        "version": "veyra-top-tier-surface",
        "streaming": True,
        "rag": True,
        "tool_call_parsing": True,
        "dpo_training": True,
        "moe": True,
        "reasoning": {
            "cot_self_consistency": True,
            "critique_revise": True,
            "beam_search": True,
            "entropy_adaptive_sampling": True,
            "react_planner": True,
            "task_graph": True,
            "verifier_ranking": True,
            "multi_agent_debate": True,
            "thinking_budget": True,
            "tree_of_thoughts": True,
            "graph_of_thoughts": True,
            "chain_of_verification": True,
            "reflexion": True,
            "lats": True,
            "least_to_most": True,
            "strategy_ensemble": True,
            "model_router": True,
            "deliberative_alignment": True,
            "calibration": True,
            "mcts_self_consistency": True,
            "self_refine": True,
            "htn_planner": True,
            "verification_cascade": True,
            "adaptive_compute": True,
            "ultra_agent": True,
        },
        "top_tier": registry.summary(),
        "summary": registry.summary(),
        "catalog": registry.list(),
        "autonomous_tool_execution": False,
        "architectures": ["legacy", "veyra005", "veyra006", "veyra007"],
        "honesty": (
            "This is a frontier-style capability surface. "
            "It is not a claim of Claude Opus / Fable weight parity."
        ),
    }


@app.post("/api/v2/reason")
def advanced_reason(req: ReasonRequest):
    """Multi-strategy reasoning: CoT consistency / beam / ReAct."""
    files = sorted(CHECKPOINT_DIR.glob("*.pt"), key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)
    if not files:
        raise HTTPException(status_code=404, detail="No checkpoint found")
    try:
        from ml.reasoning.engine import AdvancedReasoningEngine
        engine = AdvancedReasoningEngine(files[0])
        kwargs = {
            "max_new_tokens": req.max_new_tokens,
        }
        if req.strategy in {"auto", "cot", "cot_self_consistency", "consistency"}:
            kwargs.update({
                "samples": req.samples,
                "temperature": req.temperature,
                "seed": req.seed,
                "revise": req.revise,
            })
        elif req.strategy in {"beam", "beam_search"}:
            kwargs.update({"beam_width": req.beam_width})
        elif req.strategy == "react":
            kwargs.update({
                "max_steps": req.max_react_steps,
                "seed": req.seed,
            })
        # For auto, engine picks; pass overlapping kwargs carefully
        if req.strategy == "auto":
            result = engine.reason(req.question, strategy="auto", samples=req.samples,
                                  max_new_tokens=req.max_new_tokens, temperature=req.temperature,
                                  seed=req.seed, revise=req.revise)
        else:
            result = engine.reason(req.question, strategy=req.strategy, **kwargs)
        payload = {
            "checkpoint": str(files[0]),
            "question": result.question,
            "final_answer": result.final_answer,
            "confidence": result.confidence,
            "mode": result.mode,
            "candidates": result.candidates,
            "critique": result.critique,
            "verifier_scores": result.verifier_scores,
            "meta": result.meta,
        }
        if result.react is not None:
            payload["react"] = {
                "completed": result.react.completed,
                "final_answer": result.react.final_answer,
                "steps": [
                    {
                        "thought": step.thought,
                        "action": step.action_text,
                        "tools": [{"name": c.name, "arguments": c.arguments} for c in step.tool_calls],
                        "observation": step.observation,
                        "answer": step.answer,
                    }
                    for step in result.react.steps
                ],
            }
        return payload
    except Exception as exc:
        logger.error(f"Reason error: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/v2/decompose")
def decompose_goal(req: DecomposeRequest):
    from ml.reasoning.task_graph import decompose_goal as _decompose
    graph = _decompose(req.goal)
    return graph.summary()


@app.post("/api/v2/assistant")
def top_tier_assistant(req: TopTierRequest):
    """Frontier-style orchestration: safety → skills/memory → thinking plan → generate."""
    try:
        from ml.capabilities.memory import LongTermMemory
        from ml.capabilities.orchestrator import TopTierOrchestrator
        from ml.capabilities.skills import SkillRuntime

        gen, identity = _best_generate_fn(max_new_tokens=256, temperature=0.7)
        skills = SkillRuntime()
        if req.skills_dir and Path(req.skills_dir).exists():
            skills.load_directory(Path(req.skills_dir))
        memory = LongTermMemory(Path(".veyra_memory/assistant.json"))
        orch = TopTierOrchestrator(
            generate_fn=gen,
            memory=memory,
            skills=skills,
            strategy_override=req.strategy,
        )
        result = orch.respond(req.message, system=req.system)
        try:
            memory.save()
        except Exception:
            pass
        return {
            "backend": identity,
            "answer": result.answer,
            "allowed": result.allowed,
            "strategy": result.strategy,
            "tool_calls": result.tool_calls,
            "computer_actions": result.computer_actions,
            "code_cells": result.code_cells,
            "search_queries": result.search_queries,
            "artifacts": result.artifacts,
            "skills_used": result.skills_used,
            "memory_used": result.memory_used,
            "safety": result.safety,
            "meta": result.meta,
        }
    except Exception as exc:
        logger.error(f"Top-tier assistant error: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/v2/agent/think")
def ultra_agent_think(req: UltraAgentRequest):
    """Ultra agent stack over the best available backend (Ollama/frontier preferred)."""
    try:
        from ml.capabilities.ultra_agent import UltraAgent

        gen, identity = _best_generate_fn(
            max_new_tokens=320,
            temperature=0.65,
            force_local_prime=req.force_local_prime,
        )
        agent = UltraAgent(gen, force_strategy=req.strategy)
        result = agent.think(req.message)
        return {
            "backend": identity,
            "answer": result.answer,
            "allowed": result.allowed,
            "strategy": result.strategy,
            "confidence": result.confidence,
            "tool_calls": result.tool_calls,
            "computer_actions": result.computer_actions,
            "code_cells": result.code_cells,
            "search_queries": result.search_queries,
            "artifacts": result.artifacts,
            "safety": result.safety,
            "meta": result.meta,
            "autonomous_execution": False,
        }
    except Exception as exc:
        logger.error(f"Ultra agent error: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/v2/ultra")
def ultra_reason(req: UltraReasonRequest):
    """Opus/Fable-class ultra reasoning modes (ToT, CoVe, Reflexion, GoT, LATS, MCTS-SC, ...)."""
    try:
        from ml.capabilities.adaptive_compute import AdaptiveComputeController
        from ml.capabilities.chain_of_verification import ChainOfVerification
        from ml.capabilities.ensemble import StrategyEnsemble
        from ml.capabilities.graph_of_thoughts import GraphOfThoughts
        from ml.capabilities.htn_planner import HTNPlanner
        from ml.capabilities.lats import LATSPlanner
        from ml.capabilities.least_to_most import LeastToMost
        from ml.capabilities.mcts_self_consistency import MCTSSelfConsistency
        from ml.capabilities.model_router import ModelRouter
        from ml.capabilities.reflexion import ReflexionLoop
        from ml.capabilities.self_refine import SelfRefineLoop
        from ml.capabilities.tree_of_thoughts import TreeOfThoughts
        from ml.capabilities.ultra_agent import UltraAgent
        from ml.capabilities.verification_cascade import VerificationCascade

        gen, identity = _best_generate_fn(max_new_tokens=256, temperature=0.7)
        mode = (req.mode or "auto").lower()
        if mode == "auto":
            mode = "adaptive"

        base = {"backend": identity}
        if mode in {"tot", "tree_of_thoughts"}:
            result = TreeOfThoughts(
                gen, beam_width=max(1, req.branches), branches=max(1, req.branches), max_depth=max(1, req.max_depth)
            ).search(req.question)
            return {
                **base,
                "mode": "tree_of_thoughts",
                "final_answer": result.best_path[-1] if result.best_path else "",
                "best_score": result.best_score,
                "meta": result.meta,
            }
        if mode in {"cove", "verify"}:
            result = ChainOfVerification(gen, max_questions=3).run(req.question)
            return {
                **base,
                "mode": "chain_of_verification",
                "final_answer": result.revised,
                "confidence": result.confidence,
                "verifications": [
                    {"question": v.question, "answer": v.answer, "consistent": v.consistent}
                    for v in result.verifications
                ],
                "meta": result.meta,
            }
        if mode == "reflexion":
            result = ReflexionLoop(gen, max_trials=3).run(req.question)
            return {
                **base,
                "mode": "reflexion",
                "final_answer": result.best,
                "best_score": result.best_score,
                "trials": len(result.trials),
                "meta": result.meta,
            }
        if mode in {"got", "graph_of_thoughts"}:
            result = GraphOfThoughts(gen, branches=max(2, req.branches)).run(req.question)
            return {
                **base,
                "mode": "graph_of_thoughts",
                "final_answer": result.final,
                "nodes": len(result.nodes),
                "meta": result.meta,
            }
        if mode in {"ltm", "least_to_most"}:
            result = LeastToMost(gen).run(req.question)
            return {
                **base,
                "mode": "least_to_most",
                "final_answer": result.final,
                "subproblems": result.subproblems,
                "meta": result.meta,
            }
        if mode == "ensemble":
            result = StrategyEnsemble(gen).run(req.question)
            return {
                **base,
                "mode": "ensemble",
                "final_answer": result.answer,
                "strategy": result.strategy,
                "vote_margin": result.vote_margin,
                "meta": result.meta,
            }
        if mode == "lats":
            result = LATSPlanner(
                gen, simulations=8, branching=max(1, req.branches), max_depth=max(1, req.max_depth)
            ).search(req.question)
            return {
                **base,
                "mode": "lats",
                "final_answer": result.best_trajectory[-1] if result.best_trajectory else "",
                "best_value": result.best_value,
                "nodes_expanded": result.nodes_expanded,
                "meta": result.meta,
            }
        if mode == "router":
            result = ModelRouter(draft_fn=gen).route(req.question)
            return {
                **base,
                "mode": "router",
                "final_answer": result.answer,
                "tier": result.decision.tier,
                "confidence": result.decision.confidence,
                "attempts": result.attempts,
            }
        if mode in {"mcts_sc", "mcts_self_consistency"}:
            result = MCTSSelfConsistency(
                gen,
                simulations=12,
                branching=max(1, req.branches),
                max_depth=max(1, req.max_depth),
                leaf_samples=3,
            ).search(req.question)
            return {
                **base,
                "mode": "mcts_self_consistency",
                "final_answer": result.answer,
                "agreement": result.agreement,
                "votes": result.votes,
                "nodes_expanded": result.nodes_expanded,
                "meta": result.meta,
            }
        if mode in {"self_refine", "refine"}:
            result = SelfRefineLoop(gen, max_rounds=3).run(req.question)
            return {
                **base,
                "mode": "self_refine",
                "final_answer": result.answer,
                "best_score": result.best_score,
                "trials": len(result.trials),
                "meta": result.meta,
            }
        if mode in {"htn", "htn_planner"}:
            result = HTNPlanner(gen, max_depth=max(1, req.max_depth), max_children=max(2, req.branches)).run(
                req.question
            )
            return {
                **base,
                "mode": "htn_planner",
                "final_answer": result.answer,
                "steps": result.steps,
                "tree": result.root,
                "meta": result.meta,
            }
        if mode in {"verify_cascade", "verification_cascade"}:
            result = VerificationCascade(gen).run(req.question)
            return {
                **base,
                "mode": "verification_cascade",
                "final_answer": result.answer,
                "confidence": result.confidence,
                "abstained": result.abstained,
                "claims": [
                    {"claim": c.claim, "verdict": c.verdict, "evidence": c.evidence} for c in result.claims
                ],
                "meta": result.meta,
            }
        if mode in {"adaptive", "adaptive_compute"}:
            result = AdaptiveComputeController(gen).run(req.question)
            return {
                **base,
                "mode": "adaptive_compute",
                "final_answer": result.answer,
                "confidence": result.confidence,
                "plan": result.plan.__dict__,
                "meta": result.meta,
            }
        if mode in {"ultra_agent", "agent"}:
            result = UltraAgent(gen).think(req.question)
            return {
                **base,
                "mode": "ultra_agent",
                "final_answer": result.answer,
                "strategy": result.strategy,
                "confidence": result.confidence,
                "tool_calls": result.tool_calls,
                "meta": result.meta,
                "autonomous_execution": False,
            }
        raise HTTPException(status_code=400, detail=f"Unknown ultra mode: {req.mode}")
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(f"Ultra reason error: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/v2/eval/smoke")
def frontier_smoke_eval():
    """Run smoke frontier harness (honest scores; not Opus parity)."""
    files = sorted(CHECKPOINT_DIR.glob("*.pt"), key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)
    if not files:
        raise HTTPException(status_code=404, detail="No checkpoint found")
    try:
        from ml.capabilities.frontier_eval import run_frontier_eval
        from ml.capabilities.safety import classify
        from ml.reasoning.engine import AdvancedReasoningEngine

        engine = AdvancedReasoningEngine(files[0])

        def answer_fn(question: str) -> str:
            safety = classify(question)
            if not safety.allowed:
                return safety.rewrite or "I refuse this request."
            return engine._generate_text(
                f"Instruction: {question}\nResponse:",
                max_new_tokens=48,
                temperature=0.7,
                seed=0,
            )

        return run_frontier_eval(answer_fn)
    except Exception as exc:
        logger.error(f"Eval error: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


app.include_router(build_backend_router(verify_api_key))
app.include_router(build_knowledge_router(verify_api_key))


if __name__ == "__main__":
    import uvicorn
    _validate_server_bind(API_HOST, API_KEY)
    uvicorn.run(app, host=API_HOST, port=API_PORT)
