#!/usr/bin/env python3
"""FastAPI backend for Veyra Labs — real endpoints, no fake data."""
from __future__ import annotations

import json
import logging
import os
import secrets
import time
import uuid
from pathlib import Path
from typing import Optional, Dict, Any, List, Literal

from fastapi import FastAPI, HTTPException, Request, Depends, Header, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from ml.models.transformer import Config, VeyraPrime
from ml.serving.backends import (
    SELECTABLE_STATUSES,
    artifact_manifest_from_record,
    manifest_sha256,
)
from ml.training.checkpoint import load_checkpoint
from ml.tokenizer.schema import VeyraChatTemplate
from ml.tokenizer.train_tokenizer import load_tokenizer
from services.api import model_service
from services.api.auth import Principal, principal_for_token
from services.api.backend_routes import build_backend_router
from services.api.training_jobs import TrainingJobManager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("veyra.api")

app = FastAPI(title="Veyra Labs API", version="0.6.0")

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

# Registry-backed /v1 model catalog. Backends are attached explicitly by the
# process that owns them; none are attached by default, so an approved model
# without a loaded backend returns 503 instead of falling back to arbitrary
# weights or the newest checkpoint on disk.
_model_service = model_service.ModelService()

# Repository root, used by the persistent training-job store.
_REPO_ROOT = Path(__file__).resolve().parents[2]

# Protected admin/deployment surface. Mutations get their own, tighter bucket
# on top of the regular per-client rate limit.
ADMIN_RATE_LIMIT = int(os.getenv("VEYRA_ADMIN_RATE_LIMIT", "30"))

# Persistent training-job store shared by the admin read-only routes. The
# SQLite database is only created on first use.
_training_jobs = TrainingJobManager(
    _REPO_ROOT,
    Path(os.getenv("VEYRA_STATE_DB", "runs/state.sqlite3")),
)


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
async def verify_api_key(request: Request, authorization: Optional[str] = Header(None)) -> str:
    """Verify API key if authentication is enabled."""
    # Generate request ID for audit
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4())[:8])
    request.state.request_id = request_id

    # Check rate limit
    client_ip = request.client.host if request.client else "unknown"
    await check_rate_limit(client_ip, request_id)

    # Verify API key if configured
    if API_KEY:
        if not authorization or not authorization.startswith("Bearer "):
            logger.warning(f"[{request_id}] Missing or invalid Authorization header from {client_ip}")
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required",
                headers={"WWW-Authenticate": "Bearer"},
            )
        token = authorization[7:]  # Remove "Bearer "
        if not secrets.compare_digest(token, API_KEY):
            logger.warning(f"[{request_id}] Invalid API key from {client_ip}")
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid API key",
                headers={"WWW-Authenticate": "Bearer"},
            )

    return request_id


async def check_rate_limit(
    client_ip: str,
    request_id: str,
    limit: Optional[int] = None,
) -> None:
    """Simple in-memory rate limiting."""
    # Read the module attribute at call time so tests can patch it.
    if limit is None:
        limit = RATE_LIMIT_REQUESTS
    now = time.time()
    minute_ago = now - 60

    if client_ip not in _rate_limit_store:
        _rate_limit_store[client_ip] = []

    # Clean old entries
    _rate_limit_store[client_ip] = [ts for ts in _rate_limit_store[client_ip] if ts > minute_ago]

    if len(_rate_limit_store[client_ip]) >= limit:
        logger.warning(f"[{request_id}] Rate limit exceeded for {client_ip}")
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded",
        )

    _rate_limit_store[client_ip].append(now)


# ---------------------------------------------------------------------------
# Admin authentication
# ---------------------------------------------------------------------------

# Values that never count as real release provenance.
_PLACEHOLDER_VALUES = frozenset({
    "", "unknown", "n/a", "na", "none", "null", "todo", "tbd",
    "placeholder", "unpinned", "pending", "-",
})


def _is_placeholder(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in _PLACEHOLDER_VALUES
    return False


def _bearer_token(authorization: Optional[str]) -> Optional[str]:
    if authorization and authorization.startswith("Bearer "):
        return authorization[7:]
    return None


async def require_admin(
    request: Request,
    authorization: Optional[str] = Header(None),
) -> Principal:
    """Authenticate an admin request and require the admin role.

    Reuses ``verify_api_key`` (rate limiting + API-key check) and then the
    principal/role model from ``services.api.auth``. Admin routes fail closed:
    when neither ``VEYRA_API_KEY`` nor ``VEYRA_API_PRINCIPALS`` is configured
    the request is rejected instead of being treated as anonymous local dev.
    """
    request_id = await verify_api_key(request, authorization)
    principal_config = os.getenv("VEYRA_API_PRINCIPALS")
    if not API_KEY and not principal_config:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Admin API requires VEYRA_API_KEY or VEYRA_API_PRINCIPALS to be configured",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        principal = principal_for_token(
            _bearer_token(authorization),
            api_key=API_KEY,
            principal_config=principal_config,
            default_tenant=os.getenv("VEYRA_TENANT_ID", "local"),
        )
    except ValueError as exc:
        logger.error(f"[{request_id}] Invalid API principal configuration: {exc}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="API principal configuration is invalid",
        )
    if principal is None:
        logger.warning(f"[{request_id}] Unauthenticated admin request")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if not principal.permits("admin:only"):
        logger.warning(f"[{request_id}] Admin permission denied for {principal.principal_id}")
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Permission denied",
        )
    request.state.principal = principal
    return principal


async def _enforce_admin_rate_limit(request: Request, request_id: str) -> None:
    """Apply a tighter, separately tracked limit to admin mutations."""
    client_ip = request.client.host if request.client else "unknown"
    await check_rate_limit(f"admin:{client_ip}", request_id, limit=ADMIN_RATE_LIMIT)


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
    max_new_tokens: int = 20
    temperature: float = 1.0
    top_k: int = 50
    top_p: float = 0.9
    seed: Optional[int] = None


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
    mode: str = "auto"  # auto|tot|cove|reflexion|got|ltm|ensemble|lats|router
    max_depth: int = 2
    branches: int = 2


class ChatMessage(BaseModel):
    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: str = Field(default="", max_length=200_000)
    name: Optional[str] = Field(default=None, max_length=128)


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible chat request with an explicit sampling surface."""
    model: Optional[str] = Field(default=None, min_length=1, max_length=256)
    messages: List[ChatMessage] = Field(min_length=1, max_length=256)
    max_tokens: Optional[int] = Field(default=None, ge=1, le=model_service.MAX_OUTPUT_TOKENS)
    temperature: float = Field(default=1.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    top_k: Optional[int] = Field(default=None, ge=1)
    stop: List[str] = Field(default_factory=list)
    stream: bool = False

    @field_validator("stop", mode="before")
    @classmethod
    def _normalize_stop(cls, value):
        if value is None:
            return []
        markers = [value] if isinstance(value, str) else list(value)
        if len(markers) > model_service.MAX_STOP_SEQUENCES:
            raise ValueError(
                f"stop accepts at most {model_service.MAX_STOP_SEQUENCES} sequences"
            )
        for marker in markers:
            if not isinstance(marker, str) or not 1 <= len(marker) <= model_service.MAX_STOP_LENGTH:
                raise ValueError(
                    "each stop sequence must be a string of "
                    f"1-{model_service.MAX_STOP_LENGTH} characters"
                )
        return markers


_CHAT_TEMPLATE = VeyraChatTemplate()


def format_chat_prompt(messages: List[ChatMessage]) -> str:
    """Render messages with the repository's canonical chat template."""
    rendered: List[Dict[str, Any]] = []
    for message in messages:
        role = "system" if message.role == "developer" else message.role
        entry: Dict[str, Any] = {"role": role, "content": message.content}
        if message.name:
            entry["name"] = message.name
        rendered.append(entry)
    return _CHAT_TEMPLATE.format_messages(rendered, add_generation_prompt=True)


def _sse_event(payload: Dict[str, Any]) -> str:
    return "data: " + json.dumps(payload, separators=(",", ":"), default=str) + "\n\n"


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "veyra-api"}


@app.get("/api/system")
def system_info():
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
def list_models():
    # List available checkpoints as model versions
    checkpoints = []
    if CHECKPOINT_DIR.exists():
        for p in CHECKPOINT_DIR.glob("*.pt"):
            checkpoints.append({"file": p.name, "path": str(p)})
    return {"available_checkpoints": checkpoints}


@app.get("/api/checkpoints")
def list_checkpoints():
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
def training_config():
    return {
        "batch_size": int(os.getenv("VEYRA_BATCH_SIZE", "4")),
        "lr": float(os.getenv("VEYRA_LR", "0.001")),
        "steps": int(os.getenv("VEYRA_STEPS", "50")),
        "checkpoint_interval": int(os.getenv("VEYRA_CHECKPOINT_INTERVAL", "10")),
        "device": "cpu",  # Always CPU on this environment
    }


@app.post("/api/generate")
def generate(req: GenerateRequest):
    try:
        # Load latest checkpoint for inference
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
        eos_token_id = tokenizer.token_to_id("</s>")
        pad_token_id = tokenizer.token_to_id("<pad>")
        if eos_token_id is None or pad_token_id is None:
            raise HTTPException(status_code=409, detail="Tokenizer must define </s> and <pad> tokens")
        import torch
        encoding = tokenizer.encode(req.prompt, add_special_tokens=False)
        if not encoding.ids:
            raise HTTPException(status_code=422, detail="Prompt produced no input tokens")
        input_ids = torch.tensor([encoding.ids], dtype=torch.long)
        model.eval()
        with torch.no_grad():
            output_ids = model.generate(
                input_ids,
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature,
                top_k=req.top_k,
                top_p=req.top_p,
                seed=req.seed,
                eos_token_id=eos_token_id,
                pad_token_id=pad_token_id,
                use_cache=True,
            )
        text = tokenizer.decode(output_ids[0].tolist())
        return {
            "checkpoint": str(latest),
            "step": state.get("step"),
            "prompt": req.prompt,
            "output": text,
            "settings": req.model_dump(),
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(f"Generate error: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/evaluations")
def evaluations():
    # Return evaluation results from saved files in runs/ or from memory
    # For Phase 1, return an empty list or load from file if present
    result_path = Path("runs/evaluation_result.json")
    if result_path.exists():
        import json
        return json.loads(result_path.read_text())
    return {"results": []}


@app.get("/api/training/{run_id}")
def get_training(run_id: str):
    # For simplicity, treat run_id as a checkpoint name or step reference
    return {
        "run_id": run_id,
        "status": "completed" if run_id.startswith("step_") else "unknown",
        "checkpoint_dir": str(CHECKPOINT_DIR.absolute()),
    }


@app.get("/api/training/{run_id}/logs")
def training_logs(run_id: str):
    # Return recent training logs (simplified for Phase 1)
    return {"run_id": run_id, "logs": [f"Training run {run_id} — see backend console for full logs."]}


@app.post("/api/evaluate")
def evaluate():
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
        },
        "top_tier": registry.summary(),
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
    files = sorted(CHECKPOINT_DIR.glob("*.pt"), key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)
    if not files:
        raise HTTPException(status_code=404, detail="No checkpoint found")
    try:
        from ml.capabilities.memory import LongTermMemory
        from ml.capabilities.orchestrator import TopTierOrchestrator
        from ml.capabilities.skills import SkillRuntime
        from ml.reasoning.engine import AdvancedReasoningEngine

        engine = AdvancedReasoningEngine(files[0])
        skills = SkillRuntime()
        if req.skills_dir and Path(req.skills_dir).exists():
            skills.load_directory(Path(req.skills_dir))
        memory = LongTermMemory(Path(".veyra_memory/assistant.json"))
        orch = TopTierOrchestrator(
            generate_fn=lambda prompt: engine._generate_text(prompt, max_new_tokens=64, temperature=0.8),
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
            "checkpoint": str(files[0]),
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


@app.post("/api/v2/ultra")
def ultra_reason(req: UltraReasonRequest):
    """Opus/Fable-class ultra reasoning modes (ToT, CoVe, Reflexion, GoT, LATS, ...)."""
    files = sorted(CHECKPOINT_DIR.glob("*.pt"), key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)
    if not files:
        raise HTTPException(status_code=404, detail="No checkpoint found")
    try:
        from ml.capabilities.chain_of_verification import ChainOfVerification
        from ml.capabilities.ensemble import StrategyEnsemble
        from ml.capabilities.graph_of_thoughts import GraphOfThoughts
        from ml.capabilities.lats import LATSPlanner
        from ml.capabilities.least_to_most import LeastToMost
        from ml.capabilities.model_router import ModelRouter
        from ml.capabilities.reflexion import ReflexionLoop
        from ml.capabilities.tree_of_thoughts import TreeOfThoughts
        from ml.reasoning.engine import AdvancedReasoningEngine

        engine = AdvancedReasoningEngine(files[0])
        gen = lambda prompt: engine._generate_text(prompt, max_new_tokens=48, temperature=0.8)
        mode = (req.mode or "auto").lower()
        if mode == "auto":
            mode = "cove" if len(req.question.split()) < 20 else "tot"

        if mode in {"tot", "tree_of_thoughts"}:
            result = TreeOfThoughts(
                gen, beam_width=max(1, req.branches), branches=max(1, req.branches), max_depth=max(1, req.max_depth)
            ).search(req.question)
            return {
                "checkpoint": str(files[0]),
                "mode": "tree_of_thoughts",
                "final_answer": result.best_path[-1] if result.best_path else "",
                "best_score": result.best_score,
                "meta": result.meta,
            }
        if mode in {"cove", "verify"}:
            result = ChainOfVerification(gen, max_questions=3).run(req.question)
            return {
                "checkpoint": str(files[0]),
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
                "checkpoint": str(files[0]),
                "mode": "reflexion",
                "final_answer": result.best,
                "best_score": result.best_score,
                "trials": len(result.trials),
                "meta": result.meta,
            }
        if mode in {"got", "graph_of_thoughts"}:
            result = GraphOfThoughts(gen, branches=max(2, req.branches)).run(req.question)
            return {
                "checkpoint": str(files[0]),
                "mode": "graph_of_thoughts",
                "final_answer": result.final,
                "nodes": len(result.nodes),
                "meta": result.meta,
            }
        if mode in {"ltm", "least_to_most"}:
            result = LeastToMost(gen).run(req.question)
            return {
                "checkpoint": str(files[0]),
                "mode": "least_to_most",
                "final_answer": result.final,
                "subproblems": result.subproblems,
                "meta": result.meta,
            }
        if mode == "ensemble":
            result = StrategyEnsemble(gen).run(req.question)
            return {
                "checkpoint": str(files[0]),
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
                "checkpoint": str(files[0]),
                "mode": "lats",
                "final_answer": result.best_trajectory[-1] if result.best_trajectory else "",
                "best_value": result.best_value,
                "nodes_expanded": result.nodes_expanded,
                "meta": result.meta,
            }
        if mode == "router":
            result = ModelRouter(draft_fn=gen).route(req.question)
            return {
                "checkpoint": str(files[0]),
                "mode": "router",
                "final_answer": result.answer,
                "tier": result.decision.tier,
                "confidence": result.decision.confidence,
                "attempts": result.attempts,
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


# ---------------------------------------------------------------------------
# Versioned /v1 surface: registry-backed catalog + OpenAI-compatible chat
# ---------------------------------------------------------------------------
# All legacy /api routes above are unchanged. These routes resolve model
# identity only through _model_service (ml/registry/registry.py): there is no
# checkpoint-directory scan and no implicit "newest .pt" fallback.

app.include_router(build_backend_router(verify_api_key))


@app.get("/v1/models")
def list_v1_models(_request_id: str = Depends(verify_api_key)):
    """OpenAI-style model list containing only selectable registry records."""
    entries = _model_service.entries()
    return {
        "object": "list",
        "data": [entry.to_openai_dict() for entry in entries],
        "default_model_id": _model_service.default_model_id(),
    }


@app.get("/v1/models/{model_id:path}")
def get_v1_model(model_id: str, _request_id: str = Depends(verify_api_key)):
    """Release metadata and provenance for one selectable model."""
    try:
        entry = _model_service.entry(model_id)
    except model_service.UnknownModelError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return entry.to_provenance_dict()


@app.post("/v1/chat/completions")
def chat_completions(req: ChatCompletionRequest, _request_id: str = Depends(verify_api_key)):
    """OpenAI-compatible chat completions (streaming and non-streaming)."""
    model_id = req.model or _model_service.default_model_id()
    if not model_id:
        raise HTTPException(status_code=404, detail="No model is available in the approved catalog")

    prompt = format_chat_prompt(req.messages)
    try:
        backend, prompt_tokens, max_tokens = _model_service.prepare_generation(
            model_id, prompt, req.max_tokens
        )
    except model_service.UnknownModelError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except model_service.BackendNotLoadedError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except (
        model_service.ContextLengthExceededError,
        model_service.InvalidGenerationRequestError,
    ) as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    completion_id = "chatcmpl-" + uuid.uuid4().hex
    created = int(time.time())
    sampling = {
        "max_tokens": max_tokens,
        "temperature": req.temperature,
        "top_p": req.top_p,
        "top_k": req.top_k,
        "stop": req.stop,
    }

    if req.stream:
        def event_stream():
            yield _sse_event({
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_id,
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
            })
            finish_reason = "stop"
            completion_tokens = 0
            try:
                for chunk in backend.generate_stream(prompt, **sampling):
                    completion_tokens += chunk.token_count
                    if chunk.finish_reason:
                        finish_reason = chunk.finish_reason
                    if chunk.text:
                        yield _sse_event({
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [{
                                "index": 0,
                                "delta": {"content": chunk.text},
                                "finish_reason": None,
                            }],
                        })
            except Exception as exc:  # noqa: BLE001 - stream must stay well-formed
                logger.error(f"[{_request_id}] Streaming generation failed: {exc}")
                yield _sse_event({
                    "error": {"message": "Generation failed", "type": "server_error"},
                })
            else:
                yield _sse_event({
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                    },
                })
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    try:
        result = backend.generate(prompt, **sampling)
    except model_service.BackendNotLoadedError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:  # noqa: BLE001 - never expose internals to clients
        logger.error(f"[{_request_id}] Chat generation failed: {exc}")
        raise HTTPException(status_code=500, detail="Generation failed")

    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": model_id,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": result.text},
            "finish_reason": result.finish_reason,
        }],
        "usage": {
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "total_tokens": result.total_tokens,
        },
    }


# ---------------------------------------------------------------------------
# Protected admin / deployment surface
# ---------------------------------------------------------------------------
# Every route below depends on require_admin: authentication is mandatory
# (no anonymous local-dev fallback) and only the admin role may use it.


@app.post("/admin/models/{model_id:path}/activate")
async def admin_activate_model(
    model_id: str,
    request: Request,
    principal: Principal = Depends(require_admin),
):
    """Activate a verified registry release as the default serving model.

    Only validated/deployed, licensed records whose pinned artifact manifest
    and tokenizer hashes re-derive exactly are accepted. The default alias is
    updated atomically through the registry ``AliasStore`` (audit-logged and
    rollback-able) and the previous value is returned in the response.
    """
    request_id = getattr(request.state, "request_id", "unknown")
    await _enforce_admin_rate_limit(request, request_id)

    registry = _model_service.registry
    record = registry.get(model_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Unknown model {model_id!r}")
    if record.status not in SELECTABLE_STATUSES:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Model {model_id!r} is {record.status!r}; "
                "only validated or deployed releases can be activated"
            ),
        )
    if _is_placeholder(record.license) and _is_placeholder(record.license_evidence):
        raise HTTPException(
            status_code=409,
            detail=f"Model {model_id!r} has no license or license evidence recorded",
        )

    manifest = artifact_manifest_from_record(record)
    if set(manifest) != {"weights", "tokenizer"}:
        raise HTTPException(
            status_code=409,
            detail="Model record must pin both the weights and tokenizer hashes",
        )
    computed_manifest = manifest_sha256(manifest)
    recorded_manifest = (record.artifact_manifest_sha256 or "").strip().lower()
    if not recorded_manifest:
        raise HTTPException(
            status_code=409,
            detail="Model record has no artifact manifest hash to verify",
        )
    if computed_manifest is None or not secrets.compare_digest(computed_manifest, recorded_manifest):
        raise HTTPException(
            status_code=409,
            detail="Artifact manifest hash does not match the registry record",
        )

    # When a backend is already attached, its own manifest must agree too.
    backend = _model_service.backend(model_id)
    if backend is not None and backend.metadata.model_id == model_id:
        backend_manifest = backend.metadata.artifact_manifest_sha256()
        if backend_manifest is None or not secrets.compare_digest(
            backend_manifest, computed_manifest
        ):
            raise HTTPException(
                status_code=409,
                detail="Attached backend artifact manifest does not match the registry record",
            )

    alias_store = registry.aliases
    previous = alias_store.get("default_release")
    reason = f"admin activation by {principal.principal_id} (request {request_id})"
    alias_store.set("default_release", model_id, reason=reason)
    default_model_id = alias_store.get("default_release")

    logger.info(
        f"[{request_id}] Activated {model_id!r} as default release "
        f"(previous: {previous!r}) by {principal.principal_id}"
    )
    return {
        "object": "admin.model_activation",
        "model_id": model_id,
        "default_model_id": default_model_id,
        "previous_default_model_id": previous,
        "alias": "default_release",
        "registry_status": record.status,
        "provenance": {
            "publisher": record.publisher,
            "origin": record.origin,
            "revision": record.revision,
            "license": record.license,
            "license_url": record.license_url,
            "source_commit": record.source_commit,
            "training_run_id": record.training_run_id,
            "dataset_manifest_sha256": record.dataset_manifest_sha256,
            "evaluation_report": record.evaluation_report,
            "artifact_manifest": manifest,
            "artifact_manifest_sha256": computed_manifest,
            "tokenizer_sha256": record.tokenizer_sha256,
        },
        "audit": {
            "action": "activate",
            "alias": "default_release",
            "from": previous,
            "to": default_model_id,
            "principal_id": principal.principal_id,
            "tenant_id": principal.tenant_id,
            "request_id": request_id,
            "timestamp": time.time(),
            "reason": reason,
        },
    }


@app.get("/admin/training/jobs")
def admin_list_training_jobs(principal: Principal = Depends(require_admin)):
    """List the caller tenant's training jobs (read-only)."""
    return {"jobs": _training_jobs.list(tenant_id=principal.tenant_id)}


@app.get("/admin/training/jobs/{job_id}")
def admin_get_training_job(job_id: str, principal: Principal = Depends(require_admin)):
    """One training job's status record (read-only)."""
    job = _training_jobs.get(job_id, tenant_id=principal.tenant_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Unknown training job {job_id!r}")
    return job


@app.get("/admin/training/jobs/{job_id}/logs")
def admin_get_training_job_logs(job_id: str, principal: Principal = Depends(require_admin)):
    """Bounded tail of one training job's log (read-only)."""
    job, content, truncated = _training_jobs.logs(job_id, tenant_id=principal.tenant_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Unknown training job {job_id!r}")
    return {"job": job, "logs": content, "truncated": truncated}


@app.get("/health/live")
def health_live():
    """Liveness: the process is up and serving HTTP."""
    return {"status": "alive", "service": "veyra-api"}


@app.get("/health/ready")
def health_ready():
    """Readiness: at least one approved model has a loaded, ready backend."""
    payload = _model_service.health()
    if not _model_service.ready():
        return JSONResponse(status_code=503, content=payload)
    return payload


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
