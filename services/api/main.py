#!/usr/bin/env python3
"""FastAPI backend for Veyra Labs — real endpoints, no fake data."""
from __future__ import annotations

import logging
import os
import secrets
import time
import uuid
from pathlib import Path
from typing import Optional, Dict, Any, Literal

from fastapi import FastAPI, HTTPException, Request, Depends, Header, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from ml.models.transformer import Config, VeyraPrime
from ml.training.checkpoint import load_checkpoint
from ml.tokenizer.train_tokenizer import load_tokenizer
from ml.path_utils import resolve_portable_path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("veyra.api")

app = FastAPI(title="Veyra Labs API", version="0.2.0")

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
    "state": None,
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

    # Load latest checkpoint
    files = sorted(CHECKPOINT_DIR.glob("*.pt"), key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)
    if not files:
        raise HTTPException(status_code=404, detail="No compatible Veyra checkpoint found in " + str(CHECKPOINT_DIR))

    latest = files[0]
    latest_key = str(latest.resolve())
    if not _model_lifecycle["is_loaded"] or _model_lifecycle["checkpoint_path"] != latest_key:
        try:
            model, state, config = load_checkpoint(latest)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to load Veyra checkpoint '{latest.name}': {exc}") from exc

        recorded_tokenizer = state.get("tokenizer_path")
        tokenizer_override = os.getenv("VEYRA_TOKENIZER_PATH")
        if recorded_tokenizer and tokenizer_override:
            recorded = resolve_portable_path(recorded_tokenizer)
            configured = resolve_portable_path(tokenizer_override)
            if recorded.resolve() != configured.resolve():
                raise HTTPException(status_code=409, detail="Configured tokenizer does not match the checkpoint")

        tokenizer_path = resolve_portable_path(tokenizer_override or recorded_tokenizer or TOKENIZER_PATH)
        if not tokenizer_path.exists():
            raise HTTPException(status_code=404, detail="Tokenizer not found: " + str(tokenizer_path))

        try:
            tokenizer = load_tokenizer(tokenizer_path)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to load tokenizer '{tokenizer_path}': {exc}") from exc
        if tokenizer.get_vocab_size() != config.vocab_size:
            raise HTTPException(status_code=409, detail="Tokenizer vocabulary does not match the checkpoint")

        _model_lifecycle["model"] = model
        _model_lifecycle["config"] = config
        _model_lifecycle["tokenizer"] = tokenizer
        _model_lifecycle["state"] = state
        _model_lifecycle["checkpoint_path"] = latest_key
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


def _validate_stop(value):
    if value is None:
        return None
    values = [value] if isinstance(value, str) else value
    if not values:
        return None
    if len(values) > 8:
        raise ValueError("stop may contain at most 8 sequences")
    cleaned = []
    for item in values:
        if not isinstance(item, str) or not item or len(item) > 128:
            raise ValueError("stop sequences must be non-empty strings of at most 128 characters")
        cleaned.append(item)
    return cleaned if isinstance(value, list) else cleaned[0]


class GenerateRequest(BaseModel):
    prompt: str = "The quick brown fox"
    max_new_tokens: int = 20
    temperature: float = 1.0
    top_k: int = Field(default=50, ge=1, le=1000)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    seed: Optional[int] = None


class CompletionRequest(BaseModel):
    model: str = "veyra"
    prompt: str | list[str]
    max_tokens: int = Field(default=16, ge=1, le=512)
    temperature: float = Field(default=1.0, gt=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    top_k: int = Field(default=50, ge=1, le=1000)
    seed: Optional[int] = Field(default=None, ge=0)
    stream: bool = False
    stop: Optional[str | list[str]] = None

    @field_validator("prompt")
    @classmethod
    def prompt_must_not_be_empty(cls, value):
        if isinstance(value, str):
            if not value.strip():
                raise ValueError("prompt must not be empty")
        elif not value or any(not isinstance(item, str) or not item.strip() for item in value):
            raise ValueError("prompt must contain at least one non-empty string")
        return value

    @field_validator("stop")
    @classmethod
    def stop_must_be_safe(cls, value):
        return _validate_stop(value)


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str

    @field_validator("content")
    @classmethod
    def content_must_not_be_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("message content must not be empty")
        return value


class ChatCompletionRequest(BaseModel):
    model: str = "veyra"
    messages: list[ChatMessage]
    max_tokens: int = Field(default=16, ge=1, le=512)
    temperature: float = Field(default=1.0, gt=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    top_k: int = Field(default=50, ge=1, le=1000)
    seed: Optional[int] = Field(default=None, ge=0)
    stream: bool = False
    stop: Optional[str | list[str]] = None

    @field_validator("messages")
    @classmethod
    def messages_must_not_be_empty(cls, value):
        if not value:
            raise ValueError("messages must contain at least one message")
        return value

    @field_validator("stop")
    @classmethod
    def stop_must_be_safe(cls, value):
        return _validate_stop(value)


def _active_checkpoint_identity() -> tuple[Path, dict, Any, Any]:
    model, config, tokenizer = get_model()
    checkpoint_path = Path(_model_lifecycle["checkpoint_path"])
    state = _model_lifecycle["state"] or {}
    return checkpoint_path, state, config, tokenizer


def _model_id(checkpoint_path: Path) -> str:
    return checkpoint_path.name


def _validate_model_name(requested: str, checkpoint_path: Path) -> str:
    model_id = _model_id(checkpoint_path)
    aliases = {
        model_id,
        checkpoint_path.stem,
        "veyra",
        "veyra-prime",
        str(checkpoint_path),
        checkpoint_path.as_posix(),
    }
    if requested not in aliases:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown Veyra model '{requested}'. Available model: '{model_id}'",
        )
    return model_id


def _stop_sequences(request: Any) -> list[str]:
    stop = getattr(request, "stop", None)
    if stop is None:
        return []
    return [stop] if isinstance(stop, str) else [item for item in stop if item]


def _truncate_at_stops(text: str, stops: list[str]) -> tuple[str, bool]:
    earliest = len(text)
    found = False
    for candidate in stops:
        position = text.find(candidate)
        if position >= 0:
            earliest = min(earliest, position)
            found = True
    return text[:earliest], found


def _safe_stream_fragment(pending: str, chunk: str, stops: list[str]) -> tuple[str, str, bool]:
    combined = pending + chunk
    truncated, stopped = _truncate_at_stops(combined, stops)
    if stopped:
        return truncated, "", True
    if stops:
        longest_prefix = 0
        for length in range(1, len(combined) + 1):
            suffix = combined[-length:]
            if any(stop.startswith(suffix) for stop in stops):
                longest_prefix = length
        if longest_prefix:
            return combined[:-longest_prefix], combined[-longest_prefix:], False
    return combined, "", False


def _prepare_veyra(prompt: str, request: Any):
    checkpoint_path, state, config, tokenizer = _active_checkpoint_identity()
    eos_token_id = tokenizer.token_to_id("</s>")
    pad_token_id = tokenizer.token_to_id("<pad>")
    if eos_token_id is None or pad_token_id is None:
        raise HTTPException(status_code=409, detail="Tokenizer must define </s> and <pad> tokens")

    encoding = tokenizer.encode(prompt, add_special_tokens=False)
    if not encoding.ids:
        raise HTTPException(status_code=422, detail="Prompt produced no input tokens")

    prompt_tokens = len(encoding.ids)
    if prompt_tokens >= config.context_length:
        raise HTTPException(
            status_code=422,
            detail=f"Prompt has {prompt_tokens} tokens; it must be shorter than the checkpoint context length {config.context_length}",
        )
    if prompt_tokens + request.max_tokens > config.context_length:
        raise HTTPException(
            status_code=422,
            detail=f"Prompt ({prompt_tokens} tokens) plus max_tokens ({request.max_tokens}) exceeds checkpoint context length {config.context_length}",
        )
    import torch
    model = _model_lifecycle["model"]
    input_ids = torch.tensor([encoding.ids], dtype=torch.long, device=model.device)
    model.eval()
    identity = {
        "checkpoint": str(checkpoint_path),
        "model": _model_id(checkpoint_path),
        "step": state.get("step"),
        "vocab_size": config.vocab_size,
        "context_length": config.context_length,
    }
    return model, tokenizer, eos_token_id, pad_token_id, input_ids, prompt_tokens, identity


def _iter_veyra(prompt: str, request: Any):
    model, tokenizer, eos_token_id, pad_token_id, input_ids, prompt_tokens, identity = _prepare_veyra(prompt, request)
    stopped_by_eos = False
    completion_tokens = 0
    for token_tensor in model.generate_stream(
        input_ids,
        max_new_tokens=request.max_tokens,
        temperature=request.temperature,
        top_k=request.top_k,
        top_p=request.top_p,
        seed=request.seed,
        eos_token_id=eos_token_id,
        pad_token_id=pad_token_id,
    ):
        token_id = int(token_tensor.detach().cpu().reshape(-1)[0].item())
        if token_id == eos_token_id:
            stopped_by_eos = True
            yield "", stopped_by_eos, completion_tokens, prompt_tokens, identity
            break
        completion_tokens += 1
        yield tokenizer.decode([token_id]), stopped_by_eos, completion_tokens, prompt_tokens, identity


def _generate_veyra(prompt: str, request: Any) -> tuple[str, dict]:
    raw_parts = []
    eos_seen = False
    completion_tokens = 0
    prompt_tokens = 0
    identity = {}
    for chunk, eos_seen, completion_tokens, prompt_tokens, identity in _iter_veyra(prompt, request):
        raw_parts.append(chunk)

    raw_text = "".join(raw_parts)
    stops = _stop_sequences(request)
    text, stopped_by_stop = _truncate_at_stops(raw_text, stops)
    usage = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }
    identity["_finish_reason"] = "stop" if eos_seen or stopped_by_stop else "length"
    return text, usage | identity


@app.get("/v1/status")
def v1_status(_request_id: str = Depends(verify_api_key)):
    if not CHECKPOINT_DIR.exists():
        return JSONResponse(status_code=404, content={"status": "unavailable", "detail": "Checkpoint directory not found"})
    files = sorted(CHECKPOINT_DIR.glob("*.pt"), key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)
    if not files:
        return JSONResponse(status_code=404, content={"status": "unavailable", "detail": "No Veyra checkpoint found"})
    try:
        model, config, tokenizer = get_model()
        checkpoint_path = Path(_model_lifecycle["checkpoint_path"])
        state = _model_lifecycle["state"] or {}
        return {
            "status": "ready",
            "loaded": True,
            "capability_status": "experimental",
            "checkpoint": str(checkpoint_path),
            "model": checkpoint_path.name,
            "step": state.get("step"),
            "vocab_size": config.vocab_size,
            "context_length": config.context_length,
            "streaming": hasattr(model, "generate_stream"),
            "generation_quality_validated": False,
        }
    except HTTPException as exc:
        return JSONResponse(status_code=exc.status_code, content={"status": "degraded", "detail": exc.detail})


@app.get("/v1/health")
def v1_health(_request_id: str = Depends(verify_api_key)):
    if CHECKPOINT_DIR.exists() and any(CHECKPOINT_DIR.glob("*.pt")):
        try:
            checkpoint_path, state, config, _ = _active_checkpoint_identity()
            return {
                "status": "ok",
                "service": "veyra-api",
                "checkpoint": str(checkpoint_path),
                "step": state.get("step"),
                "vocab_size": config.vocab_size,
                "capability_status": "experimental",
            }
        except HTTPException as exc:
            return JSONResponse(
                status_code=exc.status_code,
                content={"detail": exc.detail, "status": "degraded"},
            )
    return JSONResponse(
        status_code=404,
        content={"status": "degraded", "detail": "No compatible Veyra checkpoint found"},
    )


@app.get("/v1/models")
def v1_models(_request_id: str = Depends(verify_api_key)):
    checkpoint_path, state, config, _ = _active_checkpoint_identity()
    model_id = _model_id(checkpoint_path)
    created = int(checkpoint_path.stat().st_mtime)
    return {
        "object": "list",
        "data": [{
            "id": model_id,
            "object": "model",
            "created": created,
            "owned_by": "veyra",
            "checkpoint": str(checkpoint_path),
            "step": state.get("step"),
            "vocab_size": config.vocab_size,
            "context_length": config.context_length,
            "capability_status": "experimental",
            "generation_quality_validated": False,
        }],
    }


def _chat_prompt(messages: list[ChatMessage]) -> str:
    parts = [f"{message.role}: {message.content}" for message in messages]
    if not messages or messages[-1].role != "assistant":
        parts.append("assistant:")
    return "\n".join(parts)


@app.post("/v1/completions")
def v1_completions(req: CompletionRequest, _request_id: str = Depends(verify_api_key)):
    if isinstance(req.prompt, list):
        raise HTTPException(status_code=422, detail="A completion request must use a single prompt string")

    checkpoint_path, _, _, _ = _active_checkpoint_identity()
    model_id = _validate_model_name(req.model, checkpoint_path)
    created = int(time.time())

    if req.stream:
        completion_id = "cmpl-" + uuid.uuid4().hex

        def event_stream():
            pending = ""
            finish_reason = "length"
            for chunk, eos_seen, _completion_tokens, _prompt_tokens, _identity in _iter_veyra(req.prompt, req):
                if eos_seen:
                    finish_reason = "stop"
                    break
                fragment, pending, stopped = _safe_stream_fragment(pending, chunk, _stop_sequences(req))
                if stopped:
                    finish_reason = "stop"
                    if fragment:
                        payload = {
                            "id": completion_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_id,
                            "choices": [{"text": fragment, "index": 0, "finish_reason": None}],
                        }
                        yield f"data: {__import__('json').dumps(payload)}\n\n"
                    break
                if fragment:
                    payload = {
                        "id": completion_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model_id,
                        "choices": [{"text": fragment, "index": 0, "finish_reason": None}],
                    }
                    yield f"data: {__import__('json').dumps(payload)}\n\n"
            if pending:
                payload = {
                    "id": completion_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_id,
                    "choices": [{"text": pending, "index": 0, "finish_reason": None}],
                }
                yield f"data: {__import__('json').dumps(payload)}\n\n"
            final_payload = {
                "id": completion_id,
                "object": "text_completion",
                "created": created,
                "model": model_id,
                "choices": [{"text": "", "index": 0, "finish_reason": finish_reason}],
            }
            yield f"data: {__import__('json').dumps(final_payload)}\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(event_stream(), media_type="text/event-stream")

    text, metadata = _generate_veyra(req.prompt, req)
    finish_reason = metadata["_finish_reason"]
    return {
        "id": "cmpl-" + uuid.uuid4().hex,
        "object": "text_completion",
        "created": created,
        "model": model_id,
        "choices": [{"text": text, "index": 0, "finish_reason": finish_reason}],
        "usage": {key: metadata[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens")},
        "checkpoint": metadata["checkpoint"],
        "checkpoint_step": metadata["step"],
    }


@app.post("/v1/chat/completions")
def v1_chat_completions(req: ChatCompletionRequest, _request_id: str = Depends(verify_api_key)):
    checkpoint_path, _, _, _ = _active_checkpoint_identity()
    model_id = _validate_model_name(req.model, checkpoint_path)
    prompt = _chat_prompt(req.messages)
    created = int(time.time())

    if req.stream:
        completion_id = "chatcmpl-" + uuid.uuid4().hex

        def event_stream():
            pending = ""
            finish_reason = "length"
            first_chunk = True
            for chunk, eos_seen, _completion_tokens, _prompt_tokens, _identity in _iter_veyra(prompt, req):
                if eos_seen:
                    finish_reason = "stop"
                    break
                fragment, pending, stopped = _safe_stream_fragment(pending, chunk, _stop_sequences(req))
                if stopped:
                    finish_reason = "stop"
                    if fragment:
                        payload = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [{
                                "index": 0,
                                "delta": {"role": "assistant", "content": fragment} if first_chunk else {"content": fragment},
                                "finish_reason": None,
                            }],
                        }
                        yield f"data: {__import__('json').dumps(payload)}\n\n"
                        first_chunk = False
                    break
                if fragment:
                    payload = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{
                            "index": 0,
                            "delta": {"role": "assistant", "content": fragment} if first_chunk else {"content": fragment},
                            "finish_reason": None,
                        }],
                    }
                    yield f"data: {__import__('json').dumps(payload)}\n\n"
                    first_chunk = False
            if pending:
                payload = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{
                        "index": 0,
                        "delta": {"role": "assistant", "content": pending} if first_chunk else {"content": pending},
                        "finish_reason": None,
                    }],
                }
                yield f"data: {__import__('json').dumps(payload)}\n\n"
            final_payload = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_id,
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
            }
            yield f"data: {__import__('json').dumps(final_payload)}\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(event_stream(), media_type="text/event-stream")

    text, metadata = _generate_veyra(prompt, req)
    finish_reason = metadata["_finish_reason"]
    return {
        "id": "chatcmpl-" + uuid.uuid4().hex,
        "object": "chat.completion",
        "created": created,
        "model": model_id,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish_reason}],
        "usage": {key: metadata[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens")},
        "checkpoint": metadata["checkpoint"],
        "checkpoint_step": metadata["step"],
    }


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


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
