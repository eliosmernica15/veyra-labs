#!/usr/bin/env python3
"""FastAPI backend for Veyra Labs — real endpoints, no fake data (ASCEND-5).

Security defaults: binds 127.0.0.1 unless VEYRA_API_HOST overrides,
optional Bearer API key (VEYRA_API_KEY), per-IP rate limiting, request
size caps, CORS/trusted-host allowlists from env. Model lifecycle is
managed (load once, reuse) with tokenizer-compatibility verification.
Every response that involves generation carries explicit provenance:
native weights vs foundation weights vs deterministic tool vs retrieval
are never blended into one unattributed answer.
"""
from __future__ import annotations

import base64
import logging
import os
import secrets
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from ml.tokenizer.train_tokenizer import load_tokenizer
from ml.training.checkpoint import load_checkpoint

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("veyra.api")

app = FastAPI(title="Veyra Labs API", version="0.3.0")

API_HOST = os.getenv("VEYRA_API_HOST", "127.0.0.1")  # localhost by default (preview sets 0.0.0.0)
API_PORT = int(os.getenv("VEYRA_API_PORT", "8000"))
API_KEY = os.getenv("VEYRA_API_KEY")  # None = local-dev mode (documented); set in any shared deployment
CORS_ALLOW_ORIGINS = os.getenv("VEYRA_CORS_ORIGINS", "http://localhost:8501").split(",")
TRUSTED_HOSTS = os.getenv("VEYRA_TRUSTED_HOSTS", "localhost,127.0.0.1,testserver").split(",")
RATE_LIMIT_REQUESTS = int(os.getenv("VEYRA_RATE_LIMIT", "100"))
MAX_REQUEST_SIZE = int(os.getenv("VEYRA_MAX_REQUEST_SIZE", "1048576"))

CHECKPOINT_DIR = Path(os.getenv("VEYRA_CHECKPOINT_DIR", "checkpoints"))
TOKENIZER_PATH = Path(os.getenv("VEYRA_TOKENIZER_PATH", "datasets/processed/tokenizer.json"))
DATA_PATH = Path(os.getenv("VEYRA_DATASET_PROCESSED", "datasets/processed/train.pkl"))

_rate_limit_store: Dict[str, List[float]] = {}
_model_lifecycle: Dict[str, Any] = {"model": None, "config": None, "tokenizer": None,
                                    "checkpoint_path": None, "step": None, "loaded_at": None,
                                    "is_loaded": False}


# ---------------------------------------------------------------- security
app.add_middleware(
    CORSMiddleware, allow_origins=CORS_ALLOW_ORIGINS, allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"], allow_headers=["Authorization", "Content-Type", "X-Request-ID"])
app.add_middleware(TrustedHostMiddleware, allowed_hosts=TRUSTED_HOSTS)


@app.middleware("http")
async def _limits_and_rate(request: Request, call_next):
    request.state.request_id = request.headers.get("X-Request-ID", uuid.uuid4().hex[:8])
    content_length = request.headers.get("content-length")
    if content_length and int(content_length) > MAX_REQUEST_SIZE:
        return JSONResponse(status_code=413, content={"detail": f"Request too large (max {MAX_REQUEST_SIZE} bytes)"})
    ip = request.client.host if request.client else "unknown"
    now = time.time()
    bucket = [ts for ts in _rate_limit_store.get(ip, []) if ts > now - 60]
    if len(bucket) >= RATE_LIMIT_REQUESTS:
        return JSONResponse(status_code=429, content={"detail": "Rate limit exceeded"})
    bucket.append(now)
    _rate_limit_store[ip] = bucket
    return await call_next(request)


async def require_key_if_configured(authorization: Optional[str] = Header(None)) -> None:
    """Mutating/sensitive endpoints: key required only when configured,
    so local $0 dev stays usable while shared deployments are locked."""
    if API_KEY:
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Authentication required",
                                headers={"WWW-Authenticate": "Bearer"})
        if not secrets.compare_digest(authorization[7:], API_KEY):
            raise HTTPException(status_code=401, detail="Invalid API key",
                                headers={"WWW-Authenticate": "Bearer"})


@app.exception_handler(Exception)
async def secure_exception_handler(request: Request, exc: Exception):
    request_id = getattr(request.state, "request_id", "unknown")
    logger.error(f"[{request_id}] Unhandled exception: {type(exc).__name__}: {exc}")
    if os.getenv("VEYRA_DEBUG", "false").lower() in ("true", "1", "yes"):
        return JSONResponse(status_code=500, content={"detail": f"Internal server error: {exc}", "request_id": request_id})
    return JSONResponse(status_code=500, content={"detail": "Internal server error", "request_id": request_id})


# ---------------------------------------------------------------- model lifecycle
def _checkpoint_candidates() -> List[Path]:
    if not CHECKPOINT_DIR.exists():
        return []
    files = list(CHECKPOINT_DIR.glob("*.pt"))
    final = CHECKPOINT_DIR / "checkpoint_final.pt"
    ordered = [final] if final in files else []
    ordered += sorted((f for f in files if f != final),
                      key=lambda p: p.stat().st_mtime, reverse=True)
    return ordered


def _try_load(checkpoint: Path):
    from ml.path_utils import resolve_portable_path
    model, state, config = load_checkpoint(checkpoint)
    recorded = state.get("tokenizer_path")
    override = os.getenv("VEYRA_TOKENIZER_PATH")
    if recorded and override and resolve_portable_path(recorded).resolve() != resolve_portable_path(override).resolve():
        raise ValueError("configured tokenizer does not match checkpoint")
    tok_path = resolve_portable_path(override or recorded or TOKENIZER_PATH)
    if not tok_path.exists():
        raise ValueError(f"tokenizer not found: {tok_path}")
    tokenizer = load_tokenizer(tok_path)
    if tokenizer.get_vocab_size() != config.vocab_size:
        raise ValueError(f"tokenizer vocab {tokenizer.get_vocab_size()} != checkpoint vocab {config.vocab_size}")
    return model, state, config, tokenizer


def get_model():
    if _model_lifecycle["is_loaded"]:
        return (_model_lifecycle["model"], _model_lifecycle["config"], _model_lifecycle["tokenizer"])
    errors = []
    for candidate in _checkpoint_candidates():
        try:
            model, state, config, tokenizer = _try_load(candidate)
        except Exception as exc:
            errors.append(f"{candidate.name}: {exc}")
            continue
        _model_lifecycle.update({"model": model, "config": config, "tokenizer": tokenizer,
                                 "checkpoint_path": str(candidate), "step": state.get("step"),
                                 "loaded_at": time.time(), "is_loaded": True})
        logger.info("Model loaded from %s (step %s)", candidate, state.get("step"))
        return model, config, tokenizer
    raise HTTPException(status_code=404,
                        detail="No compatible checkpoint found. Tried: " + ("; ".join(errors) or "no checkpoints present"))


def reload_model() -> Dict[str, Any]:
    _model_lifecycle["is_loaded"] = False
    get_model()
    return {"status": "reloaded", "checkpoint": _model_lifecycle["checkpoint_path"],
            "step": _model_lifecycle["step"]}


def _native_generate(prompt: str, *, max_new_tokens: int, temperature: float, top_k: int,
                     top_p: float, seed: Optional[int]) -> Dict[str, Any]:
    import torch
    model, config, tokenizer = get_model()
    eos = tokenizer.token_to_id("</s>"); pad = tokenizer.token_to_id("<pad>")
    if eos is None or pad is None:
        raise HTTPException(status_code=409, detail="Tokenizer must define </s> and <pad>")
    encoding = tokenizer.encode(prompt, add_special_tokens=False)
    if not encoding.ids:
        raise HTTPException(status_code=422, detail="Prompt produced no input tokens")
    input_ids = torch.tensor([encoding.ids], dtype=torch.long,
                             device=getattr(model, "device", torch.device("cpu")))
    model.eval()
    with torch.no_grad():
        gen_kwargs = dict(max_new_tokens=max_new_tokens, temperature=temperature,
                          top_k=top_k, top_p=top_p, seed=seed, eos_token_id=eos, pad_token_id=pad)
        if getattr(config, "arch_version", "") == "veyra-v2":
            gen_kwargs["use_cache"] = True
        output_ids = model.generate(input_ids, **gen_kwargs)
    return {"output": tokenizer.decode(output_ids[0].tolist()),
            "checkpoint": _model_lifecycle["checkpoint_path"], "step": _model_lifecycle["step"],
            "arch_version": getattr(config, "arch_version", "veyra-legacy-v1"),
            "provenance": "veyra-native (own trained weights)"}


# ---------------------------------------------------------------- schemas
class GenerateRequest(BaseModel):
    prompt: str = Field(default="The quick brown fox", min_length=1, max_length=4000)
    max_new_tokens: int = Field(default=20, ge=0, le=1024)
    temperature: float = Field(default=1.0, ge=0.0, le=2.0)  # 0 = greedy/deterministic
    top_k: int = Field(default=50, ge=0, le=10000)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    seed: Optional[int] = None


class ChatRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)
    max_new_tokens: int = Field(default=64, ge=0, le=1024)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    seed: Optional[int] = 42
    owner_id: str = Field(default="default", min_length=1, max_length=200)


class MathRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1000)


class ScienceComputeRequest(BaseModel):
    operation: str = Field(pattern="^(trig|triangle_area|circle|distance_2d|pythagorean|number_theory|gcd_lcm|combinatorics|solve_inequality_linear|ode_rk4|minimize_scalar|convert_units|formal_check)$")
    params: Dict[str, Any] = Field(default_factory=dict)


class CodeRunRequest(BaseModel):
    code: str = Field(min_length=1, max_length=50000)
    test_code: Optional[str] = Field(default=None, max_length=50000)
    timeout_seconds: float = Field(default=10.0, gt=0, le=60)


class MemoryWriteRequest(BaseModel):
    scope: str = Field(pattern="^(conversation|project|knowledge|task|user)$")
    owner_id: str = Field(default="default", min_length=1, max_length=200)
    key: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=10000)
    source: str = "api-user"
    consent: bool = False
    ttl_seconds: Optional[float] = Field(default=None, gt=0, le=31536000)


class MemoryQueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    scope: Optional[str] = None
    owner_id: str = Field(default="default", min_length=1, max_length=200)


class SpatialRequest(BaseModel):
    primitive: str = Field(default="cube", pattern="^(cube|sphere|cylinder|torus)$")
    size: float = Field(default=1.0, ge=0.001, le=1000)


class SpatialExportRequest(SpatialRequest):
    format: str = Field(default="glb", pattern="^(obj|stl|ply|gltf|glb|3mf)$")


class CADRequest(BaseModel):
    kind: str = Field(pattern="^(box|cylinder|rounded_plate)$")
    params: Dict[str, Any]


class ImageInspectRequest(BaseModel):
    image_base64: str = Field(min_length=16)
    source_name: str = "upload"


class AudioInspectRequest(BaseModel):
    audio_base64: str = Field(min_length=16)
    source_name: str = "upload"


# ---------------------------------------------------------------- core routes (preserved)
@app.get("/api/health")
def health():
    return {"status": "ok", "service": "veyra-api", "version": "0.3.0"}


@app.get("/api/system")
def system_info():
    from ml.hardware.inspector import detect_hardware
    hw = detect_hardware()
    return {"platform": hw["platform"], "python_version": hw["python"],
            "pytorch_version": hw.get("torch", {}).get("version"),
            "cuda_available": hw.get("gpu", {}).get("available", False),
            "hardware": hw,
            "checkpoint_dir_exists": CHECKPOINT_DIR.exists(),
            "model_loaded": _model_lifecycle["is_loaded"],
            "loaded_checkpoint": _model_lifecycle["checkpoint_path"]}


@app.get("/api/models")
def list_models():
    from ml.registry.registry import ModelRegistry
    registry = ModelRegistry()
    return {"available_checkpoints": [{"file": p.name, "path": str(p)} for p in _checkpoint_candidates()],
            "registry": [r.to_dict() for r in registry.list_models()],
            "registry_summary": registry.summary()}


@app.get("/api/checkpoints")
def list_checkpoints():
    from ml.training.checkpoint import load_checkpoint, sha256_file
    results = []
    for p in _checkpoint_candidates():
        try:
            _, state, config = load_checkpoint(p)
            results.append({"path": str(p), "step": state.get("step"),
                            "arch_version": getattr(config, "arch_version", "veyra-legacy-v1"),
                            "vocab_size": config.vocab_size, "context_length": config.context_length,
                            "embed_dim": config.embed_dim, "sha256": sha256_file(p),
                            "tokenizer_path": state.get("tokenizer_path")})
        except Exception as exc:
            results.append({"path": str(p), "error": str(exc)})
    return {"checkpoints": results}


@app.get("/api/training/config")
def training_config():
    return {"batch_size": int(os.getenv("VEYRA_BATCH_SIZE", "4")),
            "lr": float(os.getenv("VEYRA_LR", "0.001")),
            "steps": int(os.getenv("VEYRA_STEPS", "50")),
            "checkpoint_interval": int(os.getenv("VEYRA_CHECKPOINT_INTERVAL", "10")),
            "lr_schedule": os.getenv("VEYRA_LR_SCHEDULE", "constant"),
            "device": "cuda" if os.getenv("VEYRA_FORCE_CUDA") else "auto"}


@app.post("/api/generate")
def generate(req: GenerateRequest):
    result = _native_generate(req.prompt, max_new_tokens=req.max_new_tokens,
                              temperature=req.temperature, top_k=req.top_k,
                              top_p=req.top_p, seed=req.seed)
    return {**result, "prompt": req.prompt, "settings": req.model_dump()}


@app.get("/api/evaluations")
def evaluations():
    import json
    result_path = Path("runs/evaluation_result.json")
    if result_path.exists():
        return json.loads(result_path.read_text())
    return {"results": []}


@app.get("/api/training/{run_id}")
def get_training(run_id: str):
    return {"run_id": run_id,
            "status": "completed" if run_id.startswith("step_") else "unknown",
            "checkpoint_dir": str(CHECKPOINT_DIR.absolute())}


@app.get("/api/training/{run_id}/logs")
def training_logs(run_id: str):
    return {"run_id": run_id, "logs": [f"Training run {run_id} — see backend console for full logs."]}


@app.post("/api/evaluate")
def evaluate():
    import json
    model, config, tokenizer = get_model()
    from ml.evaluation.evaluate import evaluate_checkpoint
    result = evaluate_checkpoint(Path(_model_lifecycle["checkpoint_path"]), TOKENIZER_PATH, DATA_PATH)
    runs_dir = Path("runs"); runs_dir.mkdir(exist_ok=True)
    (runs_dir / "evaluation_result.json").write_text(json.dumps(result, indent=2, default=str))
    return result


# ---------------------------------------------------------------- ASCEND-5 routes
@app.post("/api/chat", dependencies=[Depends(require_key_if_configured)])
def chat(req: ChatRequest):
    """Unified router; response provenance identifies the path actually run."""
    from ml.model_router.router import ModelRouter
    native = lambda prompt: _native_generate(prompt, max_new_tokens=req.max_new_tokens,
                                             temperature=req.temperature, top_k=50, top_p=1.0, seed=req.seed)
    router = ModelRouter(native_backend=native)
    planned = router.plan(req.prompt)
    store = _memory_store() if planned.intent == "memory" else None
    try:
        routed = router.answer(req.prompt, retrieval_engine=_get_retrieval() if planned.intent == "research" else None,
                               memory_store=store, memory_owner=req.owner_id)
    finally:
        if store is not None:
            store.close()
    executed = routed["route"].get("executed_primary")
    if executed == "veyra-native":
        channel = "native"
    elif executed and executed.startswith("foundation:"):
        channel = "foundation"
    elif executed == "veyra-retrieval":
        channel = "retrieved-evidence"
    elif executed == "veyra-memory":
        channel = "memory"
    elif executed:
        channel = "tool-assisted"
    else:
        channel = "none"
    result = routed.get("result", {})
    response = {**routed, "channel": channel, "provenance": routed["route"]["provenance"]}
    if channel == "native":
        response.update(checkpoint=result.get("checkpoint"), step=result.get("step"),
                        note="native model-generated output; not independently verified")
    return response


@app.post("/api/math/solve")
def math_solve(req: MathRequest):
    from ml.tools.math_engine import MathEngine, MathError
    try:
        return MathEngine().solve(req.text)
    except MathError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/science/solve")
def science_solve(req: MathRequest):
    from ml.tools.science_engine import ScienceEngine
    try:
        return ScienceEngine().solve(req.text)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/science/compute")
def science_compute(req: ScienceComputeRequest):
    from ml.tools.science_engine import ScienceEngine
    engine = ScienceEngine()
    allowed = {name: getattr(engine, name) for name in (
        "trig", "triangle_area", "circle", "distance_2d", "pythagorean", "number_theory", "gcd_lcm",
        "combinatorics", "solve_inequality_linear", "ode_rk4", "minimize_scalar", "convert_units", "formal_check")}
    try:
        return allowed[req.operation](**req.params)
    except (TypeError, ValueError, KeyError, OverflowError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/code/run", dependencies=[Depends(require_key_if_configured)])
def code_run(req: CodeRunRequest):
    """Fail-closed Linux namespace execution; gated by configured API key.
    Unsupported systems return unavailable; no unrestricted subprocess fallback."""
    from ml.tools.code_engine import CodeEngine
    return CodeEngine().evaluate_code(req.code, test_code=req.test_code, timeout_seconds=req.timeout_seconds)


def _memory_store():
    from ml.memory.store import MemoryStore
    return MemoryStore(Path(os.getenv("VEYRA_MEMORY_DB", ".agent_memory/veyra_memory.db")))


@app.post("/api/memory")
def memory_write(req: MemoryWriteRequest, _: None = Depends(require_key_if_configured)):
    from dataclasses import asdict
    if req.scope == "user" and not req.consent:
        raise HTTPException(status_code=400, detail="Explicit consent is required for persistent user memory")
    metadata: Dict[str, Any] = {"consent": bool(req.consent), "consent_source": req.source}
    if req.ttl_seconds is not None:
        metadata["expires_at"] = time.time() + req.ttl_seconds
    store = _memory_store()
    try:
        record = store.remember(req.scope, req.owner_id, req.key, req.content, source=req.source, metadata=metadata)
        return {"record": asdict(record), "provenance": f"memory:{req.scope}/{req.owner_id}"}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        store.close()


@app.post("/api/memory/search", dependencies=[Depends(require_key_if_configured)])
def memory_search(req: MemoryQueryRequest):
    store = _memory_store()
    try:
        return {"hits": store.search(req.query, scope=req.scope, owner_id=req.owner_id),
                "provenance": "persistent-memory (scoped)"}
    finally:
        store.close()


@app.get("/api/memory", dependencies=[Depends(require_key_if_configured)])
def memory_list(scope: Optional[str] = None, owner_id: str = "default"):
    from dataclasses import asdict
    if not owner_id or len(owner_id) > 200:
        raise HTTPException(status_code=422, detail="owner_id must be 1..200 characters")
    store = _memory_store()
    try:
        records = store.list_records(scope=scope, owner_id=owner_id)
        counts: Dict[str, int] = {}
        for record in records:
            counts[record.scope] = counts.get(record.scope, 0) + 1
        return {"records": [asdict(r) for r in records],
                "stats": {"total_active": len(records), "by_scope": counts}}
    finally:
        store.close()


@app.delete("/api/memory")
def memory_delete(scope: str, owner_id: str, key: str, _: None = Depends(require_key_if_configured)):
    store = _memory_store()
    try:
        deleted = store.delete(scope, owner_id, key)
        return {"deleted": deleted, "scope": scope, "owner_id": owner_id, "key": key}
    finally:
        store.close()


_retrieval_engine = None


def _get_retrieval():
    global _retrieval_engine
    if _retrieval_engine is None:
        from ml.retrieval.engine import RetrievalEngine
        _retrieval_engine = RetrievalEngine()
    return _retrieval_engine


@app.post("/api/retrieval/ingest", dependencies=[Depends(require_key_if_configured)])
def retrieval_ingest(payload: Dict[str, Any]):
    text = payload.get("text", "")
    if not isinstance(text, str) or not text.strip() or len(text) > 200_000:
        raise HTTPException(status_code=422, detail="text must be a nonempty string of at most 200000 characters")
    docs = _get_retrieval().add_chunks(text, source=str(payload.get("source", "api")),
                                       title=str(payload.get("title", "")))
    return {"ingested_chunks": len(docs), "doc_ids": [d.doc_id for d in docs]}


@app.post("/api/retrieval/search", dependencies=[Depends(require_key_if_configured)])
def retrieval_search(payload: Dict[str, Any]):
    query = payload.get("query", "")
    limit = payload.get("limit", 5)
    if not isinstance(query, str) or not query.strip() or len(query) > 4000:
        raise HTTPException(status_code=422, detail="query must be a nonempty string of at most 4000 characters")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 50:
        raise HTTPException(status_code=422, detail="limit must be an integer between 1 and 50")
    hits = _get_retrieval().search(query, limit=limit)
    from ml.retrieval.engine import detect_contradictions
    return {"hits": hits, "contradictions": detect_contradictions(hits),
            "provenance": "retrieved-evidence (attributed; not model-generated)"}


@app.get("/api/registry")
def registry_list(status_filter: Optional[str] = None, capability: Optional[str] = None):
    from ml.registry.registry import ModelRegistry
    registry = ModelRegistry()
    return {"models": [r.to_dict() for r in registry.list_models(status=status_filter, capability=capability)],
            "summary": registry.summary()}


@app.get("/api/foundations")
def foundations():
    from ml.foundation.candidates import FOUNDATION_CANDIDATES, SPECIALIST_CANDIDATES, evaluate_candidates
    return {"foundations": evaluate_candidates(FOUNDATION_CANDIDATES),
            "specialists": evaluate_candidates(SPECIALIST_CANDIDATES),
            "strategy": "hybrid routing: native Veyra + deterministic tools today; "
                        "small quantized foundation on user hardware; large models are teachers only"}


@app.get("/api/hardware")
def hardware():
    from ml.hardware.inspector import detect_hardware
    return detect_hardware()


@app.post("/api/benchmarks/math")
def benchmark_math(payload: Dict[str, Any] = {}):
    from ml.evaluation.benchmarks import evaluate_math_tool_assisted
    result = evaluate_math_tool_assisted(seed=int(payload.get("seed", 12345)))
    result.pop("rows", None)
    return result


@app.post("/api/benchmarks/consistency")
def benchmark_consistency(payload: Dict[str, Any] = {}):
    """Native-model repeated-generation consistency (default 20x)."""
    from ml.evaluation.benchmarks import evaluate_math_native
    repeats = int(payload.get("repeats", 20))

    def gen(prompt: str) -> str:
        return _native_generate(prompt, max_new_tokens=24, temperature=0.0,
                                top_k=50, top_p=1.0, seed=payload.get("seed"))["output"]

    return evaluate_math_native(gen, seed=int(payload.get("seed", 999)), repeats=repeats)


def _make_spatial_mesh(primitive: str, size: float):
    from ml.spatial3d.engine import cube_mesh, sphere_mesh, cylinder_mesh, torus_mesh
    return {"cube": lambda: cube_mesh(size), "sphere": lambda: sphere_mesh(radius=size),
            "cylinder": lambda: cylinder_mesh(radius=size * .5, height=size),
            "torus": lambda: torus_mesh(major_radius=size, minor_radius=size * .3)}[primitive]()


@app.post("/api/spatial/mesh")
def spatial_mesh(req: SpatialRequest):
    from ml.spatial3d.engine import mesh_report, export_obj, export_stl
    from ml.spatial3d.geometry_ops import validate_mesh, overhang_analysis
    mesh = _make_spatial_mesh(req.primitive, req.size)
    return {"report": mesh_report(mesh), "validation": validate_mesh(mesh),
            "overhang": overhang_analysis(mesh), "obj": export_obj(mesh), "stl": export_stl(mesh),
            "geometry": {"vertices": [v.to_list() for v in mesh.vertices],
                         "triangles": mesh.triangulated_faces()},
            "note": "Basic mesh checks are not a printability or manufacturing certification."}


@app.post("/api/spatial/export")
def spatial_export(req: SpatialExportRequest):
    import hashlib
    from ml.spatial3d.engine import export_obj, export_stl, parse_obj
    from ml.spatial3d.exporters import export_ply, parse_ply, export_gltf_json, export_glb, parse_glb, export_3mf, parse_3mf
    from ml.spatial3d.geometry_ops import validate_mesh
    mesh = _make_spatial_mesh(req.primitive, req.size)
    exports = {"obj": lambda: export_obj(mesh).encode(), "stl": lambda: export_stl(mesh).encode(),
               "ply": lambda: export_ply(mesh).encode(), "gltf": lambda: export_gltf_json(mesh).encode(),
               "glb": lambda: export_glb(mesh), "3mf": lambda: export_3mf(mesh)}
    data = exports[req.format]()
    parsed = None
    if req.format == "obj": parsed = parse_obj(data.decode())
    if req.format == "ply": parsed = parse_ply(data.decode())
    if req.format == "glb": parsed = parse_glb(data, weld=True)
    if req.format == "3mf": parsed = parse_3mf(data)
    return {"format": req.format, "content_base64": base64.b64encode(data).decode("ascii"),
            "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
            "source_validation": validate_mesh(mesh),
            "roundtrip_validation": validate_mesh(parsed) if parsed is not None else None,
            "roundtrip_note": ("Reimport welded coincident vertices; intentional seams may merge; basic checks only" if req.format == "glb"
                               else "Basic geometry reimport only" if parsed is not None else "No importer implemented for this format"),
            "units": "millimeter" if req.format == "3mf" else "unspecified"}


@app.post("/api/cad/build", dependencies=[Depends(require_key_if_configured)])
def cad_build(req: CADRequest):
    from ml.cad.parametric import build_cad
    try:
        return build_cad(req.kind, req.params)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/spatial/scripts")
def spatial_scripts(req: SpatialRequest):
    """Return scripts for the requested primitive and dimensions; do not execute."""
    from ml.spatial3d.engine import blender_script, cadquery_script
    mesh = _make_spatial_mesh(req.primitive, req.size)
    scripts: Dict[str, Any] = {"primitive": req.primitive, "size": req.size,
                               "blender_python": blender_script(mesh)}
    try:
        # CAD sphere's argument is a diameter; the API sphere uses a radius.
        cad_size = req.size * 2 if req.primitive == "sphere" else req.size
        scripts["cadquery_python"] = cadquery_script({"cube": "box"}.get(req.primitive, req.primitive), cad_size)
    except ValueError as exc:
        scripts["cadquery_python"] = {"error": str(exc)}
    return scripts


@app.post("/api/multimodal/image")
def image_inspect(req: ImageInspectRequest):
    from ml.multimodal.inspectors import inspect_image
    try:
        raw = base64.b64decode(req.image_base64, validate=False)
        return inspect_image(raw, source_name=req.source_name)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.post("/api/multimodal/audio")
def audio_inspect(req: AudioInspectRequest):
    from ml.multimodal.inspectors import inspect_audio
    try:
        raw = base64.b64decode(req.audio_base64, validate=False)
        return inspect_audio(raw, source_name=req.source_name)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.post("/api/orchestrator/plan")
def orchestrator_plan(payload: Dict[str, Any]):
    from agent.orchestrator.orchestrator import decompose_goal
    goal = payload.get("goal", "")
    if not isinstance(goal, str) or not 0 < len(goal) <= 4000:
        raise HTTPException(status_code=422, detail="goal must be 1..4000 characters")
    return decompose_goal(goal).to_dict()


def _plan_checkpoint_store():
    from agent.orchestrator.checkpoint import PlanCheckpointStore
    return PlanCheckpointStore(Path(os.getenv("VEYRA_PLAN_CHECKPOINT_DIR", ".agent_memory/orchestrator")))


def _plan_memory_owner(payload: Dict[str, Any]) -> str:
    owner = payload.get("owner_id", "default")
    if not isinstance(owner, str) or not 0 < len(owner) <= 200:
        raise HTTPException(status_code=422, detail="owner_id must be 1..200 characters")
    return owner


@app.post("/api/orchestrator/run")
def orchestrator_run(payload: Dict[str, Any], _: None = Depends(require_key_if_configured)):
    from agent.orchestrator.orchestrator import Orchestrator, decompose_goal
    goal = payload.get("goal", "")
    if not isinstance(goal, str) or not 0 < len(goal) <= 4000:
        raise HTTPException(status_code=422, detail="goal must be 1..4000 characters")
    owner = _plan_memory_owner(payload)
    plan = decompose_goal(goal)
    checkpoint_store = _plan_checkpoint_store() if payload.get("checkpoint") is True else None
    memory_store = None
    initial = []
    try:
        if checkpoint_store is not None:
            initial.append(checkpoint_store.save(plan))  # fail before execution if secrets are detected
        if any(task.kind == "memory" for task in plan.subtasks):
            memory_store = _memory_store()
        result = Orchestrator(retrieval_engine=_get_retrieval(), memory_store=memory_store,
                              memory_owner=owner).execute(plan, checkpoint_store=checkpoint_store)
        result["checkpoints"] = initial + result["checkpoints"]
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        if memory_store is not None:
            memory_store.close()


@app.post("/api/orchestrator/resume", dependencies=[Depends(require_key_if_configured)])
def orchestrator_resume(payload: Dict[str, Any]):
    from agent.orchestrator.orchestrator import Orchestrator
    if payload.get("confirm_resume") is not True:
        raise HTTPException(status_code=400, detail="explicit confirm_resume is required")
    owner = _plan_memory_owner(payload)
    checkpoint = payload.get("checkpoint_id")
    if not isinstance(checkpoint, str):
        raise HTTPException(status_code=422, detail="checkpoint_id is required")
    memory_store = None
    try:
        checkpoint_store = _plan_checkpoint_store()
        plan = checkpoint_store.load(checkpoint)
        if any(task.kind == "memory" for task in plan.subtasks):
            memory_store = _memory_store()
        return Orchestrator(retrieval_engine=_get_retrieval(), memory_store=memory_store,
                            memory_owner=owner).execute(plan, resume=True, checkpoint_store=checkpoint_store)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="checkpoint not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        if memory_store is not None:
            memory_store.close()


@app.get("/api/mcp/tools")
def mcp_tools():
    from agent.mcp.server import TOOL_SCHEMAS
    return {"tools": TOOL_SCHEMAS}


@app.post("/api/mcp/call", dependencies=[Depends(require_key_if_configured)])
def mcp_call(payload: Dict[str, Any]):
    from agent.mcp.server import VeyraMCPServer
    server = VeyraMCPServer(retrieval_engine=_get_retrieval())
    return server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                          "params": {"name": payload.get("name", ""), "arguments": payload.get("arguments") or {}}})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=API_HOST, port=API_PORT)
