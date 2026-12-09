"""Authenticated, loopback-only, text-only Anthropic Messages gateway.

This service runs native Veyra inference directly; it does not proxy the
existing backend's non-streaming /api/generate or execute agent tools.
"""
from __future__ import annotations

import ipaddress
import json
import logging
import secrets
import uuid
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

import anyio
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import ValidationError
from starlette.background import BackgroundTask

from integrations.claude_desktop.config import GatewaySettings
from integrations.claude_desktop.inference import InputError, NativeModel, PreparedRequest
from integrations.claude_desktop.protocol import MessagesRequest

logger = logging.getLogger("veyra.claude_gateway")
MAX_BODY_BYTES = 1_048_576
VERSIONS = {"2023-06-01", "2026-10-21"}


class GatewayError(Exception):
    def __init__(self, status: int, error_type: str, message: str):
        self.status, self.error_type, self.message = status, error_type, message


def error(status: int, error_type: str, message: str) -> JSONResponse:
    headers = {"WWW-Authenticate": "Bearer"} if status == 401 else None
    return JSONResponse(status_code=status, content={"type": "error", "error": {
        "type": error_type, "message": message}}, headers=headers)


def _is_loopback(value: str) -> bool:
    address = ipaddress.ip_address(value)
    mapped = getattr(address, "ipv4_mapped", None)
    return address.is_loopback or bool(mapped and mapped.is_loopback)


def _authorize(request: Request) -> None:
    """Require a local peer, local Host, and key for every supported route."""
    try:
        local_peer = request.client is not None and _is_loopback(request.client.host)
    except ValueError:
        local_peer = False
    if not local_peer:
        raise GatewayError(403, "permission_error", "Only local loopback clients are allowed")
    host = request.headers.get("host", "")
    try:
        parsed = urlsplit("http://" + host)
        hostname = parsed.hostname
        valid_host = bool(hostname) and parsed.username is None and parsed.password is None
        valid_host = valid_host and not parsed.path and not parsed.query and not parsed.fragment
        _ = parsed.port  # validate malformed or out-of-range ports
        if valid_host and hostname != "localhost":
            valid_host = _is_loopback(hostname)
    except ValueError:
        valid_host = False
    if not valid_host:
        raise GatewayError(400, "invalid_request_error", "Host must be a loopback address")
    auth = request.headers.getlist("authorization")
    if len(auth) != 1:
        raise GatewayError(401, "authentication_error", "A local Bearer API key is required")
    parts = auth[0].split()
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise GatewayError(401, "authentication_error", "A local Bearer API key is required")
    # Compare bytes in constant time; do not echo or log supplied credentials.
    supplied = parts[1].encode("utf-8")
    expected = request.app.state.settings.api_key.encode("utf-8")
    if not secrets.compare_digest(supplied, expected):
        raise GatewayError(401, "authentication_error", "Invalid local gateway API key")


def _headers(request: Request) -> None:
    versions = request.headers.getlist("anthropic-version")
    if len(versions) > 1 or (versions and versions[0] not in VERSIONS):
        raise GatewayError(400, "invalid_request_error", "Unsupported or repeated anthropic-version")
    betas = request.headers.getlist("anthropic-beta")
    if len(betas) > 1 or any(value.strip() for value in betas):
        raise GatewayError(400, "invalid_request_error", "Anthropic beta features are not supported")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result


async def _read_json(request: Request) -> dict:
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type != "application/json":
        raise GatewayError(415, "invalid_request_error", "Content-Type must be application/json")
    length = request.headers.get("content-length")
    if length is not None:
        try:
            size = int(length)
            if size < 0:
                raise ValueError
        except ValueError as exc:
            raise GatewayError(400, "invalid_request_error", "Invalid Content-Length") from exc
        if size > MAX_BODY_BYTES:
            raise GatewayError(413, "invalid_request_error", "Request body is too large")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_BODY_BYTES:
            raise GatewayError(413, "invalid_request_error", "Request body is too large")
        body.extend(chunk)
    try:
        data = json.loads(body.decode("utf-8"), object_pairs_hook=_unique_object,
                          parse_constant=lambda _: (_ for _ in ()).throw(ValueError("non-finite number")))
    except (ValueError, UnicodeDecodeError, RecursionError) as exc:
        raise GatewayError(400, "invalid_request_error", "Malformed JSON, duplicate key, or non-finite number") from exc
    if not isinstance(data, dict):
        raise GatewayError(400, "invalid_request_error", "Request body must be a JSON object")
    return data


def _parse_request(data: dict) -> MessagesRequest:
    if "tools" in data or "tool_choice" in data:
        raise GatewayError(400, "invalid_request_error", "Tool use and tool execution are not supported by this gateway")
    unsupported = {"cache_control", "thinking", "output_config", "container", "context_management",
                   "mcp_servers", "service_tier", "speed", "inference_geo", "metadata", "diagnostics"}
    if unsupported.intersection(data):
        raise GatewayError(400, "invalid_request_error", "Requested feature is unsupported (including caching and thinking)")
    try:
        return MessagesRequest.model_validate(data)
    except ValidationError as exc:
        # Don't echo input values, including potentially private prompt content.
        fields = {"model", "max_tokens", "messages", "system", "stream", "temperature", "top_p", "top_k",
                  "stop_sequences", "role", "content", "type", "text", "cache_control", "citations"}
        first = exc.errors(include_url=False, include_context=False, include_input=False)[0]
        path = ".".join(str(x) if isinstance(x, int) or x in fields else "field" for x in first["loc"])
        raise GatewayError(400, "invalid_request_error", f"Invalid or unsupported {path}: {first['msg']}") from exc


def _message(message_id: str, model_id: str, input_tokens: int, output_tokens: int,
             content: list, stop_reason=None, stop_sequence=None) -> dict:
    return {"id": message_id, "type": "message", "role": "assistant", "model": model_id,
            "content": content, "stop_reason": stop_reason, "stop_sequence": stop_sequence,
            "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens}}


def _sse(event_type: str, **fields) -> str:
    data = {"type": event_type, **fields}
    return f"event: {event_type}\ndata: {json.dumps(data, ensure_ascii=False, separators=(',', ':'))}\n\n"


def _collect(engine: NativeModel, prepared: PreparedRequest):
    generation = engine.begin(prepared)
    pieces = []
    while True:
        step = generation.step()
        pieces.append(step.text)
        if step.done:
            return "".join(pieces), step


def create_app(settings: GatewaySettings | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        chosen = settings or GatewaySettings.from_env()
        chosen.validate()
        application.state.settings = chosen
        application.state.engine = await anyio.to_thread.run_sync(NativeModel, chosen)
        # One generation at a time: bounded local resource use; no unbounded queue.
        application.state.slot = anyio.Semaphore(1)
        yield

    application = FastAPI(title="Veyra local Messages gateway", docs_url=None, redoc_url=None,
                          openapi_url=None, lifespan=lifespan)

    @application.exception_handler(GatewayError)
    async def gateway_error(_request: Request, exc: GatewayError):
        return error(exc.status, exc.error_type, exc.message)

    @application.exception_handler(HTTPException)
    async def http_error(_request: Request, exc: HTTPException):
        kind = "not_found_error" if exc.status_code == 404 else "invalid_request_error"
        return error(exc.status_code, kind, "Endpoint not found" if exc.status_code == 404 else "Invalid request")

    @application.exception_handler(RequestValidationError)
    async def validation_error(_request: Request, _exc: RequestValidationError):
        return error(400, "invalid_request_error", "Invalid request")

    @application.exception_handler(Exception)
    async def unexpected_error(_request: Request, exc: Exception):
        logger.error("Gateway request failed (%s)", type(exc).__name__)
        return error(500, "api_error", "Internal gateway error")

    @application.get("/health")
    async def health(request: Request):
        _authorize(request)
        return {"status": "ok", "service": "veyra-claude-gateway", "model": request.app.state.settings.model_id}

    @application.get("/v1/models")
    async def models(request: Request):
        _authorize(request)
        _headers(request)
        query = request.query_params
        if set(query) - {"limit", "after_id", "before_id"} or any(len(query.getlist(k)) != 1 for k in query):
            raise GatewayError(400, "invalid_request_error", "Unsupported or repeated model-list parameter")
        try:
            limit = int(query.get("limit", "20"))
        except ValueError as exc:
            raise GatewayError(400, "invalid_request_error", "Invalid model-list limit") from exc
        if not 1 <= limit <= 1000 or ("after_id" in query and "before_id" in query):
            raise GatewayError(400, "invalid_request_error", "Invalid model-list pagination")
        model_id = request.app.state.settings.model_id
        cursor = query.get("after_id") if "after_id" in query else query.get("before_id")
        if cursor is not None and cursor != model_id:
            raise GatewayError(400, "invalid_request_error", "Unknown model-list cursor")
        item = {"id": model_id, "type": "model", "display_name": "Veyra Prime",
                "created_at": "1970-01-01T00:00:00Z", "capabilities": None,
                "max_input_tokens": request.app.state.engine.context_length - 1,
                "max_tokens": request.app.state.engine.context_length - 1}
        data = [] if cursor is not None else [item]
        return {"data": data, "first_id": model_id if data else None,
                "last_id": model_id if data else None, "has_more": False}

    @application.post("/v1/messages")
    async def messages(request: Request):
        _authorize(request)
        _headers(request)
        params = _parse_request(await _read_json(request))
        chosen: GatewaySettings = request.app.state.settings
        if params.model != chosen.model_id:
            raise GatewayError(404, "not_found_error", "Requested model is not available on this gateway")
        engine: NativeModel = request.app.state.engine
        try:
            prepared = await anyio.to_thread.run_sync(engine.prepare, params)
        except InputError as exc:
            raise GatewayError(400, "invalid_request_error", str(exc)) from exc
        semaphore = request.app.state.slot
        try:
            semaphore.acquire_nowait()
        except anyio.WouldBlock as exc:
            raise GatewayError(429, "rate_limit_error", "The local model is busy; retry later") from exc
        message_id = "msg_" + uuid.uuid4().hex
        input_tokens = len(prepared.ids)
        released = False

        def release_once():
            nonlocal released
            if not released:
                released = True
                semaphore.release()

        if not params.stream:
            try:
                text, step = await anyio.to_thread.run_sync(_collect, engine, prepared)
            except Exception as exc:
                logger.error("Native inference failed (%s)", type(exc).__name__)
                raise GatewayError(500, "api_error", "Native inference failed") from exc
            finally:
                release_once()
            return _message(message_id, chosen.model_id, input_tokens, step.output_tokens,
                            [{"type": "text", "text": text}], step.stop_reason, step.stop_sequence)

        async def release_background():
            release_once()

        async def events():
            try:
                yield _sse("message_start", message=_message(message_id, chosen.model_id, input_tokens, 0, []))
                yield _sse("content_block_start", index=0, content_block={"type": "text", "text": ""})
                generation = engine.begin(prepared)
                while True:
                    # The thread completes one real model forward pass before each
                    # delta. Cancellation waits for the in-flight step, then frees
                    # the slot in finally; no generation runs in the background.
                    step = await anyio.to_thread.run_sync(generation.step)
                    if step.text:
                        yield _sse("content_block_delta", index=0, delta={"type": "text_delta", "text": step.text})
                    if step.done:
                        break
                yield _sse("content_block_stop", index=0)
                yield _sse("message_delta", delta={"stop_reason": step.stop_reason, "stop_sequence": step.stop_sequence},
                           usage={"output_tokens": step.output_tokens})
                yield _sse("message_stop")
            except Exception as exc:
                logger.error("Native streaming inference failed (%s)", type(exc).__name__)
                yield _sse("error", error={"type": "api_error", "message": "Native inference failed"})
            finally:
                release_once()

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
                                 background=BackgroundTask(release_background))

    return application


# Also usable with uvicorn, but the documented `python -m` launcher enforces
# the loopback bind and disables access logs. Don't expose this app publicly.
app = create_app()
