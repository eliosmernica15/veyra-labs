#!/usr/bin/env python3
"""In-process observability counters for the Soren API and training jobs.

Everything here is measured by this Python process or copied verbatim from a
job record / checkpoint directory. Values this process did not measure are
reported as ``None`` (JSON ``null``) with an explanatory note; they are never
estimated, interpolated, or copied from another source. See
``docs/soren/SOREN_OBSERVABILITY.md``.

No state leaves the process: counters reset on restart and there is no
persistence, network export, or external metrics dependency (``psutil`` is
used opportunistically for process RSS and is guarded).
"""
from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

#: Upper bounds (seconds) of the latency histogram buckets; ``+Inf`` implied.
LATENCY_BUCKETS_SECONDS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)

_SNAPSHOT_NOTES = (
    "Counters are in-process only and reset when the API process restarts.",
    "Null means not measured by this process; values are never estimated.",
    "GPU utilisation/memory are not instrumented in the API process and are reported as null.",
    "Queue depth is not tracked by this API process and is reported as null.",
)


def status_class(status_code: int) -> str:
    """Return the ``2xx``-style class label for an HTTP status code."""
    code = int(status_code)
    if 100 <= code <= 599:
        return f"{code // 100}xx"
    return "unknown"


def _check_token_count(name: str, value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be a non-negative integer or None")
    if value < 0:
        raise ValueError(f"{name} must be a non-negative integer or None")
    return value


class MetricsRegistry:
    """Thread-safe in-process counters/histograms for API requests.

    ``clock``/``wall_clock`` are injectable for deterministic tests.
    ``memory_provider`` returns process RSS in bytes (or ``None``); when it is
    not supplied, ``psutil`` is probed lazily and any failure yields ``None``.
    """

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
        memory_provider: Optional[Callable[[], Optional[int]]] = None,
    ) -> None:
        self._clock = clock
        self._wall_clock = wall_clock
        self._memory_provider = memory_provider
        self._lock = threading.RLock()
        self._reset_locked()

    # -- lifecycle ------------------------------------------------------

    def _reset_locked(self) -> None:
        self._started_mono = float(self._clock())
        self._started_wall = float(self._wall_clock())
        self._total_requests = 0
        self._errors = 0
        self._by_status_class: dict[str, int] = {}
        self._by_route_model_status: dict[tuple[str, Optional[str], str], int] = {}
        self._latency_by_key: dict[tuple[str, Optional[str], str], list[float]] = {}
        self._latency_count = 0
        self._latency_sum = 0.0
        self._latency_min: Optional[float] = None
        self._latency_max: Optional[float] = None
        self._latency_buckets = [0] * (len(LATENCY_BUCKETS_SECONDS) + 1)
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._total_tokens = 0
        self._requests_with_token_usage = 0
        self._active_requests = 0
        self._active_streams = 0
        self._streams_started = 0
        self._streams_finished = 0
        self._stream_errors = 0

    def reset(self) -> None:
        """Clear every counter and restart the uptime clock."""
        with self._lock:
            self._reset_locked()

    # -- recording ------------------------------------------------------

    def record_request(
        self,
        *,
        route: str,
        model_id: Optional[str] = None,
        status_code: int,
        latency_seconds: float,
        prompt_tokens: Optional[int] = None,
        completion_tokens: Optional[int] = None,
        total_tokens: Optional[int] = None,
    ) -> None:
        """Record one completed HTTP request.

        ``latency_seconds`` must be finite and ``>= 0``. Token counts are
        recorded only when the caller knows them (``None`` = unknown, never
        guessed). Statuses ``>= 400`` count as errors.
        """
        if isinstance(status_code, bool) or not isinstance(status_code, int):
            raise ValueError("status_code must be an integer HTTP status code")
        if not 100 <= status_code <= 599:
            raise ValueError("status_code must be between 100 and 599")
        latency = float(latency_seconds)
        if not math.isfinite(latency) or latency < 0:
            raise ValueError("latency_seconds must be finite and >= 0")
        prompt = _check_token_count("prompt_tokens", prompt_tokens)
        completion = _check_token_count("completion_tokens", completion_tokens)
        total = _check_token_count("total_tokens", total_tokens)
        route_label = str(route).strip() or "unknown"
        model_label: Optional[str] = None
        if model_id is not None:
            cleaned = str(model_id).strip()
            model_label = cleaned or None
        klass = status_class(status_code)
        key = (route_label, model_label, klass)
        with self._lock:
            self._total_requests += 1
            if status_code >= 400:
                self._errors += 1
            self._by_status_class[klass] = self._by_status_class.get(klass, 0) + 1
            self._by_route_model_status[key] = self._by_route_model_status.get(key, 0) + 1

            stats = self._latency_by_key.setdefault(key, [0, 0.0, 0.0])
            stats[0] += 1
            stats[1] += latency
            stats[2] = max(stats[2], latency)
            self._latency_count += 1
            self._latency_sum += latency
            self._latency_min = latency if self._latency_min is None else min(self._latency_min, latency)
            self._latency_max = latency if self._latency_max is None else max(self._latency_max, latency)
            for index, bound in enumerate(LATENCY_BUCKETS_SECONDS):
                if latency <= bound:
                    self._latency_buckets[index] += 1
                    break
            else:
                self._latency_buckets[-1] += 1

            self._add_tokens_locked(prompt, completion, total)

    def record_tokens(
        self,
        *,
        prompt_tokens: Optional[int] = None,
        completion_tokens: Optional[int] = None,
        total_tokens: Optional[int] = None,
    ) -> None:
        """Record token usage known after the fact (e.g. a finished stream)."""
        prompt = _check_token_count("prompt_tokens", prompt_tokens)
        completion = _check_token_count("completion_tokens", completion_tokens)
        total = _check_token_count("total_tokens", total_tokens)
        with self._lock:
            self._add_tokens_locked(prompt, completion, total)

    def _add_tokens_locked(
        self, prompt: Optional[int], completion: Optional[int], total: Optional[int]
    ) -> None:
        if prompt is None and completion is None and total is None:
            return
        self._requests_with_token_usage += 1
        if prompt is not None:
            self._prompt_tokens += prompt
        if completion is not None:
            self._completion_tokens += completion
        if total is not None:
            self._total_tokens += total
        elif prompt is not None and completion is not None:
            self._total_tokens += prompt + completion
        # Partial usage (only one side known) is not summed into total_tokens:
        # an undercount presented as a total would be a fabricated number.

    # -- concurrency ------------------------------------------------------

    def begin_request(self) -> None:
        with self._lock:
            self._active_requests += 1

    def end_request(self) -> None:
        with self._lock:
            self._active_requests = max(0, self._active_requests - 1)

    def stream_started(self) -> None:
        with self._lock:
            self._active_streams += 1
            self._streams_started += 1

    def stream_finished(self, *, error: bool = False) -> None:
        with self._lock:
            self._active_streams = max(0, self._active_streams - 1)
            self._streams_finished += 1
            if error:
                self._stream_errors += 1

    # -- snapshot ---------------------------------------------------------

    def _probe_memory(self) -> tuple[Optional[int], Optional[str]]:
        if self._memory_provider is not None:
            try:
                value = self._memory_provider()
            except Exception:  # noqa: BLE001 - memory is best-effort only
                return None, None
            if value is None or isinstance(value, bool):
                return None, None
            try:
                return int(value), "custom_provider"
            except (TypeError, ValueError):
                return None, None
        try:
            import psutil  # type: ignore[import-not-found]

            return int(psutil.Process().memory_info().rss), "psutil"
        except Exception:  # noqa: BLE001 - psutil is optional
            return None, None

    def snapshot(self) -> dict[str, Any]:
        """Return a plain, detached ``dict`` copy of the current counters."""
        rss_bytes, memory_source = self._probe_memory()
        with self._lock:
            uptime = max(0.0, float(self._clock()) - self._started_mono)
            started_wall = self._started_wall
            total = self._total_requests
            errors = self._errors
            by_status = dict(self._by_status_class)
            by_key = [
                {
                    "route": route,
                    "model_id": model_id,
                    "status_class": klass,
                    "count": count,
                }
                for (route, model_id, klass), count in sorted(
                    self._by_route_model_status.items(),
                    key=lambda item: (item[0][0], item[0][1] or "", item[0][2]),
                )
            ]
            latency_by_key = [
                {
                    "route": route,
                    "model_id": model_id,
                    "status_class": klass,
                    "count": int(stats[0]),
                    "mean_seconds": (stats[1] / stats[0]) if stats[0] else None,
                    "max_seconds": stats[2] if stats[0] else None,
                }
                for (route, model_id, klass), stats in sorted(
                    self._latency_by_key.items(),
                    key=lambda item: (item[0][0], item[0][1] or "", item[0][2]),
                )
            ]
            bucket_labels = [f"le_{bound:g}" for bound in LATENCY_BUCKETS_SECONDS] + ["+Inf"]
            buckets = dict(zip(bucket_labels, self._latency_buckets))
            latency_count = self._latency_count
            snapshot: dict[str, Any] = {
                "started_at_unix": started_wall,
                "uptime_seconds": uptime,
                "requests": {
                    "total": total,
                    "by_status_class": by_status,
                    "by_route_model_status": by_key,
                    "errors": errors,
                    "error_rate": (errors / total) if total > 0 else None,
                    "throughput_requests_per_second": (total / uptime) if uptime > 0 else None,
                },
                "latency_seconds": {
                    "count": latency_count,
                    "sum": self._latency_sum,
                    "mean": (self._latency_sum / latency_count) if latency_count else None,
                    "min": self._latency_min,
                    "max": self._latency_max,
                    "buckets": buckets,
                    "by_route_model_status": latency_by_key,
                },
                "tokens": {
                    "prompt_tokens": self._prompt_tokens,
                    "completion_tokens": self._completion_tokens,
                    "total_tokens": self._total_tokens,
                    "requests_with_token_usage": self._requests_with_token_usage,
                    "note": (
                        "Only usage reported by the serving backend is counted; "
                        "requests without reported usage contribute nothing."
                    ),
                },
                "concurrency": {
                    "active_requests": self._active_requests,
                    "active_streams": self._active_streams,
                    "queue_depth": None,
                },
                "streams": {
                    "active": self._active_streams,
                    "total_started": self._streams_started,
                    "total_finished": self._streams_finished,
                    "errors": self._stream_errors,
                },
                "process_memory": {"rss_bytes": rss_bytes, "source": memory_source},
                "gpu": {"utilization_percent": None, "memory_bytes": None, "source": None},
                "notes": list(_SNAPSHOT_NOTES),
            }
        return snapshot


#: Short alias; ``MetricsRegistry`` is the canonical name.
ApiMetrics = MetricsRegistry


# ---------------------------------------------------------------------------
# Training-job metrics derivation (pure; whitelisted fields only)
# ---------------------------------------------------------------------------


def _finite_number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return None


def _int_value(value: Any) -> Optional[int]:
    number = _finite_number(value)
    if number is None or not float(number).is_integer():
        return None
    return int(number)


def _str_value(value: Any) -> Optional[str]:
    if isinstance(value, str):
        cleaned = value.strip()
        return cleaned or None
    return None


def _first_number(mapping: Mapping[str, Any], keys: tuple[str, ...]) -> Optional[float]:
    for key in keys:
        number = _finite_number(mapping.get(key))
        if number is not None:
            return number
    return None


def _first_int(mapping: Mapping[str, Any], keys: tuple[str, ...]) -> Optional[int]:
    for key in keys:
        value = _int_value(mapping.get(key))
        if value is not None:
            return value
    return None


def _normalize_job(job: Any) -> dict[str, Any]:
    if job is None:
        return {}
    if isinstance(job, Mapping):
        return dict(job)
    to_dict = getattr(job, "to_dict", None)
    if callable(to_dict):
        try:
            payload = to_dict()
        except Exception:  # noqa: BLE001 - fall through to attribute reads
            payload = None
        if isinstance(payload, Mapping):
            return dict(payload)
    if is_dataclass(job):
        try:
            return dict(asdict(job))
        except Exception:  # noqa: BLE001
            return {}
    known = (
        "id", "job_id", "status", "steps", "step", "current_step", "completed_steps",
        "planned_steps", "total_steps", "tokens_seen", "meaningful_tokens_seen",
        "training_tokens", "loss", "grad_norm", "gradient_norm", "learning_rate",
        "tokens_per_second", "eta_seconds", "budget", "currency",
        "checkpoint_upload_status", "upload_status",
    )
    return {key: getattr(job, key) for key in known if hasattr(job, key)}


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


_STEP_KEYS = ("step", "current_step", "completed_steps", "global_step")
_TOKENS_KEYS = ("tokens_seen", "meaningful_tokens_seen", "training_tokens", "supervised_tokens_seen")
_LOSS_KEYS = ("loss", "last_loss", "final_loss")
_GRAD_KEYS = ("grad_norm", "gradient_norm")
_LR_KEYS = ("learning_rate", "lr")
_TPS_KEYS = ("tokens_per_second",)
_ETA_KEYS = ("eta_seconds", "estimated_seconds_remaining")


def training_job_metrics(
    job: Any = None,
    checkpoint_dir: Any = None,
    *,
    checkpoint_explicit: bool = False,
    verify_fn: Optional[Callable[[Any], tuple[bool, list[str]]]] = None,
) -> dict[str, Any]:
    """Derive training-job metrics from a job record + optional checkpoint dir.

    Only whitelisted fields are read, so secrets or arbitrary job payload
    content can never leak into the result. Every field that neither the job
    record nor an optional ``metrics.json``/``best_checkpoint.json`` in the
    checkpoint directory actually records is ``None``. ``checkpoint_explicit``
    distinguishes a caller-supplied directory (verified even when the
    ``COMPLETED`` marker is absent) from an auto-discovered one.
    """
    data = _normalize_job(job)
    notes: list[str] = []

    file_metrics: dict[str, Any] = {}
    root: Optional[Path] = None
    if checkpoint_dir is not None:
        root = Path(checkpoint_dir)
        if root.is_dir():
            for name in ("metrics.json", "best_checkpoint.json"):
                candidate = root / name
                if candidate.is_file():
                    for key, value in _read_json_object(candidate).items():
                        file_metrics.setdefault(key, value)

    def pick_int(keys: tuple[str, ...]) -> Optional[int]:
        value = _first_int(data, keys)
        return value if value is not None else _first_int(file_metrics, keys)

    def pick_number(keys: tuple[str, ...]) -> Optional[float]:
        value = _first_number(data, keys)
        return value if value is not None else _first_number(file_metrics, keys)

    planned_steps = _first_int(data, ("planned_steps", "total_steps", "steps"))
    if planned_steps is None:
        planned_steps = _first_int(file_metrics, ("planned_steps", "total_steps"))
    step = pick_int(_STEP_KEYS)
    tokens_seen = pick_int(_TOKENS_KEYS)
    loss = pick_number(_LOSS_KEYS)
    grad_norm = pick_number(_GRAD_KEYS)
    learning_rate = pick_number(_LR_KEYS)
    tokens_per_second = pick_number(_TPS_KEYS)
    eta_seconds = pick_number(_ETA_KEYS)

    if step is None:
        notes.append("current step is not recorded in the job record or checkpoint metrics; reported as null.")
    if tokens_seen is None:
        notes.append("tokens_seen is not recorded in the job record or checkpoint metrics; reported as null.")
    if eta_seconds is None:
        notes.append("ETA is not recorded for this job; reported as null, not extrapolated.")

    # Budget: remote JobRecord nests it under "budget"; flat keys are accepted.
    budget_source: Mapping[str, Any] = data.get("budget") if isinstance(data.get("budget"), Mapping) else data
    approved = _first_number(budget_source, ("approved_cap", "approved_cap_usd", "approved"))
    estimated = _first_number(budget_source, ("estimated", "estimated_cost_usd", "estimated_usd"))
    actual = _first_number(budget_source, ("actual", "actual_cost_usd", "actual_usd"))
    currency = _str_value(budget_source.get("currency")) or _str_value(data.get("currency"))
    remaining = round(approved - actual, 10) if approved is not None and actual is not None else None
    if approved is None and estimated is None and actual is None:
        notes.append("budget is not recorded in this job record; approved/estimated/actual are null, not estimated.")

    upload_status = _str_value(data.get("checkpoint_upload_status")) or _str_value(data.get("upload_status"))

    checkpoint: dict[str, Any] = {
        "provided": root is not None,
        "verified": None,
        "status": "unknown",
        "manifest_sha256": None,
        "file_count": None,
        "total_bytes": None,
        "upload_status": upload_status,
        "problems": [],
    }
    if root is None:
        notes.append("no checkpoint directory was provided; checkpoint verification status is unknown (null).")
    elif not root.is_dir():
        checkpoint["status"] = "unavailable"
        checkpoint["problems"] = [f"checkpoint directory does not exist: {root}"]
        notes.append("checkpoint directory is unavailable; verified is null, not assumed.")
    else:
        marker = _read_json_object(root / "COMPLETED") if (root / "COMPLETED").is_file() else {}
        checkpoint["manifest_sha256"] = _str_value(marker.get("manifest_sha256"))
        checkpoint["file_count"] = _int_value(marker.get("file_count"))
        checkpoint["total_bytes"] = _int_value(marker.get("total_bytes"))
        verify = verify_fn
        if verify is None:
            try:
                from ml.training.checkpoint_hub import verify_checkpoint as _verify_checkpoint

                verify = _verify_checkpoint
            except Exception:  # noqa: BLE001 - verification stays unknown, never faked
                verify = None
        if verify is None:
            notes.append("checkpoint verification is unavailable in this process; verified is null.")
        else:
            try:
                verified, problems = verify(root)
            except Exception as exc:  # noqa: BLE001
                verified, problems = False, [f"verification raised {type(exc).__name__}"]
            checkpoint["verified"] = bool(verified)
            checkpoint["status"] = "verified" if verified else "verification_failed"
            checkpoint["problems"] = [str(problem) for problem in (problems or [])]
    if upload_status is None:
        notes.append(
            "no checkpoint upload record was consulted; upload_status is null "
            "(local verification does not prove upload)."
        )
    notes.append("GPU utilisation/memory are not recorded for this job in this process; reported as null.")

    return {
        "object": "soren.training_job_metrics",
        "job_id": _str_value(data.get("job_id")) or _str_value(data.get("id")),
        "status": _str_value(data.get("status")),
        "step": step,
        "planned_steps": planned_steps,
        "tokens_seen": tokens_seen,
        "loss": float(loss) if loss is not None else None,
        "grad_norm": float(grad_norm) if grad_norm is not None else None,
        "learning_rate": float(learning_rate) if learning_rate is not None else None,
        "tokens_per_second": float(tokens_per_second) if tokens_per_second is not None else None,
        "eta_seconds": float(eta_seconds) if eta_seconds is not None else None,
        "gpu": {"utilization_percent": None, "memory_bytes": None, "source": None},
        "budget": {
            "currency": currency,
            "approved_cap": approved,
            "estimated": estimated,
            "actual": actual,
            "remaining": remaining,
        },
        "checkpoint": checkpoint,
        "notes": notes,
    }


__all__ = [
    "ApiMetrics",
    "LATENCY_BUCKETS_SECONDS",
    "MetricsRegistry",
    "status_class",
    "training_job_metrics",
]
