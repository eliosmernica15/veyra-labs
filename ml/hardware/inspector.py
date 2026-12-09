#!/usr/bin/env python3
"""Hardware capability detection (ASCEND-5 §10/§17): reports what this
machine can actually run, and checks a candidate model against it
*before* anyone downloads multi-GB weights."""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional


def _host_mem_total_bytes() -> Optional[int]:
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) * 1024
    try:
        import ctypes
        class _MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        ms = _MS(); ms.dwLength = ctypes.sizeof(_MS)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            return int(ms.ullTotalPhys)
    except Exception:
        pass
    return None



def _host_mem_available_bytes() -> Optional[int]:
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    # Windows has no /proc/meminfo; use the same OS API as total RAM.
    try:
        import ctypes
        class _MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        ms = _MS(); ms.dwLength = ctypes.sizeof(_MS)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            return int(ms.ullAvailPhys)
    except Exception:
        pass
    return None


def _cgroup_memory() -> tuple[Optional[int], Optional[int]]:
    """Container memory ceiling/current usage (cgroup v2 or v1), if finite."""
    pairs = ((Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory.current")),
             (Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
              Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")))
    for limit_path, current_path in pairs:
        try:
            value = limit_path.read_text().strip()
            if value == "max":
                continue
            limit = int(value)
            # Some v1 kernels use a huge page-aligned sentinel for unlimited.
            if not 0 < limit < 2**60:
                continue
            try:
                current = max(0, int(current_path.read_text().strip()))
            except (OSError, ValueError):
                current = None
            return limit, current
        except (OSError, ValueError):
            continue
    return None, None


def _mem_total_bytes() -> Optional[int]:
    host = _host_mem_total_bytes()
    limit, _ = _cgroup_memory()
    return min(host, limit) if host is not None and limit is not None else host if limit is None else limit


def _mem_available_bytes() -> Optional[int]:
    host = _host_mem_available_bytes()
    limit, used = _cgroup_memory()
    if limit is not None and used is None:
        return None  # cgroup headroom cannot be determined safely
    remaining = max(0, limit - used) if limit is not None and used is not None else None
    if host is not None and remaining is not None:
        return min(host, remaining)
    return host if remaining is None else remaining

def _gpu_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {"available": False, "name": None, "vram_bytes": None, "tool": None}
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.run([smi, "--query-gpu=name,memory.total", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=10)
            if out.returncode == 0 and out.stdout.strip():
                name, mem = out.stdout.strip().splitlines()[0].split(",")
                info.update(available=True, name=name.strip(),
                            vram_bytes=int(float(mem.split()[0]) * 1024 * 1024), tool="nvidia-smi")
                return info
        except Exception:
            pass
    try:
        import torch
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info.update(available=True, name=props.name, vram_bytes=int(props.total_memory), tool="torch.cuda")
    except Exception:
        pass
    return info


def detect_hardware(root: Path = Path(".")) -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "cpu_logical_threads": os.cpu_count(),
        "cpu_physical_cores": _physical_cores(),
        "ram_bytes": _mem_total_bytes(),
        "ram_available_bytes": _mem_available_bytes(),
        "disk_free_bytes": shutil.disk_usage(str(root)).free,
        "gpu": _gpu_info(),
        "cost_constraint": "$0 — no paid inference/training infrastructure",
    }
    try:
        import torch
        report["torch"] = {"version": torch.__version__, "cuda_available": torch.cuda.is_available(),
                           "threads": torch.get_num_threads()}
    except Exception:
        report["torch"] = {"version": None, "note": "torch not installed in this environment"}
    report["summary"] = _summary(report)
    return report


def _physical_cores() -> Optional[int]:
    """Count distinct package/core pairs for CPUs available to this process."""
    try:
        affinity = os.sched_getaffinity(0)
        pairs = set()
        for cpu in affinity:
            topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
            package = int((topology / "physical_package_id").read_text())
            core = int((topology / "core_id").read_text())
            pairs.add((package, core))
        return len(pairs) if pairs else None
    except (AttributeError, OSError, ValueError):
        return None


def _summary(r: Dict[str, Any]) -> str:
    ram = f"{r['ram_bytes'] / 1e9:.1f} GB RAM" if r.get("ram_bytes") else "unknown RAM"
    cores = f"{r.get('cpu_logical_threads')} threads"
    gpu = r["gpu"]["name"] if r["gpu"]["available"] else "no GPU detected (CPU-only)"
    return f"{cores}, {ram}, {gpu}, disk free {r['disk_free_bytes'] / 1e9:.1f} GB"


def feasibility_for_model(param_count: int, *, bytes_per_param: float = 2.0,
                          context_length: int = 4096, hardware: Optional[Dict[str, Any]] = None,
                          num_layers: Optional[int] = None, kv_heads: Optional[int] = None,
                          head_dim: Optional[int] = None, requires_gpu: bool = False,
                          min_vram_bytes: Optional[int] = None) -> Dict[str, Any]:
    """Conservative *estimate*, never permission to download.

    param_count must count all stored weights, including inactive experts and
    embeddings. KV cost is unknown unless the exact architecture is supplied;
    do not infer number of layers from MoE size. Disk, runtime, activations,
    allocator overhead, licenses, artifact type, and model-specific support
    must be checked independently before download or loading.
    """
    if isinstance(param_count, bool) or not isinstance(param_count, int) or param_count <= 0:
        raise ValueError("param_count must be the positive total stored parameter count")
    if not 0 < bytes_per_param <= 16 or not 0 <= context_length <= 10_000_000:
        raise ValueError("invalid precision or context length")
    dims = (num_layers, kv_heads, head_dim)
    if any(x is not None for x in dims) and not all(isinstance(x, int) and x > 0 for x in dims):
        raise ValueError("provide positive num_layers, kv_heads and head_dim together")
    hw = hardware if hardware is not None else detect_hardware()
    ram = int(hw.get("ram_bytes") or 0)
    free_disk = int(hw.get("disk_free_bytes") or 0)
    gpu = hw.get("gpu") or {}
    vram = int(gpu.get("vram_bytes") or 0)
    # Weight quantization and KV precision are separate: default KV remains fp16.
    weights_bytes = int(param_count * bytes_per_param)
    kv_bytes = (2 * num_layers * kv_heads * head_dim * 2 * context_length
                if all(x is not None for x in dims) else None)
    total_known = weights_bytes + (kv_bytes or 0)
    available = vram if requires_gpu else ram
    if requires_gpu and (not gpu.get("available") or (min_vram_bytes and vram < min_vram_bytes)):
        verdict = "infeasible on this machine — required GPU/VRAM unavailable"
    elif free_disk and weights_bytes > free_disk * .9:
        verdict = "infeasible on this machine — estimated weights exceed free disk"
    elif not available:
        verdict = "unknown — hardware memory not detected"
    elif total_known <= available * .7:
        verdict = "feasible (weight estimate only; runtime not verified)"
    elif total_known <= available:
        verdict = "tight — quantized or offloaded runtime may be required"
    else:
        verdict = "infeasible on this machine — do not download"
    return {"param_count": param_count, "weights_bytes_est": weights_bytes,
            "kv_cache_bytes_est_ctx": kv_bytes, "total_bytes_est": total_known,
            "ram_bytes": ram, "gpu_vram_bytes": vram, "disk_free_bytes": free_disk,
            "requires_gpu": requires_gpu, "min_vram_bytes": min_vram_bytes,
            "context_length_est": context_length, "verdict": verdict,
            "note": "Total stored parameters, not active experts, drive this weight estimate. "
                    "KV is unknown unless architecture dimensions were supplied; activations, "
                    "runtime, offload, quantization metadata and rights are not validated.",
            "cuda_available": bool(hw.get("torch", {}).get("cuda_available"))}
