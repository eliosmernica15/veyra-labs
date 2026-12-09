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


def _mem_total_bytes() -> Optional[int]:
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
    try:
        import subprocess
        out = subprocess.run(["nproc"], capture_output=True, text=True, timeout=5)
        if out.returncode == 0:
            return int(out.stdout.strip())
    except Exception:
        pass
    return os.cpu_count()


def _summary(r: Dict[str, Any]) -> str:
    ram = f"{r['ram_bytes'] / 1e9:.1f} GB RAM" if r.get("ram_bytes") else "unknown RAM"
    cores = f"{r.get('cpu_logical_threads')} threads"
    gpu = r["gpu"]["name"] if r["gpu"]["available"] else "no GPU detected (CPU-only)"
    return f"{cores}, {ram}, {gpu}, disk free {r['disk_free_bytes'] / 1e9:.1f} GB"


def feasibility_for_model(param_count: int, *, bytes_per_param: float = 2.0,
                          context_length: int = 4096, hardware: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Estimate weights memory (fp16=2B/param) + KV cache and judge CPU feasibility.
    bf16/fp16 inference needs roughly weights + KV + activations headroom."""
    hw = hardware or detect_hardware()
    ram = hw.get("ram_bytes") or 0
    weights_bytes = param_count * bytes_per_param
    # KV cache: 2 (K+V) * layers(~param-based estimate) is model-specific; use a
    # conservative per-1B-params heuristic documented as an estimate only.
    kv_estimate = param_count * 0.5 * bytes_per_param * 0  # placeholder replaced below
    # Rough KV: ~ 32 layers per 7B, head_dim 128, kv_heads ~8 -> per token ~ 2*32*8*128*2B*(ctx/4096)
    layers_est = max(6, int(param_count / 2.2e8))
    kv_bytes_per_token = 2 * layers_est * 8 * 128 * 2
    kv_bytes = kv_bytes_per_token * context_length
    needed = weights_bytes + kv_bytes
    headroom = ram * 0.7 if ram else 0
    gpu_vram = (hw["gpu"].get("vram_bytes") or 0) if hw.get("gpu") else 0
    verdict = "unknown"
    if ram:
        if needed <= min(headroom, gpu_vram) if gpu_vram else needed <= headroom:
            verdict = "feasible"
        elif needed <= ram * 1.5:
            verdict = "tight — quantized (INT4/INT8) or CPU-offload required"
        else:
            verdict = "infeasible on this machine — do not download"
    return {"param_count": param_count, "weights_bytes_est": int(weights_bytes),
            "kv_cache_bytes_est_ctx": int(kv_bytes), "total_bytes_est": int(needed),
            "ram_bytes": ram, "gpu_vram_bytes": gpu_vram, "verdict": verdict,
            "note": "estimate only (fp16 weights); verify against the exact config before downloading",
            "cuda_available": bool(hw.get("torch", {}).get("cuda_available"))}
