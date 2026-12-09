#!/usr/bin/env python3
"""Real-time hardware capability inspector and training configuration feasibility gate."""
from __future__ import annotations

import os
import platform
import shutil
from typing import Any, Dict, Optional

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None  # type: ignore

import torch

from ml.models.scaling import estimate_memory_profile
from ml.models.veyra005 import Veyra005Config


def _ram_stats_mb() -> tuple[float, float, float]:
    if psutil is not None:
        vm = psutil.virtual_memory()
        return (
            round(vm.total / (1024 * 1024), 2),
            round(vm.available / (1024 * 1024), 2),
            float(vm.percent),
        )
    # Fallback without psutil (POSIX)
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        total = pages * page_size
    except (ValueError, OSError, AttributeError):
        total = 8 * 1024 * 1024 * 1024
    available = total * 0.5
    return (
        round(total / (1024 * 1024), 2),
        round(available / (1024 * 1024), 2),
        50.0,
    )


class HardwareInspector:
    """Inspects actual CPU, RAM, Disk, GPU/CUDA, VRAM, and PyTorch kernel capabilities."""

    @staticmethod
    def inspect(workspace_path: str = ".") -> Dict[str, Any]:
        ram_total, ram_avail, ram_pct = _ram_stats_mb()
        disk = shutil.disk_usage(workspace_path)
        cuda_ok = torch.cuda.is_available()
        gpu_devices = []
        total_vram_bytes = 0
        if cuda_ok:
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                total_vram_bytes += props.total_memory
                gpu_devices.append({
                    "index": idx,
                    "name": props.name,
                    "total_vram_mb": round(props.total_memory / (1024 * 1024), 2),
                    "compute_capability": f"{props.major}.{props.minor}",
                })

        cpu_bf16_supported = True
        try:
            with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                _ = torch.ones((2, 2)) @ torch.ones((2, 2))
        except Exception:
            cpu_bf16_supported = False

        if psutil is not None:
            cpu_physical = psutil.cpu_count(logical=False) or 1
            cpu_logical = psutil.cpu_count(logical=True) or os.cpu_count() or 1
            cpu_percent = psutil.cpu_percent(interval=None)
        else:
            cpu_logical = os.cpu_count() or 1
            cpu_physical = max(1, cpu_logical // 2)
            cpu_percent = 0.0

        return {
            "os": platform.system(),
            "os_release": platform.release(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
            "pytorch_version": torch.__version__,
            "cpu_physical_cores": cpu_physical,
            "cpu_logical_threads": cpu_logical,
            "cpu_percent": cpu_percent,
            "ram_total_mb": ram_total,
            "ram_available_mb": ram_avail,
            "ram_used_percent": ram_pct,
            "disk_total_gb": round(disk.total / (1024 ** 3), 2),
            "disk_free_gb": round(disk.free / (1024 ** 3), 2),
            "cuda_available": cuda_ok,
            "gpu_count": len(gpu_devices),
            "gpu_devices": gpu_devices,
            "total_vram_mb": round(total_vram_bytes / (1024 * 1024), 2),
            "bf16_supported": (torch.cuda.is_bf16_supported() if cuda_ok else cpu_bf16_supported),
            "fp16_cuda_supported": cuda_ok,
            "sdpa_available": hasattr(torch.nn.functional, "scaled_dot_product_attention"),
            "flash_sdp_enabled": bool(
                cuda_ok and hasattr(torch.backends, "cuda") and torch.backends.cuda.flash_sdp_enabled()
            ),
        }

    @classmethod
    def check_training_feasibility(
        cls,
        config: Veyra005Config,
        batch_size: int,
        precision: str = "fp32",
        safety_margin: float = 0.80,
        requested_device: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Verify before starting training whether hardware supports the requested device, precision, and memory budget."""
        hw = cls.inspect()
        target_dev = requested_device or config.device
        if target_dev.startswith("cuda") and not hw["cuda_available"]:
            return {
                "feasible": False,
                "reason": "Configuration requests CUDA GPU, but no CUDA GPU is available in this environment.",
                "hardware": hw,
            }
        if precision == "fp16" and not target_dev.startswith("cuda"):
            return {
                "feasible": False,
                "reason": "FP16 mixed-precision GradScaler requires CUDA; use 'fp32' or 'bf16' on CPU.",
                "hardware": hw,
            }
        if precision == "bf16" and not hw["bf16_supported"]:
            return {
                "feasible": False,
                "reason": "BF16 is not supported by the active hardware/PyTorch build.",
                "hardware": hw,
            }

        mem = estimate_memory_profile(config, batch_size=batch_size, seq_len=config.context_length, precision=precision)
        required_mb = mem.total_training_bytes / (1024 * 1024)
        budget_mb = (
            hw["total_vram_mb"] * safety_margin
            if target_dev.startswith("cuda")
            else hw["ram_available_mb"] * safety_margin
        )
        if required_mb > budget_mb:
            return {
                "feasible": False,
                "reason": (
                    f"Estimated training memory ({required_mb:.1f} MB) exceeds safe hardware budget "
                    f"({budget_mb:.1f} MB = {int(safety_margin * 100)}% of available memory)."
                ),
                "required_mb": round(required_mb, 2),
                "budget_mb": round(budget_mb, 2),
                "memory_profile": mem.to_dict(),
                "hardware": hw,
            }
        return {
            "feasible": True,
            "reason": "Configuration fits verified hardware memory and precision capabilities.",
            "required_mb": round(required_mb, 2),
            "budget_mb": round(budget_mb, 2),
            "memory_profile": mem.to_dict(),
            "hardware": hw,
        }


def inspect_hardware(device: torch.device) -> dict[str, object]:
    """Return descriptive hardware details without initializing a training job."""
    cuda_available = torch.cuda.is_available()
    return {
        "device": str(device),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "cuda_available": cuda_available,
        "cuda_device_name": torch.cuda.get_device_name(0) if cuda_available else None,
    }
