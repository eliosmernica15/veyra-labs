"""Small, isolated helpers for recording local training hardware."""
from __future__ import annotations

import os
import platform

import torch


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
