#!/usr/bin/env python3
"""Hardware-tier feasibility (PR #7 ASCEND-2 reconciliation). Tier A is
this machine (measured); Tiers B/C are documented projections that
require explicit user hardware — this code refuses to present them as
executed."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from ml.hardware.inspector import detect_hardware, feasibility_for_model


def assess_tiers(hardware: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    hw = hardware or detect_hardware()
    tiers = []
    # Tier A: current machine, measured feasibility for representative sizes
    for label, params in (("1B", 1_000_000_000), ("4B", 4_000_000_000)):
        feas = feasibility_for_model(params, hardware=hw)
        tiers.append({"tier": "A (this machine)", "model_size": label,
                      "status": "measured feasibility", "feasibility": feas["verdict"]})
    tiers.append({"tier": "B (16-32 GB laptop / Apple Silicon class)",
                  "model_size": "7B-14B quantized",
                  "status": "documented projection — NOT executed here",
                  "note": "verify RAM/VRAM on the target machine before downloading"})
    tiers.append({"tier": "C (single 24-80 GB GPU class)",
                  "model_size": "20B-70B / MoE active-4B",
                  "status": "documented projection — NOT executed here",
                  "note": "requires GPU hardware not present in the $0 sandbox"})
    return tiers
