"""Top-tier capability surface for Veyra (research-grade Opus/Fable-class APIs).

These modules implement the *capability contracts* frontier models expose.
They do not magically create frontier weights — quality still depends on training.
Autonomous execution remains disabled unless the agent layer explicitly allows it.
"""

from ml.capabilities.registry import CapabilityRegistry, CAPABILITY_CATALOG

__all__ = ["CapabilityRegistry", "CAPABILITY_CATALOG"]
