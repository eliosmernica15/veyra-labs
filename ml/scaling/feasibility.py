"""
ASCEND-2: Hardware-Aware Memory/FLOP/Duration Calculator
========================================================

Hardware feasibility calculator for Nano/Small/Medium/Large/Frontier candidates
across FP32/BF16/FP16/grad/optimizer/activation/KV-cache configurations.

Supports Tier A/B/C hardware mapping:
    Tier A: Local execution ($0 policy) - CPU/GPU estimation
    Tier B: Documented feasibility (exact specs, no execution claim)
    Tier C: Theoretical scaling (hardware-agnostic)

Calculates:
    - Memory footprint (parameters, gradients, optimizer states, activations, KV-cache)
    - FLOPs estimation (forward/backward passes)
    - Training duration estimation (based on hardware throughput)
"""

import math
from dataclasses import dataclass
from enum import Enum
from typing import ClassVar


class Precision(Enum):
    FP32 = "fp32"
    BF16 = "bf16"
    FP16 = "fp16"

class BudgetTier(Enum):
    NANO = "nano"      # < 100M params, < 10B tokens
    SMALL = "small"    # 100M-1B params, 10B-100B tokens
    MEDIUM = "medium"  # 1B-10B params, 100B-1T tokens
    LARGE = "large"    # 10B-100B params, 1T-10T tokens
    FRONTIER = "frontier" # > 100B params, > 10T tokens

class HardwareTier(Enum):
    TIER_A = "tier_a"  # Local execution ($0 policy) - CPU/GPU estimation
    TIER_B = "tier_b"  # Documented feasibility (exact specs)
    TIER_C = "tier_c"  # Theoretical scaling (hardware-agnostic)

class ModelArchitecture(Enum):
    VEYRA_009_DENSE = "veyra_009_dense"
    VEYRA_009_MOE = "veyra_009_moe"
    VEYRA_010_HYBRID = "veyra_010_hybrid"
    CANDIDATE_D_SSM = "candidate_d_ssm"

@dataclass
class HardwareSpecs:
    """Hardware specifications for feasibility calculation."""
    tier: HardwareTier
    memory_gb: float = 0.0      # Available memory (GB)
    flops_tflops: float = 0.0   # Peak FLOPs (TFLOPS)
    bandwidth_gbps: float = 0.0 # Memory bandwidth (GB/s)
    cost_per_hour: float = 0.0  # $0 for Tier A, documented for B/C

@dataclass
class MemoryBreakdown:
    """Memory breakdown for model execution."""
    parameters_gb: float
    gradients_gb: float
    optimizer_gb: float
    activations_gb: float
    kv_cache_gb: float
    total_gb: float

@dataclass
class FeasibilityResult:
    """Hardware feasibility calculation result."""
    architecture: str
    budget_tier: str
    precision: str
    hardware_tier: str
    
    memory_breakdown: MemoryBreakdown
    flops_estimate_tflops: float
    duration_estimate_hours: float
    feasibility_score: float  # 0.0-1.0 (1.0 = fully feasible)
    
    # Tier-specific notes
    tier_notes: str

class HardwareFeasibilityCalculator:
    """Hardware-aware feasibility calculator for ASCEND scaling."""
    
    # Memory multipliers by precision (bytes per parameter)
    PRECISION_MULTIPLIERS: ClassVar[dict] = {
        Precision.FP32: 4.0,  # 32-bit
        Precision.BF16: 2.0,  # 16-bit
        Precision.FP16: 2.0   # 16-bit
    }
    
    # Architecture-specific overhead factors
    ARCH_OVERHEAD: ClassVar[dict] = {
        ModelArchitecture.VEYRA_009_DENSE: 1.0,
        ModelArchitecture.VEYRA_009_MOE: 1.8,    # MoE routing + expert overhead
        ModelArchitecture.VEYRA_010_HYBRID: 1.5, # Hybrid attention/recurrent overhead
        ModelArchitecture.CANDIDATE_D_SSM: 1.3   # SSM/hierarchical overhead
    }
    
    # Hardware tier specifications (based on ASCEND $0 policy)
    HARDWARE_SPECS: ClassVar[dict] = {
        HardwareTier.TIER_A: HardwareSpecs(
            tier=HardwareTier.TIER_A,
            memory_gb=3.168,    # Available RAM from workspace inspection
            flops_tflops=0.05,   # Estimated CPU TFLOPS (2 Xeon vCPUs)
            bandwidth_gbps=10.0, # Estimated memory bandwidth
            cost_per_hour=0.0    # $0 policy
        ),
        HardwareTier.TIER_B: HardwareSpecs(
            tier=HardwareTier.TIER_B,
            memory_gb=64.0,      # Documented feasibility (A100 equivalent)
            flops_tflops=19.5,   # Documented TFLOPS
            bandwidth_gbps=1555.0, # Documented bandwidth
            cost_per_hour=0.0    # Documented, no actual spend
        ),
        HardwareTier.TIER_C: HardwareSpecs(
            tier=HardwareTier.TIER_C,
            memory_gb=512.0,     # Theoretical scaling
            flops_tflops=312.0,  # Theoretical TFLOPS
            bandwidth_gbps=3000.0, # Theoretical bandwidth
            cost_per_hour=0.0    # Theoretical, no actual spend
        )
    }
    
    def __init__(self):
        pass
    
    def calculate_memory(self, num_params: float, num_tokens: float,
                         precision: Precision, architecture: ModelArchitecture,
                         seq_length: int = 2048, batch_size: int = 1) -> MemoryBreakdown:
        """
        Calculate memory footprint breakdown.
        """
        bytes_per_param = self.PRECISION_MULTIPLIERS[precision]
        arch_factor = self.ARCH_OVERHEAD.get(architecture, 1.0)
        
        # Parameters (GB)
        params_gb = (num_params * bytes_per_param) / (1024**3)
        
        # Gradients (same as parameters for backward pass)
        grads_gb = params_gb
        
        # Optimizer states (Adam: 2x parameters for momentum + variance)
        optimizer_gb = params_gb * 2.0 * (bytes_per_param / 4.0)  # Normalized
        
        # Activations (estimated based on sequence length and batch size)
        # Simplified: activations ~ 2 * params * seq_length / 10^9 (GB)
        activations_gb = (2 * num_params * seq_length * batch_size * bytes_per_param) / (1024**3)
        
        # KV-cache (estimated for inference/generation)
        # Simplified: KV-cache ~ batch_size * seq_length * hidden_dim * 2 * bytes_per_param / 10^9
        # Assuming hidden_dim ~ sqrt(num_params) for estimation
        hidden_dim = math.sqrt(num_params)
        kv_cache_gb = (batch_size * seq_length * hidden_dim * 2 * bytes_per_param) / (1024**3)
        
        # Apply architecture overhead
        params_gb *= arch_factor
        grads_gb *= arch_factor
        optimizer_gb *= arch_factor
        activations_gb *= arch_factor
        kv_cache_gb *= arch_factor
        
        total_gb = params_gb + grads_gb + optimizer_gb + activations_gb + kv_cache_gb
        
        return MemoryBreakdown(
            parameters_gb=params_gb,
            gradients_gb=grads_gb,
            optimizer_gb=optimizer_gb,
            activations_gb=activations_gb,
            kv_cache_gb=kv_cache_gb,
            total_gb=total_gb
        )
    
    def calculate_flops(self, num_params: float, num_tokens: float,
                        architecture: ModelArchitecture, seq_length: int = 2048) -> float:
        """
        Calculate FLOPs estimation (forward + backward passes).
        Formula: FLOPs = 6 * num_params * num_tokens (Chinchilla approximation)
        """
        arch_factor = self.ARCH_OVERHEAD.get(architecture, 1.0)
        
        # Forward pass: ~2 * num_params * num_tokens
        # Backward pass: ~4 * num_params * num_tokens (gradients + optimizer)
        # Total: ~6 * num_params * num_tokens
        flops = 6 * num_params * num_tokens * arch_factor
        
        # Convert to TFLOPS (1 TFLOP = 10^12 FLOPs)
        return flops / (10**12)
    
    def calculate_duration(self, flops_tflops: float, hardware: HardwareSpecs) -> float:
        """
        Calculate training duration estimate (hours).
        Duration = FLOPs / (Hardware FLOPs * utilization_factor)
        """
        utilization_factor = 0.3  # Conservative utilization estimate
        
        if hardware.flops_tflops <= 0:
            return float('inf')  # Undefined for zero hardware capability
            
        duration_seconds = flops_tflops / (hardware.flops_tflops * utilization_factor)
        return duration_seconds / 3600.0  # Convert to hours
    
    def assess_feasibility(self, num_params: float, num_tokens: float,
                           precision: Precision, architecture: ModelArchitecture,
                           hardware_tier: HardwareTier,
                           seq_length: int = 2048, batch_size: int = 1) -> FeasibilityResult:
        """
        Assess hardware feasibility for given configuration.
        """
        hardware = self.HARDWARE_SPECS[hardware_tier]
        memory = self.calculate_memory(num_params, num_tokens, precision, architecture, seq_length, batch_size)
        flops = self.calculate_flops(num_params, num_tokens, architecture, seq_length)
        duration = self.calculate_duration(flops, hardware)
        
        # Feasibility score calculation
        memory_score = min(1.0, hardware.memory_gb / memory.total_gb) if memory.total_gb > 0 else 0.0
        flops_score = min(1.0, hardware.flops_tflops / (flops / duration) if duration > 0 else 1.0)
        
        # Combined feasibility score (weighted average)
        feasibility_score = (memory_score * 0.6) + (flops_score * 0.4)
        
        # Tier-specific notes
        notes = []
        if hardware_tier == HardwareTier.TIER_A:
            notes.append("$0 local execution policy - CPU/GPU estimation only")
            if memory.total_gb > hardware.memory_gb:
                notes.append("WARNING: Memory requirement exceeds local available RAM")
        elif hardware_tier == HardwareTier.TIER_B:
            notes.append("Documented feasibility - exact hardware specs provided")
        elif hardware_tier == HardwareTier.TIER_C:
            notes.append("Theoretical scaling - hardware-agnostic estimation")
        
        return FeasibilityResult(
            architecture=architecture.value,
            budget_tier=self._get_budget_tier(num_params).value,
            precision=precision.value,
            hardware_tier=hardware_tier.value,
            memory_breakdown=memory,
            flops_estimate_tflops=flops,
            duration_estimate_hours=duration,
            feasibility_score=feasibility_score,
            tier_notes=" | ".join(notes)
        )
    
    def _get_budget_tier(self, num_params: float) -> BudgetTier:
        """Determine budget tier from parameter count."""
        if num_params < 1e8:
            return BudgetTier.NANO
        elif num_params < 1e9:
            return BudgetTier.SMALL
        elif num_params < 1e10:
            return BudgetTier.MEDIUM
        elif num_params < 1e11:
            return BudgetTier.LARGE
        else:
            return BudgetTier.FRONTIER

# Example usage and validation
if __name__ == "__main__":
    calculator = HardwareFeasibilityCalculator()
    
    # Test Veyra-009 Dense (Medium budget: 1B params, 100B tokens)
    result = calculator.assess_feasibility(
        num_params=1e9,
        num_tokens=1e11,
        precision=Precision.BF16,
        architecture=ModelArchitecture.VEYRA_009_DENSE,
        hardware_tier=HardwareTier.TIER_A,
        seq_length=2048,
        batch_size=1
    )
    
    print("ASCEND-2 Hardware Feasibility:")
    print(f"Architecture: {result.architecture}")
    print(f"Budget Tier: {result.budget_tier}")
    print(f"Precision: {result.precision}")
    print(f"Hardware Tier: {result.hardware_tier}")
    print("Memory Breakdown (GB):")
    print(f"  Parameters: {result.memory_breakdown.parameters_gb:.3f}")
    print(f"  Gradients: {result.memory_breakdown.gradients_gb:.3f}")
    print(f"  Optimizer: {result.memory_breakdown.optimizer_gb:.3f}")
    print(f"  Activations: {result.memory_breakdown.activations_gb:.3f}")
    print(f"  KV-Cache: {result.memory_breakdown.kv_cache_gb:.3f}")
    print(f"  Total: {result.memory_breakdown.total_gb:.3f}")
    print(f"FLOPs Estimate: {result.flops_estimate_tflops:.3f} TFLOPS")
    print(f"Duration Estimate: {result.duration_estimate_hours:.2f} hours")
    print(f"Feasibility Score: {result.feasibility_score:.3f}")
    print(f"Notes: {result.tier_notes}")
