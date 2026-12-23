#!/usr/bin/env python3
"""Group Relative Policy Optimization (GRPO) & KTO Alignment Pipeline (GENESIS Section 4.4).

Implements verifiable-reward reinforcement learning (DeepSeek-R1 / Shao et al. 2024 style GRPO)
plus Kahneman-Tversky Optimization (KTO; Ethayarajh et al. 2024) on top of Veyra-005 / Veyra-007 / Veyra-008:
1. Samples $G$ completions per prompt from the active policy $\\pi_\\theta$.
2. Scores each completion exclusively with an independent deterministic reward function $r(q, o_i) \\in [0, 1]$
   (exact SymPy/arithmetic verification, AST/unit-test code execution, or JSON tool schema validation —
   NEVER unverified self-reward).
3. Computes group-relative normalized advantages:
   $A_i = \\frac{r_i - \\operatorname{mean}(r)}{\\operatorname{std}(r) + \\varepsilon}$
4. Optimizes the clipped surrogate objective with exact per-token KL divergence penalty against frozen $\\pi_{\\text{ref}}$:
   $\\mathbb{D}_{\\text{KL}}(\\pi_\\theta \\| \\pi_{\\text{ref}}) = \\frac{\\pi_{\\text{ref}}}{\\pi_\\theta} - \\log \\frac{\\pi_{\\text{ref}}}{\\pi_\\theta} - 1$.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import hashlib
import math
import numbers
import os
from pathlib import Path
import pickle
import random
import re
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple, runtime_checkable

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer
from torch.optim import AdamW

try:  # POSIX-only; used to enforce sandbox memory limits
    import resource as _resource
except ImportError:  # pragma: no cover - Windows
    _resource = None


RewardFn = Callable[[str, str], float]

# Rewards must be produced by an external deterministic verifier. These markers
# reject "my own confidence is my reward" verifiers by identity.
VERIFIER_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/-]{2,127}$")
_FORBIDDEN_VERIFIER_ID_MARKERS = (
    "confidence",
    "self_reward",
    "self-reward",
    "policy_score",
    "policy-score",
    "logprob",
    "perplexity",
)


@dataclass
class GRPOConfig:
    group_size: int = 4
    max_new_tokens: int = 32
    temperature: float = 0.8
    clip_eps: float = 0.2
    kl_beta: float = 0.04
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    seed: int = 42


def _extract_logits(out: Any) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    if isinstance(out, dict):
        return out["logits"]
    if hasattr(out, "logits"):
        return out.logits
    return out[0]


def _sequence_token_logprobs(model: nn.Module, full_ids: torch.Tensor, prompt_len: int) -> torch.Tensor:
    """Return log-probabilities of generated tokens `full_ids[:, prompt_len:]` of shape `[B, T_gen]`."""
    out = model(full_ids[:, :-1])
    logits = _extract_logits(out)
    # Positions predicting `prompt_len .. L-1` correspond to logits indices `prompt_len-1 .. L-2`
    gen_logits = logits[:, prompt_len - 1 :, :]
    target_tokens = full_ids[:, prompt_len:]
    log_probs = F.log_softmax(gen_logits, dim=-1)
    selected = log_probs.gather(-1, target_tokens.unsqueeze(-1)).squeeze(-1)
    return selected


@torch.no_grad()
def _sample_group_completions(
    model: nn.Module,
    prompt_ids: List[int],
    *,
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    eos_id: int,
    pad_id: int,
    context_length: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Autoregressively sample `group_size` trajectories in batch from `prompt_ids`."""
    was_training = model.training
    model.eval()
    max_steps = min(max_new_tokens, max(1, context_length - len(prompt_ids)))
    seqs = torch.tensor([prompt_ids for _ in range(group_size)], dtype=torch.long, device=device)
    finished = torch.zeros(group_size, dtype=torch.bool, device=device)
    gen_mask_cols: List[torch.Tensor] = []

    for _ in range(max_steps):
        out = model(seqs)
        logits = _extract_logits(out)
        next_logits = logits[:, -1, :] / max(temperature, 1e-4)
        probs = F.softmax(next_logits, dim=-1)
        sampled = torch.multinomial(probs, num_samples=1).squeeze(-1)
        next_tok = torch.where(finished, torch.full_like(sampled, pad_id), sampled)
        active_col = (~finished).to(torch.float32)
        gen_mask_cols.append(active_col)
        seqs = torch.cat([seqs, next_tok.unsqueeze(-1)], dim=-1)
        finished = finished | (next_tok == eos_id)
        if bool(finished.all()):
            break

    if was_training:
        model.train()
    mask = torch.stack(gen_mask_cols, dim=-1) if gen_mask_cols else torch.zeros((group_size, 0), device=device)
    return seqs, mask


class RewardVerificationError(RuntimeError):
    """Base class for strict reward-verification failures."""


class UnverifiableRewardError(RewardVerificationError):
    """A reward source is not an external deterministic verifier."""


class VerifierTamperingError(RewardVerificationError):
    """The verifier changed identity/code/seed while scoring: the policy must never modify it."""


class SandboxUnavailableError(RuntimeError):
    """No sandbox (or no enforceable limit) is available; refusing to run verifier code."""


class SandboxTimeoutError(RuntimeError):
    """A sandboxed verifier exceeded its wall-clock limit."""


class SandboxExecutionError(RuntimeError):
    """A sandboxed verifier crashed or returned an invalid result."""


@runtime_checkable
class RewardVerifier(Protocol):
    """External deterministic reward source.

    A verifier owns an immutable ``verifier_id``, a reproducible ``seed`` and a
    pure ``verify(prompt, completion) -> reward in [0, 1]``. It must never
    consult the policy model being trained.
    """

    verifier_id: str
    seed: int

    def verify(self, prompt: str, completion: str) -> float: ...


@dataclass(frozen=True)
class VerifiedReward:
    verifier_id: str
    seed: int
    prompt: str
    completion: str
    reward: float


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def _callable_fingerprint(fn: Any) -> str:
    code = getattr(fn, "__code__", None)
    parts = [
        str(getattr(fn, "__module__", "")),
        str(getattr(fn, "__qualname__", "")),
    ]
    if code is not None:
        parts.extend(
            [
                _sha256_text(code.co_code.hex()),
                _sha256_text(repr(code.co_consts)),
                _sha256_text(repr(code.co_names)),
            ]
        )
    return "|".join(parts)


def _verifier_fingerprint(verifier: Any) -> Tuple[str, str, str, str]:
    return (
        f"{type(verifier).__module__}.{type(verifier).__qualname__}",
        str(getattr(verifier, "verifier_id", "")),
        repr(getattr(verifier, "seed", None)),
        _callable_fingerprint(getattr(verifier, "verify", None)),
    )


def _verifier_fingerprint_sha256(verifier: Any) -> str:
    return _sha256_text(repr(_verifier_fingerprint(verifier)))


def _validate_verifier(verifier: Any, *, policy: Optional[nn.Module] = None) -> Tuple[str, int]:
    """Enforce the RewardVerifier contract; return ``(verifier_id, seed)``."""
    if not isinstance(verifier, RewardVerifier):
        raise UnverifiableRewardError(
            f"Reward source {type(verifier).__module__}.{type(verifier).__qualname__} is not a "
            "RewardVerifier: it must expose verifier_id, seed and verify(prompt, completion). "
            "Rewards without an identified deterministic verifier are rejected."
        )
    verifier_id = getattr(verifier, "verifier_id", None)
    if not isinstance(verifier_id, str) or not VERIFIER_ID_PATTERN.match(verifier_id):
        raise UnverifiableRewardError(
            f"verifier_id {verifier_id!r} is invalid; expected a stable identifier like 'soren.exact_match.v1'"
        )
    lowered = verifier_id.lower()
    for marker in _FORBIDDEN_VERIFIER_ID_MARKERS:
        if marker in lowered:
            raise UnverifiableRewardError(
                f"verifier_id {verifier_id!r} looks like model confidence/self-scoring; "
                "the reward must come from an external deterministic checker"
            )
    seed = getattr(verifier, "seed", None)
    if isinstance(seed, bool) or not isinstance(seed, numbers.Integral) or seed < 0:
        raise UnverifiableRewardError(
            f"verifier {verifier_id!r} must declare a reproducible non-negative integer seed, got {seed!r}"
        )
    if not callable(getattr(verifier, "verify", None)):
        raise UnverifiableRewardError(f"verifier {verifier_id!r} has no callable verify(prompt, completion)")
    if isinstance(verifier, nn.Module):
        raise UnverifiableRewardError(
            f"verifier {verifier_id!r} is a trainable torch module; rewards must come from a "
            "deterministic external checker, not a learned reward model"
        )
    if policy is not None:
        if verifier is policy:
            raise UnverifiableRewardError("the policy cannot be its own reward verifier")
        bound_self = getattr(verifier.verify, "__self__", None)
        if bound_self is policy:
            raise UnverifiableRewardError(
                "verifier.verify is bound to the policy model; the verifier must be external"
            )
        for name, value in (getattr(verifier, "__dict__", None) or {}).items():
            if value is policy:
                raise UnverifiableRewardError(
                    f"verifier attribute {name!r} references the policy model; "
                    "a verifier that can see the policy can reward its own confidence"
                )
    return verifier_id, int(seed)


def _normalize_samples(samples: Sequence[Any]) -> List[Tuple[str, str]]:
    if isinstance(samples, (str, bytes)):
        raise ValueError("samples must be a sequence of (prompt, completion) pairs or mappings")
    pairs: List[Tuple[str, str]] = []
    for index, item in enumerate(samples):
        if isinstance(item, dict):
            prompt, completion = item.get("prompt"), item.get("completion")
        elif isinstance(item, (tuple, list)) and len(item) == 2:
            prompt, completion = item
        else:
            raise ValueError(
                f"sample {index} must be a (prompt, completion) pair or a mapping with those keys"
            )
        if not isinstance(prompt, str) or not isinstance(completion, str):
            raise ValueError(f"sample {index} prompt and completion must be strings")
        pairs.append((prompt, completion))
    if not pairs:
        raise ValueError("samples must not be empty")
    return pairs


def _coerce_reward(value: Any, verifier_id: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise UnverifiableRewardError(
            f"verifier {verifier_id!r} returned {value!r}; rewards must be finite floats in [0, 1]"
        )
    reward = float(value)
    if not math.isfinite(reward):
        raise UnverifiableRewardError(f"verifier {verifier_id!r} returned a non-finite reward {reward!r}")
    if not 0.0 <= reward <= 1.0:
        raise UnverifiableRewardError(
            f"verifier {verifier_id!r} returned reward {reward!r} outside [0, 1]; "
            "out-of-range rewards are rejected instead of silently clamped"
        )
    return reward


def _assert_deterministic(verifier: RewardVerifier, prompt: str, completion: str) -> None:
    """Probe that the verifier ignores ambient global RNG state (it must use its own seed)."""
    first = verifier.verify(prompt, completion)
    py_state = random.getstate()
    torch_state = torch.random.get_rng_state()
    try:
        random.seed(0x5EED)
        torch.manual_seed(0x5EED)
        second = verifier.verify(prompt, completion)
    finally:
        random.setstate(py_state)
        torch.random.set_rng_state(torch_state)
    if repr(first) != repr(second):
        raise UnverifiableRewardError(
            f"verifier {getattr(verifier, 'verifier_id', '?')!r} is not deterministic: it returned "
            f"{first!r} then {second!r} for the same input under a different global RNG state. "
            "Seed all randomness from verifier.seed."
        )


def verify_rewards(
    verifier: Any,
    samples: Sequence[Any],
    *,
    policy: Optional[nn.Module] = None,
    expected_seed: Optional[int] = None,
    determinism_check: bool = True,
) -> List[VerifiedReward]:
    """Strictly verify every reward through an external deterministic verifier.

    Enforced: verifier identity (``verifier_id``), reproducible integer seed,
    determinism under perturbed global RNG, reward range ``[0, 1]`` (rejected,
    never clamped), and that the verifier's identity/code/seed does not change
    while scoring (anti-tampering). A raw callable or a verifier that wraps the
    policy is rejected.
    """
    verifier_id, seed = _validate_verifier(verifier, policy=policy)
    if expected_seed is not None and seed != expected_seed:
        raise UnverifiableRewardError(
            f"verifier {verifier_id!r} seed {seed} does not match the pinned seed {expected_seed}"
        )
    pairs = _normalize_samples(samples)
    fingerprint = _verifier_fingerprint(verifier)

    verified: List[VerifiedReward] = []
    for index, (prompt, completion) in enumerate(pairs):
        if _verifier_fingerprint(verifier) != fingerprint:
            raise VerifierTamperingError(
                f"verifier {verifier_id!r} changed identity/code/seed before scoring sample {index}; "
                "the policy must never modify its verifier"
            )
        if determinism_check and index == 0:
            _assert_deterministic(verifier, prompt, completion)
        raw_reward = verifier.verify(prompt, completion)
        if _verifier_fingerprint(verifier) != fingerprint:
            raise VerifierTamperingError(
                f"verifier {verifier_id!r} changed identity/code/seed while scoring sample {index}; "
                "the policy must never modify its verifier"
            )
        verified.append(
            VerifiedReward(
                verifier_id=verifier_id,
                seed=seed,
                prompt=prompt,
                completion=completion,
                reward=_coerce_reward(raw_reward, verifier_id),
            )
        )
    return verified


def _normalize_answer(text: str) -> str:
    return " ".join(text.strip().casefold().split())


@dataclass
class ExactMatchVerifier:
    """Deterministic external reward: normalized exact match against reference answers."""

    expected_answers: Dict[str, str]
    verifier_id: str = "soren.exact_match.v1"
    seed: int = 0

    def verify(self, prompt: str, completion: str) -> float:
        if prompt not in self.expected_answers:
            raise KeyError(f"No reference answer registered for prompt {prompt!r}")
        expected = self.expected_answers[prompt]
        return 1.0 if _normalize_answer(completion) == _normalize_answer(expected) else 0.0


@dataclass(frozen=True)
class SandboxLimits:
    """Hard limits for sandboxed verifier execution."""

    timeout_s: float = 10.0
    memory_mb: Optional[int] = 512

    def __post_init__(self) -> None:
        if (
            isinstance(self.timeout_s, bool)
            or not isinstance(self.timeout_s, numbers.Real)
            or self.timeout_s <= 0
        ):
            raise ValueError("timeout_s must be a positive number")
        if self.memory_mb is not None and (
            isinstance(self.memory_mb, bool)
            or not isinstance(self.memory_mb, numbers.Integral)
            or self.memory_mb <= 0
        ):
            raise ValueError("memory_mb must be a positive integer or None")


@dataclass(frozen=True)
class SandboxedReward:
    verifier_id: str
    seed: int
    reward: float
    timeout_s: float
    memory_mb: Optional[int]


@runtime_checkable
class VerifierSandbox(Protocol):
    def execute(
        self,
        verifier: RewardVerifier,
        prompt: str,
        completion: str,
        limits: SandboxLimits,
    ) -> float: ...


def run_sandboxed_verifier(
    verifier: Any,
    prompt: str,
    completion: str,
    *,
    limits: SandboxLimits = SandboxLimits(),
    sandbox: Optional[VerifierSandbox] = None,
    policy: Optional[nn.Module] = None,
) -> SandboxedReward:
    """Run a verifier inside ``sandbox`` under time/memory limits.

    Refuses (``SandboxUnavailableError``) when no sandbox backend is provided:
    untrusted verifier code is never executed unsandboxed.
    """
    verifier_id, seed = _validate_verifier(verifier, policy=policy)
    if not isinstance(prompt, str) or not isinstance(completion, str):
        raise ValueError("prompt and completion must be strings")
    if not isinstance(limits, SandboxLimits):
        raise TypeError("limits must be a SandboxLimits instance")
    if sandbox is None:
        raise SandboxUnavailableError(
            "No verifier sandbox is available; refusing to execute verifier code unsandboxed. "
            "Provide a sandbox backend that enforces time and memory limits."
        )
    if not isinstance(sandbox, VerifierSandbox):
        raise SandboxUnavailableError(
            f"Sandbox {type(sandbox).__module__}.{type(sandbox).__qualname__} does not implement "
            "execute(verifier, prompt, completion, limits)"
        )
    fingerprint = _verifier_fingerprint(verifier)
    raw_reward = sandbox.execute(verifier, prompt, completion, limits)
    if _verifier_fingerprint(verifier) != fingerprint:
        raise VerifierTamperingError(
            f"verifier {verifier_id!r} changed identity/code/seed during sandboxed execution"
        )
    return SandboxedReward(
        verifier_id=verifier_id,
        seed=seed,
        reward=_coerce_reward(raw_reward, verifier_id),
        timeout_s=limits.timeout_s,
        memory_mb=limits.memory_mb,
    )


_SUBPROCESS_RUNNER = (
    "import pickle, sys\n"
    "payload = pickle.loads(sys.stdin.buffer.read())\n"
    "verifier = payload['verifier']\n"
    "memory_mb = payload.get('memory_mb')\n"
    "if memory_mb is not None:\n"
    "    import resource\n"
    "    cap = int(memory_mb) * 1024 * 1024\n"
    "    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))\n"
    "value = float(verifier.verify(payload['prompt'], payload['completion']))\n"
    "sys.stdout.write(repr(value))\n"
)


class SubprocessSandbox:
    """Isolated Python subprocess with a wall-clock timeout and (POSIX) memory cap.

    This is process isolation plus OS resource limits, suitable for confining
    verifier code. It refuses to run when a requested limit cannot be enforced
    (e.g. memory caps on Windows) instead of running without it.
    """

    def __init__(
        self,
        *,
        python_executable: Optional[str] = None,
        project_root: Optional[Path] = None,
    ) -> None:
        self.python_executable = python_executable or sys.executable
        self.project_root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[2]

    def execute(
        self,
        verifier: RewardVerifier,
        prompt: str,
        completion: str,
        limits: SandboxLimits,
    ) -> float:
        if not isinstance(limits, SandboxLimits):
            raise TypeError("limits must be a SandboxLimits instance")
        if limits.memory_mb is not None and _resource is None:
            raise SandboxUnavailableError(
                "Memory limits require POSIX resource limits, which this platform does not provide; "
                "refusing to run with a memory cap. Set memory_mb=None for a time-limited sandbox."
            )
        try:
            payload = pickle.dumps(
                {
                    "verifier": verifier,
                    "prompt": prompt,
                    "completion": completion,
                    "memory_mb": limits.memory_mb,
                }
            )
        except Exception as exc:  # noqa: BLE001 - any pickling failure means we cannot isolate it
            raise SandboxExecutionError(
                f"verifier {getattr(verifier, 'verifier_id', '?')!r} must be picklable for subprocess isolation: {exc}"
            ) from exc

        env = dict(os.environ)
        env["PYTHONPATH"] = str(self.project_root) + os.pathsep + env.get("PYTHONPATH", "")
        started = time.monotonic()
        try:
            proc = subprocess.run(
                [self.python_executable, "-c", _SUBPROCESS_RUNNER],
                input=payload,
                capture_output=True,
                timeout=limits.timeout_s,
                cwd=str(self.project_root),
                env=env,
            )
        except subprocess.TimeoutExpired as exc:
            raise SandboxTimeoutError(
                f"Verifier exceeded the sandbox time limit of {limits.timeout_s}s (after {time.monotonic() - started:.2f}s)"
            ) from exc
        if proc.returncode != 0:
            stderr = proc.stderr.decode("utf-8", "replace").strip()[-800:]
            raise SandboxExecutionError(f"Sandboxed verifier exited with code {proc.returncode}: {stderr}")
        try:
            return float(proc.stdout.decode("utf-8").strip())
        except ValueError as exc:
            raise SandboxExecutionError(
                f"Sandboxed verifier produced no numeric reward: {proc.stdout[:200]!r}"
            ) from exc


def run_verifiable_grpo(
    policy_model: nn.Module,
    tokenizer: Tokenizer,
    tasks: Sequence[Dict[str, str]],
    reward_fn: Any,
    config: GRPOConfig = GRPOConfig(),
    epochs: int = 2,
) -> Dict[str, Any]:
    """Train `policy_model` with GRPO using strictly verified deterministic rewards.

    ``reward_fn`` may be a legacy ``(prompt, completion) -> float`` callable (kept
    for backward compatibility) or a :class:`RewardVerifier`. Verifier rewards go
    through :func:`verify_rewards`: identity, seed, determinism, range and
    anti-tampering are enforced, and the verifier's fingerprint is re-checked
    after training so the policy can never modify or bypass it.
    """
    torch.manual_seed(config.seed)
    device = next(policy_model.parameters()).device
    ref_model = copy.deepcopy(policy_model).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    strict_verifier = isinstance(reward_fn, RewardVerifier)
    verifier_id: Optional[str] = None
    verifier_seed: Optional[int] = None
    verifier_fingerprint: Optional[Tuple[str, str, str, str]] = None
    determinism_checked = False
    if strict_verifier:
        verifier_id, verifier_seed = _validate_verifier(reward_fn, policy=policy_model)
        verifier_fingerprint = _verifier_fingerprint(reward_fn)

    eos_id = tokenizer.token_to_id("<|eos|>") or tokenizer.token_to_id("<EOS>") or 0
    pad_id = tokenizer.token_to_id("<|pad|>") or tokenizer.token_to_id("<PAD>") or 0
    ctx_len = getattr(getattr(policy_model, "config", None), "context_length", 128)

    optimizer = AdamW([p for p in policy_model.parameters() if p.requires_grad], lr=config.learning_rate, weight_decay=config.weight_decay)

    reward_history: List[float] = []
    kl_history: List[float] = []
    loss_history: List[float] = []
    steps_executed = 0

    for _epoch in range(epochs):
        for item in tasks:
            prompt_text = item["prompt"]
            prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False).ids
            if len(prompt_ids) >= ctx_len - 4:
                prompt_ids = prompt_ids[: ctx_len - 8]
            if not prompt_ids:
                continue

            seqs, gen_mask = _sample_group_completions(
                policy_model,
                prompt_ids,
                group_size=config.group_size,
                max_new_tokens=config.max_new_tokens,
                temperature=config.temperature,
                eos_id=eos_id,
                pad_id=pad_id,
                context_length=ctx_len,
                device=device,
            )
            if seqs.size(1) <= len(prompt_ids):
                continue

            rewards: List[float] = []
            completions: List[str] = []
            prompt_len = len(prompt_ids)
            for g in range(config.group_size):
                gen_ids = seqs[g, prompt_len:].tolist()
                # Truncate at EOS/PAD
                clean_ids: List[int] = []
                for tid in gen_ids:
                    if tid in (eos_id, pad_id):
                        break
                    clean_ids.append(int(tid))
                completions.append(tokenizer.decode(clean_ids, skip_special_tokens=False))

            if strict_verifier:
                verified = verify_rewards(
                    reward_fn,
                    [(prompt_text, completion) for completion in completions],
                    policy=policy_model,
                    expected_seed=verifier_seed,
                    determinism_check=not determinism_checked,
                )
                determinism_checked = True
                rewards = [item.reward for item in verified]
            else:
                for completion_text in completions:
                    r_val = float(reward_fn(prompt_text, completion_text))
                    rewards.append(max(0.0, min(1.0, r_val)))

            r_tensor = torch.tensor(rewards, dtype=torch.float32, device=device)
            reward_history.append(float(r_tensor.mean().item()))

            r_std = r_tensor.std(unbiased=False)
            if float(r_std.item()) < 1e-6:
                advantages = torch.zeros_like(r_tensor)
            else:
                advantages = (r_tensor - r_tensor.mean()) / (r_std + 1e-6)

            with torch.no_grad():
                old_logps = _sequence_token_logprobs(policy_model, seqs, prompt_len)
                ref_logps = _sequence_token_logprobs(ref_model, seqs, prompt_len)

            policy_model.train()
            optimizer.zero_grad(set_to_none=True)
            new_logps = _sequence_token_logprobs(policy_model, seqs, prompt_len)

            log_ratio = new_logps - old_logps
            ratio = torch.exp(log_ratio.clamp(-10.0, 10.0))
            adv_expanded = advantages.unsqueeze(-1)
            surr1 = ratio * adv_expanded
            surr2 = torch.clamp(ratio, 1.0 - config.clip_eps, 1.0 + config.clip_eps) * adv_expanded
            pg_obj = torch.minimum(surr1, surr2)

            # Unbiased nonnegative Schulman KL estimator: exp(ref - new) - (ref - new) - 1
            ref_minus_new = (ref_logps - new_logps).clamp(-10.0, 10.0)
            per_tok_kl = torch.exp(ref_minus_new) - ref_minus_new - 1.0

            denom = gen_mask.sum().clamp(min=1.0)
            loss = -((pg_obj - config.kl_beta * per_tok_kl) * gen_mask).sum() / denom
            if not math.isfinite(float(loss.item())):
                raise RuntimeError("GRPO loss became non-finite")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy_model.parameters(), config.max_grad_norm)
            optimizer.step()

            steps_executed += 1
            kl_history.append(float(((per_tok_kl * gen_mask).sum() / denom).item()))
            loss_history.append(float(loss.item()))

    if strict_verifier and _verifier_fingerprint(reward_fn) != verifier_fingerprint:
        raise VerifierTamperingError(
            f"verifier {verifier_id!r} changed identity/code/seed during training; "
            "the policy must never modify its verifier"
        )

    report: Dict[str, Any] = {
        "algorithm": "grpo_verifiable_rl",
        "steps_executed": steps_executed,
        "config": asdict(config),
        "initial_mean_reward": round(reward_history[0], 4) if reward_history else 0.0,
        "final_mean_reward": round(reward_history[-1], 4) if reward_history else 0.0,
        "mean_reward_all_steps": round(sum(reward_history) / max(1, len(reward_history)), 4),
        "mean_kl_divergence": round(sum(kl_history) / max(1, len(kl_history)), 6),
        "reward_curve": [round(r, 4) for r in reward_history],
    }
    if strict_verifier:
        report["reward_verifier"] = {
            "verifier_id": verifier_id,
            "seed": verifier_seed,
            "fingerprint_sha256": _verifier_fingerprint_sha256(reward_fn),
        }
    return report


def compute_kto_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float = 0.1,
    desirable_weight: float = 1.0,
    undesirable_weight: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Kahneman-Tversky Optimization (KTO) loss for unpaired binary verified/unverified feedback."""
    chosen_kl = (policy_chosen_logps - ref_chosen_logps)
    rejected_kl = (policy_rejected_logps - ref_rejected_logps)
    kl_ref = torch.clamp(0.5 * (chosen_kl.detach().mean() + rejected_kl.detach().mean()), min=0.0)

    chosen_losses = 1.0 - torch.sigmoid(beta * (chosen_kl - kl_ref))
    rejected_losses = 1.0 - torch.sigmoid(beta * (kl_ref - rejected_kl))
    loss = desirable_weight * chosen_losses.mean() + undesirable_weight * rejected_losses.mean()
    return {
        "loss": loss,
        "chosen_reward": (beta * chosen_kl.detach()).mean(),
        "rejected_reward": (beta * rejected_kl.detach()).mean(),
    }


__all__ = [
    "ExactMatchVerifier",
    "GRPOConfig",
    "RewardVerificationError",
    "RewardVerifier",
    "SandboxExecutionError",
    "SandboxLimits",
    "SandboxTimeoutError",
    "SandboxUnavailableError",
    "SandboxedReward",
    "SubprocessSandbox",
    "UnverifiableRewardError",
    "VerifiedReward",
    "VerifierSandbox",
    "VerifierTamperingError",
    "compute_kto_loss",
    "run_sandboxed_verifier",
    "run_verifiable_grpo",
    "verify_rewards",
]
