# Soren post-training: SFT, preferences and verifiable RL

**Date:** 2026-12-23
**Scope:** Phase 11 (WP12) - SFT masking, preference-optimization conditions,
verifiable-reward RL, sandboxed verifiers and reward-hacking rules.
**Implementation:** `ml/post_training/sft.py`, `ml/post_training/grpo.py`,
tests in `tests/unit/test_soren_post_training.py`.

Post-training only ever starts from a Soren checkpoint produced by our own
pretraining run, on data covered by a dataset manifest
(`SOREN_SCHEMAS.md` section 3). Every stage keeps its parent checkpoint, data
digest and configuration; nothing is overwritten in place.

## 1. SFT data requirements

- Conversations are `system? / user / assistant` turns (optionally multi-turn),
  strictly alternating after the optional system message, ending with an
  assistant turn. `build_sft_batch` rejects unknown roles, non-string content,
  an empty assistant target, a system message that is not first, and tool-call
  turns (tool traffic belongs to `ml.instruction_tuning.sft_pipeline`).
- Every example must declare verified rights before it reaches the trainer
  (`rights_verified=True` in the dataset pipeline), and must come from a
  manifest-covered source.
- The tokenizer is the versioned Soren tokenizer (`ml/tokenizer/schema.py`);
  it must define `</s>`, `<|eot|>` and `<pad>`.
- Refusals are ordinary assistant targets. They are supervised, never filtered
  out or replaced by a canned refusal.

## 2. Masking semantics

`build_sft_batch(messages, tokenizer, max_length)` returns an `SFTBatch`:

- `labels[t] == IGNORE_INDEX (-1)` for system/user turns, assistant headers and
  padding; assistant content and its `<|eot|></s>` terminators are supervised.
  Each assistant turn must contribute at least one EOT and one EOS label.
- `attention_mask` is 1 for real tokens and 0 for padding; padding labels are
  always `IGNORE_INDEX`.
- Labels are aligned with `input_ids` (Hugging Face convention);
  `masked_cross_entropy(logits, labels)` shifts internally.

`masked_cross_entropy` is `sum(CE over supervised tokens) / n_supervised`: the
prompt and padding contribute to neither numerator nor denominator, so the
loss is independent of prompt length, padding and batch composition. A batch
with no supervised token raises instead of returning a zero loss.

Truncation to `max_length` is always recorded in `batch.truncation`
(`truncated`, `original_length`, `kept_length`, `dropped_tokens`,
`dropped_assistant_tokens`, `assistant_target_truncated`). Truncation that
removes every assistant target token is rejected - an example is never
silently reduced to a prompt-only sample.

## 3. Preference optimization conditions

DPO/ORPO (`ml/training/dpo.py`, `ml/instruction_tuning/sft_pipeline.py`) is run
only when:

- preference pairs carry **real labels**: chosen/rejected responses were
  produced and judged from actual model outputs or human/verifier decisions,
  never synthesized from the policy's own confidence;
- the **reference policy is tracked**: the frozen `pi_ref` checkpoint, its
  tokenizer digest and the `beta` value are recorded with the run, and the
  reference is never updated during training;
- both sides of every pair supervise at least one response token (response-only
  labels, `-1` elsewhere), and the dataset declares its format, vocab size and
  context length matching the checkpoint.

## 4. Verifiable RL rules

GRPO (`run_verifiable_grpo`) uses group-relative advantages and a KL penalty to
a frozen reference. Rewards are governed by these rules:

1. **External deterministic verifier.** A reward source is a `RewardVerifier`:
   `verifier_id`, a reproducible integer `seed`, and
   `verify(prompt, completion) -> reward`. `verify_rewards` rejects raw
   callables, missing seeds, invalid ids, learned/trainable verifiers
   (`torch.nn.Module`), and verifiers that reference the policy model.
2. **No confidence as correctness.** `verifier_id`s that advertise confidence,
   self-reward, log-prob or perplexity scoring are rejected. A verifier that
   can see the policy can reward its own confidence, so that is rejected too.
3. **Determinism.** The verifier must return the same reward for the same
   input under a perturbed global RNG; randomness must come from
   `verifier.seed`. Rewards must be finite and in `[0, 1]` - out-of-range values
   are rejected, never silently clamped.
4. **The policy cannot modify or bypass its verifier.** A fingerprint of the
   verifier's type, id, seed and `verify` code is captured before scoring,
   checked before and after every call, and re-checked after training. Any
   change raises `VerifierTamperingError`. The legacy callable API keeps
   working, but a `RewardVerifier` passed to `run_verifiable_grpo` always takes
   the strict path and the report records `verifier_id`, `seed` and
   `fingerprint_sha256`.
5. **Sandboxing.** Untrusted verifier code runs through
   `run_sandboxed_verifier(..., limits=SandboxLimits(timeout_s, memory_mb),
   sandbox=...)`. With no sandbox backend it refuses
   (`SandboxUnavailableError`); `SubprocessSandbox` runs the verifier in an
   isolated Python process with a wall-clock timeout and, where the OS supports
   it (POSIX `RLIMIT_AS`), a memory cap. If a requested limit cannot be
   enforced, it refuses rather than running unsandboxed.

## 5. Ablations per stage

Each stage is compared against its own parent checkpoint with the same data,
tokenizer and evaluation harness, varying one factor at a time:

- **SFT:** masking strategy (assistant-only vs. full-sequence), truncation
  policy, data mixture, learning rate and epochs. Metrics: held-out assistant
  loss, EOS-collapse rate, general-LM retention.
- **Preference optimization:** DPO vs. ORPO vs. no preference stage, `beta`,
  pair source (human/verifier), and reference-policy identity. Metrics:
  preference accuracy, reward margin, held-out loss.
- **Verifiable RL:** GRPO vs. no RL, group size, KL coefficient, verifier
  version and seed. Metrics: verifier reward curve, KL to reference, held-out
  verifier score. A win is only claimed when the improvement exceeds seed
  variance on the sealed test set.

## 6. No reward hacking

- Rewards come only from the external verifier; the policy never scores
  itself, and learned reward models are rejected.
- Verifiers are fingerprinted and must stay unchanged for the whole run.
- Out-of-range/non-finite rewards are errors, not clamped wins.
- Reward curves are always reported together with KL divergence, and
  promotions require improvement on held-out verifier tasks - not just higher
  training reward.
