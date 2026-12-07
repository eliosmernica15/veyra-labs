# Veyra Prime Model Baseline

## Scope and evidence

This baseline describes the checkpoint actually loaded by the local API and
used in the Studio browser session for this work. It does not substitute
metadata from another release or infer model quality from a model name,
configuration default, or recorded training step.

Evidence includes the live `GET /v1/status` and `GET /api/checkpoints`
responses, strict loading and parameter counting of the active checkpoint,
the checkpoint's serialized metadata, existing tokenizer checks, and direct
interactive generation and retrieval tests. The checkpoint was not modified.

## Active model

| Property | Observed value |
|---|---|
| Checkpoint | `checkpoints/checkpoint_step_50.pt` |
| Recorded step | 50 |
| Vocabulary | 155 |
| Context limit | 128 tokens |
| Embedding width | 128 |
| Transformer layers | 4 |
| Attention heads / KV heads | 4 / 4 (ordinary multi-head attention) |
| Feed-forward width | 256 |
| Positional encoding | Learned |
| Normalization | LayerNorm |
| Feed-forward activation | GELU |
| Parameters | 564,352 (counted from the strictly loaded model) |
| API capability status | `experimental` |
| Tokenizer compatibility | `path_only_unverified` |
| API quality-validation flag | `false` |

The source implementation also supports RoPE, RMSNorm, SwiGLU, grouped-query
attention, and other newer architecture settings. Those are not the settings
in the active checkpoint: it loads with learned positions, LayerNorm, GELU,
and four KV heads. Source-code support for an option is not evidence that the
loaded model uses it.

## Checkpoint provenance and tokenizer

The checkpoint contains model and optimizer state, a recorded step, a loss
field, a configuration, and a tokenizer path. It does not contain a verified
dataset-manifest hash, tokenizer hash, training-document hashes, or sufficient
training history to independently establish its lineage. The recorded step
is not proof of the amount, quality, or provenance of training.

The checkpoint is therefore treated as an **experimental demonstration
checkpoint**. The available evidence does not justify calling it a fully
pretrained or production fine-tuned model, nor does it establish that it was
randomly initialized or trained on any particular corpus.

The active tokenizer is only path-paired, not fingerprint-verified. Existing
tests of the checked-in historical tokenizer report altered spacing and
fragmented decoding. A matching vocabulary size alone does not establish
token-ID compatibility. Do not replace the tokenizer independently of the
weights.

The expected local `datasets/processed/train.pt` file was absent during this
run. No training or evaluation job was started, and no new weights were
produced.

## Observed behavior

These are exploratory local inference checks, not a standardized benchmark:

- A short general prompt completed in 352 ms in one request, with 65 input
  tokens and 16 output tokens. The response repeated or fragmented prompt
  material rather than answering.
- Reasoning, code generation, instruction-following, and a beginning/middle/end
  document question were exercised against the real checkpoint. Outputs were
  incoherent or failed the requested task/format; no usable code was produced.
- The document test used 101 input tokens and 8 requested output tokens within
  the 128-token context, but did not recover the distributed facts.
- A deliberately small approved knowledge document was indexed and returned
  by search. With retrieval enabled, the Playground response reported
  `retrieval.used=true` and included the test source ID. This confirms retrieval
  wiring and attribution, not correct model use of retrieved facts: the output
  was still incoherent. Retrieved text is marked `retrieved_unverified`.
- A first retrieval attempt exceeded the available prompt budget and was
  rejected. With a minimal prompt and a concise fixture, inference ran at 116
  input tokens plus 8 requested output tokens, leaving 4 context tokens.

No aggregate accuracy, perplexity, coding score, or capability claim is
derived from these small checks. The model's reasoning, mathematical
reliability, instruction following, multilingual quality, and long-document
understanding remain unvalidated and should be treated as inadequate for
reliable use based on the observed outputs.

## Context and runtime limits

The active checkpoint's native context is 128 tokens. This is the enforced
model limit, not a million-token capability. Retrieval is a separate lexical
knowledge feature and does not increase native context. No million-token input
was processed or evaluated.

The tested environment was Python 3.11 with CPU-only PyTorch; CUDA was
unavailable. The local API and Studio were launched, and the browser was used
to verify checkpoint readiness, generation, context-limit errors, document
indexing, search, and opt-in retrieval. No external model provider was
configured or used.

## Suitability assessment

| Capability | Baseline assessment |
|---|---|
| Complex reasoning and mathematics | Not demonstrated; observed reasoning output was incorrect/incoherent. |
| Coding | Not demonstrated; observed code response was unusable. |
| Long-context understanding | Inadequate evidence; 128-token native context and failed distributed-fact check. |
| Instruction following | Not demonstrated; observed response failed the requested format. |
| Tool use and multi-turn conversations | Not established by these model-generation tests. |
| Multilingual tasks | Not evaluated. |
| High-quality generation | Not demonstrated; several real generations were incoherent. |
| Efficient inference | One 352 ms CPU request is an observation, not a performance benchmark. |

The current weights and context configuration are not suitable evidence for a
general-purpose assistant or frontier-level capability. The implementation
contains some modern Transformer options, but changing architecture alone
would not address the missing training provenance, tokenizer compatibility,
data availability, or measured capability failures.

## Baseline next steps

1. Re-establish a reproducible, licensed training corpus and record its
   manifest and document hashes.
2. Produce a tokenizer that passes exact round-trip checks, then train or
   fine-tune a checkpoint paired to that tokenizer and manifest.
3. Evaluate on documented held-out tasks with repeatable prompts, token counts,
   answer checks, and resource measurements before claiming improvements.
4. Treat architecture changes and longer context as experiments; compare them
   against this baseline and measure actual end-to-end processing before
   advertising support.
