#!/usr/bin/env python3
"""DOCUMENTATION-ONLY notes on DeepSeek-V4.1-Flash-1214 prompt encoding.

STOP. READ BEFORE USING ANY CONSTANT FROM THIS MODULE.

The reference implementation shipped in the model repository
(``encoding/encoding.py``, ``inference/model.py`` and friends in
``deepseek-ai/DeepSeek-V4.1-Flash-1214``) was **NOT executed, NOT imported
and NOT copied** when these notes were produced. The facts below were read
from Hugging Face API metadata and small text configuration files
(``tokenizer_config.json``, ``config.json``, and the ``chat_template_jinja``
string exposed in the model API metadata) on 2026-12-27. Only short factual
token strings are reproduced here; no upstream code is included.

Any future adapter that builds DeepSeek-V4.1 prompts, loads DeepSeek
weights, or adapts the upstream ``encoding/`` logic requires:

1. an explicit owner review of the upstream reference code recorded in the
   repository, and
2. a loader that keeps remote code disabled
   (``trust_remote_code=False``) exactly as ``ml/foundation/hf_loader.py``
   does for local foundations.

Until that review exists, this module is data for a human reviewer, not an
execution path. It intentionally contains no prompt-building function, no
tokenizer call and no network code.
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# Provenance of these notes (metadata only; nothing was downloaded or run)
# ---------------------------------------------------------------------------

MODEL_ID = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
PINNED_REVISION = "1589ebaad349c28fa53ee02584ff0b48c1728522"
LICENSE_CLAIMED = "MIT (model card / HF tag license:mit; UNVERIFIED - owner review required)"

REFERENCE_CODE_EXECUTED = False
REQUIRES_OWNER_REVIEW = True
REMOTE_CODE_ALLOWED = False

# ---------------------------------------------------------------------------
# Special tokens (short factual strings from tokenizer_config.json and the
# chat-template metadata; "｜" is U+FF5C FULLWIDTH VERTICAL LINE and "▁" is
# U+2581 LOWER ONE EIGHTH BLOCK, exactly as published upstream)
# ---------------------------------------------------------------------------

BOS_TOKEN = "<｜begin▁of▁sentence｜>"
EOS_TOKEN = "<｜end▁of▁sentence｜>"
PAD_TOKEN = "<｜end▁of▁sentence｜>"  # tokenizer_config.json: pad == eos
SYSTEM_TOKEN = "<｜System｜>"
USER_TOKEN = "<｜User｜>"
ASSISTANT_TOKEN = "<｜Assistant｜>"
LATEST_REMINDER_TOKEN = "<｜latest_reminder｜>"
IMAGE_TOKEN = "<｜deepseek_image｜>"
DSML_TOKEN = "｜DSML｜"  # no angle brackets; blocks wrap it, e.g. "<｜DSML｜ calls>"
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"

SPECIAL_TOKENS = {
    "bos": BOS_TOKEN,
    "eos": EOS_TOKEN,
    "pad": PAD_TOKEN,
    "system": SYSTEM_TOKEN,
    "user": USER_TOKEN,
    "assistant": ASSISTANT_TOKEN,
    "latest_reminder": LATEST_REMINDER_TOKEN,
    "image": IMAGE_TOKEN,
    "dsml": DSML_TOKEN,
}

# Task/channel tokens appearing in the published chat template metadata.
TASK_TOKENS = {
    "action": "<｜action｜>",
    "query": "<｜query｜>",
    "authority": "<｜authority｜>",
    "domain": "<｜domain｜>",
    "title": "<｜title｜>",
    "read_url": "<｜read_url｜>",
}

# ---------------------------------------------------------------------------
# tokenizer_config.json / config.json facts (read as text, never executed)
# ---------------------------------------------------------------------------

TOKENIZER_CONFIG_FACTS = {
    "bos_token": BOS_TOKEN,
    "eos_token": EOS_TOKEN,
    "pad_token": PAD_TOKEN,
    "unk_token": None,
    "add_bos_token": False,
    "add_eos_token": False,
    "model_max_length": 1_048_576,
    "tokenizer_class": "PreTrainedTokenizerFast",
}

CONFIG_FACTS = {
    "architectures": ("DeepseekV41ForCausalLM",),
    "model_type": "deepseek_v41",
    "bos_token_id": 0,
    "eos_token_id": 1,
    "pad_token_id": 2,
    "image_token_id": 129_264,
    "vocab_size": 129_280,
    "max_position_embeddings": 1_048_576,
    "quantization": "fp8 (quant_method=fp8, dynamic activation scheme)",
}

# ---------------------------------------------------------------------------
# Chat-template behaviour described by the published template metadata.
# These are reviewer notes only: no template code is reproduced or run here.
# ---------------------------------------------------------------------------

THINKING_MODES = ("thinking", "chat")
DEFAULT_THINKING_MODE = "thinking"
THINKING_ALIASES = ("thinking", "enable_thinking")
DEFAULT_REASONING_EFFORT = "high"
REASONING_EFFORT_STRINGS = ("low", "high", "max")

# DSML tool-call markers (short factual strings only, not a parser).
DSML_CALLS_OPEN = "<｜DSML｜ calls>"
DSML_CALLS_CLOSE = "</｜DSML｜ calls>"
DSML_INVOKE_OPEN_PREFIX = "<｜DSML｜ invoke name="

REVIEW_NOTES = (
    "Prompt starts with the BOS token; assistant turns end with the EOS token unless wo_eos is set upstream.",
    "In thinking mode the template emits a reasoning-effort budget line and wraps reasoning in <think>...</think>.",
    "reasoning_effort defaults to 'high' (budget 75 in the published template); 'none' disables thinking unless thinking is set explicitly.",
    "Tool calls are rendered as DSML blocks (<｜DSML｜ calls> ... <｜DSML｜ invoke ...>); tool-call arguments must be dicts upstream.",
    "Images are separate content blocks rendered as the image token; the image token inside a text block is rejected upstream.",
    "Mid-conversation system messages are treated as user turns upstream; user messages holding only tool results do not start a turn.",
    "Assistant reasoning may be read from reasoning_content (alias: thinking) upstream.",
    "Any adapter must be written from a reviewed reading of encoding/ - this module deliberately provides constants only, no encoder.",
)

__all__ = [
    "ASSISTANT_TOKEN",
    "BOS_TOKEN",
    "CONFIG_FACTS",
    "DEFAULT_REASONING_EFFORT",
    "DEFAULT_THINKING_MODE",
    "DSML_CALLS_CLOSE",
    "DSML_CALLS_OPEN",
    "DSML_INVOKE_OPEN_PREFIX",
    "DSML_TOKEN",
    "EOS_TOKEN",
    "IMAGE_TOKEN",
    "LATEST_REMINDER_TOKEN",
    "LICENSE_CLAIMED",
    "MODEL_ID",
    "PAD_TOKEN",
    "PINNED_REVISION",
    "REASONING_EFFORT_STRINGS",
    "REFERENCE_CODE_EXECUTED",
    "REMOTE_CODE_ALLOWED",
    "REQUIRES_OWNER_REVIEW",
    "REVIEW_NOTES",
    "SPECIAL_TOKENS",
    "SYSTEM_TOKEN",
    "TASK_TOKENS",
    "THINKING_ALIASES",
    "THINKING_MODES",
    "THINK_CLOSE",
    "THINK_OPEN",
    "TOKENIZER_CONFIG_FACTS",
    "USER_TOKEN",
]
