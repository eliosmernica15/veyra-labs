"""Veyra-006 advanced chat orchestration: RAG + streaming + tool-call parse."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import torch

from ml.inference.tool_calling import (
    build_tool_system_preamble,
    parse_tool_calls,
    strip_tool_blocks,
)
from ml.path_utils import resolve_portable_path
from ml.retrieval.rag import LocalTextIndex, build_rag_prompt
from ml.tokenizer.train_tokenizer import load_tokenizer
from ml.training.checkpoint import load_checkpoint


def stream_chat_tokens(
    checkpoint_path: Path,
    prompt: str,
    *,
    tokenizer_path: Path | None = None,
    max_new_tokens: int = 64,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.95,
    seed: int | None = None,
    rag_index: LocalTextIndex | None = None,
    rag_top_k: int = 3,
    enable_tools: bool = True,
) -> Iterator[dict[str, Any]]:
    """Yield incremental chat events: token / tool_calls / final."""
    model, state, config = load_checkpoint(checkpoint_path)
    recorded = state.get("tokenizer_path")
    if recorded:
        recorded = resolve_portable_path(recorded)
        if tokenizer_path is not None and resolve_portable_path(tokenizer_path).resolve() != recorded.resolve():
            raise ValueError("Tokenizer does not match checkpoint")
        tokenizer_path = recorded
    if tokenizer_path is None:
        raise ValueError("No tokenizer available")
    tokenizer = load_tokenizer(tokenizer_path)
    eos_token_id = tokenizer.token_to_id("</s>")
    pad_token_id = tokenizer.token_to_id("<pad>")

    system = build_tool_system_preamble() if enable_tools else None
    chunks = rag_index.search(prompt, top_k=rag_top_k) if rag_index is not None else []
    composed = build_rag_prompt(prompt, chunks, system_preamble=system)
    encoding = tokenizer.encode(composed, add_special_tokens=False)
    if not encoding.ids:
        raise ValueError("Prompt produced no tokens")
    input_ids = torch.tensor([encoding.ids], dtype=torch.long)
    model.eval()

    generated_ids: list[int] = []
    with torch.no_grad():
        for chunk in model.generate_stream(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            seed=seed,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            use_cache=True,
        ):
            # Legacy layouts stream token tensors; modern presets stream
            # (next_token, full_sequence) pairs for cache-aware consumers.
            next_token = chunk[0] if isinstance(chunk, tuple) else chunk
            token_id = int(next_token[0].item())
            generated_ids.append(token_id)
            piece = tokenizer.decode([token_id])
            yield {
                "type": "token",
                "token_id": token_id,
                "text": piece,
                "architecture": config.architecture,
            }
            if eos_token_id is not None and token_id == eos_token_id:
                break

    full_text = tokenizer.decode(generated_ids)
    tool_calls = parse_tool_calls(full_text) if enable_tools else []
    if tool_calls:
        yield {
            "type": "tool_calls",
            "calls": [
                {"name": call.name, "arguments": call.arguments}
                for call in tool_calls
            ],
        }
    yield {
        "type": "final",
        "prompt": composed,
        "output": strip_tool_blocks(full_text),
        "raw_output": full_text,
        "retrieved": [
            {"doc_id": chunk.doc_id, "score": chunk.score, "source_path": chunk.source_path}
            for chunk in chunks
        ],
        "step": state.get("step"),
        "architecture": config.architecture,
    }
