#!/usr/bin/env python3
"""Explicit versioned token schema and chat-template system for Veyra foundation models."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from tokenizers import AddedToken, Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers

from ml.path_utils import resolve_portable_path


TOKENIZER_SCHEMA_VERSION = "veyra-tok-v5.0"
CHAT_TEMPLATE_VERSION = "veyra-chat-v5.0"


@dataclass(frozen=True)
class VeyraSpecialTokens:
    """Authoritative special token table for Veyra-005+ models."""
    eos: str = "</s>"
    pad: str = "<pad>"
    unk: str = "<unk>"
    bos: str = "<s>"
    system: str = "<|system|>"
    user: str = "<|user|>"
    assistant: str = "<|assistant|>"
    tool_call: str = "<|tool_call|>"
    tool_result: str = "<|tool_result|>"
    eot: str = "<|eot|>"

    def ordered_list(self) -> List[str]:
        """IDs 0..9 in deterministic order (`</s>=0, <pad>=1, <unk>=2` preserved for backward compatibility)."""
        return [
            self.eos,          # 0
            self.pad,          # 1
            self.unk,          # 2
            self.bos,          # 3
            self.system,       # 4
            self.user,         # 5
            self.assistant,    # 6
            self.tool_call,    # 7
            self.tool_result,  # 8
            self.eot,          # 9
        ]

    def id_map(self) -> Dict[str, int]:
        return {tok: idx for idx, tok in enumerate(self.ordered_list())}


SPECIAL_TOKENS = VeyraSpecialTokens()


class VeyraChatTemplate:
    """Versioned multi-turn chat & tool-calling template with exact response-only loss mask computation."""

    VERSION = CHAT_TEMPLATE_VERSION

    def __init__(self, special_tokens: VeyraSpecialTokens = SPECIAL_TOKENS):
        self.special = special_tokens

    def format_messages(
        self,
        messages: Sequence[Dict[str, Any]],
        add_generation_prompt: bool = False,
    ) -> str:
        """Render structured conversation messages (`system`, `user`, `assistant`, `tool_call`, `tool_result`)."""
        if not messages:
            raise ValueError("messages must not be empty")
        chunks: List[str] = [self.special.bos]
        for msg in messages:
            role = str(msg.get("role", "")).strip().lower()
            content = msg.get("content", "")
            if isinstance(content, (dict, list)):
                content_str = json.dumps(content, ensure_ascii=False, sort_keys=True)
            else:
                content_str = str(content)

            if role == "system":
                chunks.append(f"{self.special.system}\n{content_str}{self.special.eot}\n")
            elif role == "user":
                chunks.append(f"{self.special.user}\n{content_str}{self.special.eot}\n")
            elif role == "assistant":
                tool_calls = msg.get("tool_calls")
                body = content_str
                if tool_calls:
                    serialized_calls = json.dumps(tool_calls, ensure_ascii=False, sort_keys=True)
                    if body:
                        body = f"{body}\n{self.special.tool_call}\n{serialized_calls}"
                    else:
                        body = f"{self.special.tool_call}\n{serialized_calls}"
                chunks.append(f"{self.special.assistant}\n{body}{self.special.eot}{self.special.eos}\n")
            elif role == "tool_call":
                chunks.append(f"{self.special.tool_call}\n{content_str}{self.special.eot}\n")
            elif role in ("tool", "tool_result", "tool_response"):
                chunks.append(f"{self.special.tool_result}\n{content_str}{self.special.eot}\n")
            else:
                raise ValueError(f"Unsupported chat role: {role!r}")

        if add_generation_prompt:
            chunks.append(f"{self.special.assistant}\n")
        return "".join(chunks)

    def encode_supervised_conversation(
        self,
        tokenizer: Tokenizer,
        messages: Sequence[Dict[str, Any]],
        ignore_index: int = -1,
    ) -> Tuple[List[int], List[int]]:
        """Encode multi-turn dialogue and build token-exact labels masking everything EXCEPT assistant responses (+ EOT/EOS)."""
        if not messages:
            raise ValueError("messages must not be empty")
        bos_id = tokenizer.token_to_id(self.special.bos)
        eos_id = tokenizer.token_to_id(self.special.eos)
        eot_id = tokenizer.token_to_id(self.special.eot)

        input_ids: List[int] = []
        labels: List[int] = []

        if bos_id is not None:
            input_ids.append(bos_id)
            labels.append(ignore_index)

        for msg in messages:
            role = str(msg.get("role", "")).strip().lower()
            content = msg.get("content", "")
            content_str = (
                json.dumps(content, ensure_ascii=False, sort_keys=True)
                if isinstance(content, (dict, list))
                else str(content)
            )
            if role == "assistant":
                header = f"{self.special.assistant}\n"
                header_ids = tokenizer.encode(header, add_special_tokens=False).ids
                input_ids.extend(header_ids)
                labels.extend([ignore_index] * len(header_ids))

                tool_calls = msg.get("tool_calls")
                body = content_str
                if tool_calls:
                    serialized_calls = json.dumps(tool_calls, ensure_ascii=False, sort_keys=True)
                    body = f"{body}\n{self.special.tool_call}\n{serialized_calls}" if body else f"{self.special.tool_call}\n{serialized_calls}"

                if eot_id is not None and eos_id is not None:
                    resp_text = f"{body}{self.special.eot}{self.special.eos}\n"
                elif eos_id is not None:
                    resp_text = f"{body}{self.special.eos}\n"
                else:
                    resp_text = f"{body}\n"

                resp_ids = tokenizer.encode(resp_text, add_special_tokens=False).ids
                if not resp_ids:
                    raise ValueError("Assistant turn produced zero tokens")
                input_ids.extend(resp_ids)
                labels.extend(resp_ids)
            else:
                role_tag = {
                    "system": self.special.system,
                    "user": self.special.user,
                    "tool_call": self.special.tool_call,
                    "tool": self.special.tool_result,
                    "tool_result": self.special.tool_result,
                    "tool_response": self.special.tool_result,
                }.get(role)
                if role_tag is None:
                    raise ValueError(f"Unsupported role: {role!r}")
                seg = f"{role_tag}\n{content_str}{self.special.eot}\n"
                seg_ids = tokenizer.encode(seg, add_special_tokens=False).ids
                input_ids.extend(seg_ids)
                labels.extend([ignore_index] * len(seg_ids))

        return input_ids, labels


def build_versioned_bpe_tokenizer(
    corpus_files: Sequence[Path],
    vocab_size: int = 4096,
    min_frequency: int = 2,
    unicode_norm: str = "NFC",
) -> Tuple[Tokenizer, Dict[str, Any]]:
    """Train a professional Byte-Level BPE tokenizer with NFC normalization, individual digit splitting, and full special-token preservation."""
    if not corpus_files:
        raise ValueError("At least one real corpus file is required to train a production tokenizer")
    valid_paths: List[str] = []
    total_bytes = 0
    for p in corpus_files:
        rp = resolve_portable_path(p)
        if not rp.is_file():
            raise FileNotFoundError(f"Tokenizer training file missing: {p}")
        size = rp.stat().st_size
        total_bytes += size
        valid_paths.append(str(rp))
    if total_bytes < 64:
        raise ValueError(
            f"Refusing to train production tokenizer on {total_bytes} bytes (< 64B). "
            "Synthetic fallbacks are disabled in production workflows."
        )

    tokenizer = Tokenizer(models.BPE(unk_token=SPECIAL_TOKENS.unk, byte_fallback=False))
    if unicode_norm == "NFC":
        tokenizer.normalizer = normalizers.NFC()
    elif unicode_norm == "NFKC":
        tokenizer.normalizer = normalizers.NFKC()

    # Split digits individually (improves arithmetic & numerical reasoning) + ByteLevel pre-tokenization
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Digits(individual_digits=True),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True),
    ])
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)
    tokenizer.decoder = decoders.ByteLevel()

    added_specials = [
        AddedToken(tok, special=True, normalized=False)
        for tok in SPECIAL_TOKENS.ordered_list()
    ]
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=added_specials,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train(valid_paths, trainer)
    tokenizer.add_special_tokens(added_specials)

    metadata = {
        "schema_version": TOKENIZER_SCHEMA_VERSION,
        "chat_template_version": CHAT_TEMPLATE_VERSION,
        "algorithm": "ByteLevel-BPE-Digits",
        "unicode_normalization": unicode_norm,
        "vocab_size": tokenizer.get_vocab_size(),
        "requested_vocab_size": vocab_size,
        "special_tokens": {tok: tokenizer.token_to_id(tok) for tok in SPECIAL_TOKENS.ordered_list()},
        "source_bytes": total_bytes,
    }
    return tokenizer, metadata


def save_versioned_tokenizer(tokenizer: Tokenizer, metadata: Dict[str, Any], out_path: Path) -> Dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(out_path))
    sha256 = hashlib.sha256(out_path.read_bytes()).hexdigest()
    meta = dict(metadata)
    meta["tokenizer_sha256"] = sha256
    meta["tokenizer_path"] = out_path.as_posix()
    meta_path = out_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta


def verify_tokenizer_checkpoint_binding(tokenizer_path: Path, checkpoint_metadata: Dict[str, Any]) -> Dict[str, Any]:
    """Verify exact SHA-256 and vocabulary compatibility between a tokenizer and checkpoint."""
    resolved = resolve_portable_path(tokenizer_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Tokenizer not found: {tokenizer_path}")
    actual_sha = hashlib.sha256(resolved.read_bytes()).hexdigest()
    expected_sha = checkpoint_metadata.get("tokenizer_sha256")
    if expected_sha and actual_sha != expected_sha:
        raise ValueError(
            f"Tokenizer digest mismatch: checkpoint expects {expected_sha}, file has {actual_sha}"
        )
    tok = Tokenizer.from_file(str(resolved))
    expected_vocab = checkpoint_metadata.get("vocab_size") or checkpoint_metadata.get("config", {}).get("vocab_size")
    if expected_vocab is not None and int(expected_vocab) != tok.get_vocab_size():
        raise ValueError(
            f"Tokenizer vocab_size ({tok.get_vocab_size()}) != checkpoint vocab_size ({expected_vocab})"
        )
    return {
        "compatible": True,
        "tokenizer_path": resolved.as_posix(),
        "tokenizer_sha256": actual_sha,
        "vocab_size": tok.get_vocab_size(),
    }
