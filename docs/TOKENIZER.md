# Veyra Tokenizer Specification (`veyra-tok-v5.0`)

## 1. Architecture & Algorithm (`ml/tokenizer/schema.py`)

Veyra's versioned tokenizer (`veyra-tok-v5.0`) uses **NFC Unicode normalization** followed by **individual ASCII digit splitting** (`Digits(individual_digits=True)`) and **Byte-Level BPE** (`ByteLevel(add_prefix_space=False)`).

- **Why Byte-Level BPE + Individual Digits**:
  - Byte-Level BPE guarantees **zero out-of-vocabulary (`<unk>`) fallback** across UTF-8 multilingual scripts (Latin, Albanian, Cyrillic, Arabic, CJK, Greek, mathematical symbols, emoji, and source code indentation).
  - Splitting digits (`0`–`9`) prevents arbitrary multi-digit BPE merges (e.g., `202` + `6` vs `20` + `26`) that degrade multi-step arithmetic carry alignment in small and medium Transformers.
  - Compared against WordLevel (`datasets/processed/tokenizer.json`, `vocab=155`) and legacy BPE (`tokenizer_veyra004.json`, `vocab=4096`), `veyra-tok-v5.0` achieves exact lossless UTF-8 round-trip (`test_versioned_tokenizer_roundtrip_across_all_modalities`).

## 2. Deterministic Special Token Schema (`IDs 0..9`)

Backward compatibility with `tokenizer_veyra004.json` (`</s>=0, <pad>=1, <unk>=2`) is strictly preserved:

| ID | Token | Role |
|---|---|---|
| `0` | `</s>` | End-of-sequence (`EOS`) |
| `1` | `<pad>` | Padding token (`PAD`) |
| `2` | `<unk>` | Unknown token (`UNK` — reserved for legacy WordLevel compatibility) |
| `3` | `<s>` | Beginning-of-sequence (`BOS`) |
| `4` | `<|system|>` | System instruction header |
| `5` | `<|user|>` | User turn header |
| `6` | `<|assistant|>` | Assistant turn header |
| `7` | `<|tool_call|>` | Structured JSON tool invocation block |
| `8` | `<|tool_result|>` | Untrusted tool execution output block |
| `9` | `<|eot|>` | End-of-turn delimiter |

## 3. Chat Template & SFT Loss Masking (`veyra-chat-v5.0`)

`VeyraChatTemplate.encode_supervised_conversation()` formats multi-turn `system`, `user`, `assistant`, `tool_call`, and `tool_result` messages and sets `labels = -1` (`IGNORE_INDEX`) on all `system`, `user`, and `tool_result` tokens so gradient updates supervise **only** assistant content, structured tool calls, and `<|eot|>`/`</s>` boundaries.

## 4. Cryptographic Checkpoint-Tokenizer Binding

`save_versioned_tokenizer()` writes `<name>.meta.json` containing the exact `tokenizer_sha256` and special-token map. `verify_tokenizer_checkpoint_binding()` and `load_any_checkpoint()` reject mismatched SHA-256 digests or vocabulary sizes before training resume or inference. Silent synthetic corpus fallbacks are forbidden in production (`allow_synthetic_for_testing=False`).
