# GENESIS-14A: Inference Optimization, Prefix KV-Caching & INT8/INT4 Quantization

## 1. Prefix-Hash KV-Cache Store (`ml/inference/engine.py`)
`PrefixKVCacheStore` hashes prompt token prefixes (`SHA-256`) and slices per-layer `VeyraKVCache` tensors (`[B, H_kv, :k, D_h]`) so multi-turn conversations and shared system prompts bypass redundant prefill computation.
- Verified in `runs/genesis_frontier_benchmark.json` (`veyra-007` Dense `820,736` params on CPU):
  - Cold prefill (`32` prompt tokens, `0` cached): `cached_prefix_tokens = 0`
  - Warm prefix turn (`30/32` shared prefix tokens): `cached_prefix_tokens = 30`, `ttft_ms = 4.17 ms`, decode throughput **`424.03 tokens/sec`**, process RSS `861.45 MB`.

## 2. Dynamic INT8 & Symmetric Groupwise INT4 Quantization Audit
Evaluated directly against FP32 `veyra-007` (`3,545,152` parameter bytes) on held-out sequences (`runs/genesis_frontier_benchmark.json`):

| Precision Mode | Linear Weight Bytes | Compression Ratio | Top-1 Token Agreement vs FP32 | Logit KL Divergence vs FP32 |
|---|---:|---:|---:|---:|
| **FP32 Reference** | 3,276,800 B | `1.00x` | `100.00%` | `0.000000` |
| **Dynamic INT8 (`qint8`)** | ~819,200 B | `~4.00x` | **`92.19%`** | **`0.087905`** |
| **Symmetric INT4 (`group=32`)** | **460,800 B** | **`7.11x`** | **`93.75%`** | `0.532967` |

Both quantized modes preserve `> 92%` greedy token agreement on CPU while shrinking linear projection storage up to `7.11x`.
