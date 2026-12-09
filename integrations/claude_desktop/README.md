# Experimental local Claude Desktop Messages gateway

**Status: a tested text-only protocol subset, not a working Claude Desktop
integration.** This is a separate local inference service, not an MCP server
or a tool wrapper. `veyra-prime` runs the configured **actual native Veyra
checkpoint** in the gateway process. It does not call Anthropic or any paid
inference service, and does not proxy the existing Veyra API.

Anthropic's [Desktop gateway documentation](https://claude.com/docs/third-party/claude-desktop/gateway)
requires both Messages streaming **and tool use**. This gateway streams real
model tokens but deliberately rejects tool requests, prompt caching, beta
features and other unsupported fields. Claude Desktop Chat, Cowork and Code
may send these fields automatically, so their connection test or a chat can
fail. Desktop was **not available in the Linux test environment**; model
selection, discovery, the Desktop Test connection, and real Desktop sessions
have not been verified. Do not enable agentic workflows or treat this as a
Claude substitute. There is no claim of coherent output or frontier capability.
The settings below are for an **explicitly experimental connection attempt**,
not a promise that it will succeed.

## Files and configuration

Run from the repository root in a trusted local environment. Model weights are
ignored by Git and must already exist on this machine. Do not download or
upload private weights or datasets merely to configure this service.

| Environment variable | Default / meaning |
| --- | --- |
| `VEYRA_GATEWAY_HOST` | `127.0.0.1`; launcher accepts only loopback addresses or `localhost` |
| `VEYRA_GATEWAY_PORT` | `8001` |
| `VEYRA_GATEWAY_API_KEY` | **Required** local Bearer secret, 32–512 header-safe ASCII characters; generate a random key |
| `VEYRA_GATEWAY_MODEL_ID` | `veyra-prime`; the only accepted model identifier |
| `VEYRA_GATEWAY_CHECKPOINT` | `checkpoints/checkpoint_final.pt`; explicit native PyTorch checkpoint |
| `VEYRA_GATEWAY_TOKENIZER` | `datasets/processed/tokenizer.json`; must match that checkpoint |
| `VEYRA_GATEWAY_CHECKPOINT_SHA256` | Optional expected 64-character checkpoint SHA-256 |
| `VEYRA_BACKEND_URL` | `http://127.0.0.1:8000` for the existing Studio/backend. **The gateway does not use it.** |
| `VEYRA_API_KEY` | Separate optional key for the existing Veyra API; set it when running the backend |

The gateway launcher reads process environment variables; it does not load
`.env` automatically. `.env.example` is only a template. Never commit keys,
put them in a URL, paste them in a chat, or use an Anthropic API key as the
Veyra key. Treat a shared static key as a local secret, not a user identity.
The launcher disables access logs and proxy headers, enforces a loopback bind,
and each supported route also requires a loopback peer, loopback Host, and
constant-time Bearer-key comparison. There is no CORS access, TLS, multi-user
authorization, or hardened multi-tenant boundary. Other local processes that
obtain the key can use the service. Use the launcher below rather than binding
the ASGI app to a public interface or using a reverse proxy.

Startup fails when the key is absent/short, files are missing, the architecture
or state is incomplete/incompatible, tokenizer size/IDs differ, or a recorded
hash does not match. Weights are loaded with `weights_only=True`; treat all
model files as trusted local inputs regardless. If a checkpoint records a
tokenizer SHA-256, that digest must match; a moved copy with the same digest
is accepted. Older checkpoints without a tokenizer digest require their
recorded tokenizer path and vocabulary to match, but **path and vocabulary
cannot prove tokenizer identity**. The optional checkpoint digest detects a
mismatch, not a maliciously replaced digest or artifact.

On the development machine, the ignored legacy `checkpoint_final.pt` was
step 35, vocab 155, context 128, and had no tokenizer hash. The ignored V2
smoke checkpoint `checkpoints/veyra010_v2_smoke/checkpoint_final.pt` was step
30, vocab 155, context 128, and recorded the tokenizer SHA-256
`c6a6bef165cf2d68eb76787acfc564ddef7a1b44011d32718089baa5112800b8`.
Its checkpoint SHA-256 was
`be95ffdbaa3f03fc2bf88c438e33048326b5a6682159fc3d1e7c768a7be7faf2`.
These are local test artifacts, not distributed weights or quality claims.
`datasets/processed/tokenizer_veyra004.json` has a 4096-token vocabulary and
is **not compatible** with those 155-token checkpoints.

## Windows PowerShell startup

Open PowerShell at the repository root. If dependencies are already installed,
reuse that environment instead. Installing the CPU PyTorch wheel and Python
packages below uses public package sources, not paid inference; select a CUDA
build only if appropriate for your own hardware.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

**Terminal 1 — existing backend, optional for this gateway.** It is separate
and the gateway still works if this backend is stopped. Configure a different
local backend key; the gateway does not send it to the backend.

```powershell
.\.venv\Scripts\Activate.ps1
$env:VEYRA_API_KEY = python -c "import secrets; print(secrets.token_urlsafe(32))"
$env:VEYRA_API_HOST = "127.0.0.1"
$env:VEYRA_API_PORT = "8000"
$env:VEYRA_BACKEND_URL = "http://127.0.0.1:8000"
python -m uvicorn services.api.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

**Terminal 2 — gateway.** The example generates a different random gateway
key and places it temporarily on the OS clipboard so it can be pasted into the
Desktop setting. The clipboard may be readable by other local applications;
clear it after pasting. Keep this terminal open. Alternatively enter the same
strong key from a password manager without saving it in a script or repository.

```powershell
.\.venv\Scripts\Activate.ps1
$env:VEYRA_GATEWAY_HOST = "127.0.0.1"
$env:VEYRA_GATEWAY_PORT = "8001"
$env:VEYRA_GATEWAY_MODEL_ID = "veyra-prime"
$env:VEYRA_GATEWAY_CHECKPOINT = "checkpoints/checkpoint_final.pt"
$env:VEYRA_GATEWAY_TOKENIZER = "datasets/processed/tokenizer.json"
$env:VEYRA_BACKEND_URL = "http://127.0.0.1:8000" # for Studio; not used by gateway
$env:VEYRA_GATEWAY_API_KEY = python -c "import secrets; print(secrets.token_urlsafe(32))"
Set-Clipboard -Value $env:VEYRA_GATEWAY_API_KEY
python -m integrations.claude_desktop
```

The configured checkpoint/tokenizer must be present on that Windows machine.
To use the V2 smoke checkpoint *if restored locally*, set
`VEYRA_GATEWAY_CHECKPOINT` to
`checkpoints/veyra010_v2_smoke/checkpoint_final.pt` and use the matching
155-token tokenizer above. Run Desktop and the gateway on the **same machine**:
`127.0.0.1` in Desktop always refers to Desktop's own computer.

## Intended Desktop settings (experimental)

In Claude Desktop, navigate to **Developer → Configure Third-Party Inference**
and use these values if your installed version exposes them:

- Provider: **Gateway**; authentication: **Static API key**.
- Base URL: `http://127.0.0.1:8001` — **no `/v1` suffix**.
- API key: the local `VEYRA_GATEWAY_API_KEY` copied above, **not** an Anthropic key.
- Authorization header: **Bearer**. Leave artifact origin and custom headers empty.
- Explicit model ID: `veyra-prime` (or your configured `VEYRA_GATEWAY_MODEL_ID`);
  display name: `Veyra Prime`; enable as the default model.
- Enable model discovery: `GET /v1/models` is implemented and was verified
  locally with the Anthropic Python SDK. Some Desktop versions may filter
  non-Claude IDs; retain the explicit model entry. Desktop discovery itself
  has not been tested.

After pasting, clear the clipboard in another PowerShell window:
`Set-Clipboard -Value ""`. Try **Test connection** only as an experiment. Even
if health and discovery work, Desktop can still reject the service because
its required tool/caching/beta behavior is unsupported. Do not work around
this by fabricating `tool_use` responses or bypassing approval.

## Local protocol smoke test

In a third PowerShell window at the repository root, activate the environment
and enter the **same gateway key** securely (before clearing the clipboard, or
use your password manager). Do not enter the backend or an Anthropic key.

```powershell
.\.venv\Scripts\Activate.ps1
$secure = Read-Host "Local gateway key" -AsSecureString
$env:VEYRA_GATEWAY_API_KEY = [System.Net.NetworkCredential]::new("", $secure).Password
$headers = @{ Authorization = "Bearer $env:VEYRA_GATEWAY_API_KEY"; "anthropic-version" = "2023-06-01" }
Invoke-RestMethod http://127.0.0.1:8001/health -Headers $headers
Invoke-RestMethod http://127.0.0.1:8001/v1/models -Headers $headers
$body = @{ model = "veyra-prime"; max_tokens = 8; temperature = 0;
           messages = @(@{ role = "user"; content = "hello" }) } | ConvertTo-Json -Depth 10
Invoke-RestMethod http://127.0.0.1:8001/v1/messages -Method Post -Headers $headers -ContentType "application/json" -Body $body
```

For an actual SSE client, optionally install the free Python SDK into this
virtual environment (`python -m pip install "anthropic>=0.40,<1"`) and run:

```powershell
@'
import os, anthropic, httpx
with httpx.Client(trust_env=False) as http:
    client = anthropic.Anthropic(auth_token=os.environ["VEYRA_GATEWAY_API_KEY"],
                                 base_url="http://127.0.0.1:8001", http_client=http)
    with client.messages.stream(model="veyra-prime", max_tokens=8, temperature=0,
                                messages=[{"role": "user", "content": "hello"}]) as stream:
        for chunk in stream.text_stream:
            print(chunk, end="", flush=True)
        print("\n", stream.get_final_message().usage)
'@ | python -
```

The tiny local tokenizer may not represent uppercase letters, digits,
punctuation or Unicode. Before inference, the gateway rejects unknown or
special IDs, invalid/uncovered offsets, and a decoded prompt whose
**non-whitespace** characters differ from the supplied role-labelled prompt.
Offsets alone are insufficient: a normalizer can drop characters within an
apparently covered span. This is deliberately **not** a lossless-text check:
the comparison ignores whitespace because this tokenizer has no decoder and
inserts spaces between BPE pieces. Whitespace, indentation, line breaks and
turn boundaries can be lost or changed. For example, the supplied tokenizer
encodes `ll` and `l l` identically in the same conversation. Do not use this
checkpoint for code or other whitespace-sensitive input, or assume faithful
chat/history serialization. `hello` is a representable pipeline smoke input
for the two checkpoints above, not a guarantee of a meaningful answer. The
backend's `/api/generate` is non-streaming and decodes prompt plus completion;
it is deliberately not presented as a live stream.

## Supported subset and security boundaries

- `GET /health` and `GET /v1/models` require Bearer authentication. Model-list
  pagination, `POST /v1/messages`, Anthropic-shaped errors, non-streaming and
  SSE event lifecycle are implemented. One generation at a time is allowed;
  concurrent requests receive HTTP 429. Request bodies are capped at 1 MiB,
  including chunked bodies. No prompt or credential logging is implemented.
- Text `system`, user/assistant history, consecutive turns, assistant prefill,
  text blocks, `temperature` (0–1), `top_p` (0–1), `top_k`, `max_tokens`,
  and up to 16 nonempty stop strings (256 characters each) are supported.
  History is flattened to plain role-labelled text, **not** a trained chat
  template. Role labels do not provide instruction hierarchy or isolation.
- The stream runs one actual native forward pass per generated token and emits
  decoded deltas as soon as safe. Stop prefixes and partial UTF-8 are buffered
  as needed. Token usage counts tokenizer IDs sent to the model and sampled
  output IDs, including EOS or a token containing a stop string; it is not an
  estimate in Anthropic tokens. Prompt plus output never exceeds the loaded
  context. An oversized prompt is rejected; if generation fills the remaining
  context before `max_tokens`, the stop reason is
  `model_context_window_exceeded`.
- Tools and tool-choice fields, tool-use/result blocks, caching, metadata,
  beta headers, images, thinking, structured output and other unknown fields
  are rejected, not silently ignored. `/v1/messages/count_tokens`, prompt
  caching, batch inference, multimodal inputs and MCP are not implemented.
- The existing Veyra `ApprovalSystem` uses action-bound hashes, expiry and
  single-use receipts, while `AGENT_AUTONOMOUS_EXECUTION` remains `False`.
  Its approver identifier is not authenticated and those in-memory receipts are
  not automatically tied to Desktop's approvals. This gateway never invokes
  the agent, requests approval, emits `tool_use`, or executes a tool. Supporting
  agentic Desktop workflows requires a capable evaluated model, a safe
  protocol bridge, authenticated human approval bound to each exact action,
  and independent security testing.

## Verification and references

The automated integration tests create small synthetic **test-only** native
weights and test request validation, authentication, streamed and non-streamed
responses, usage, stop boundaries, errors, model/tokenizer mismatch, unsafe
pickles, concurrency and client disconnects. A real TCP test gates the second
forward step to prove a first delta arrives before generation completes. The
optional SDK test talks to a local server. Where the ignored checkpoints are
present, additional tests exercise those real weights and tokenizer; otherwise
those tests skip rather than download anything.

```powershell
python -m pip install "anthropic>=0.40,<1"  # optional SDK test
python -m pytest tests/integration/test_claude_gateway.py -q
```

On 2026-12-09, the Anthropic Python SDK 0.125.0 was also exercised over local
TCP with the real V2 smoke checkpoint: authenticated health/discovery,
non-streaming, system/history, SSE (8 incremental deltas), token usage and
rejection of tools passed. Its greedy output for `hello` was `e e e e e e e e`;
this is evidence of the pipeline, **not** useful language capability. No
Claude Desktop Test connection was possible in the Linux sandbox.

References: [Desktop gateway requirements](https://claude.com/docs/third-party/claude-desktop/gateway),
[Messages API](https://platform.claude.com/docs/en/api/messages/create),
[SSE lifecycle](https://platform.claude.com/docs/en/build-with-claude/streaming),
[Models list](https://platform.claude.com/docs/en/api/models/list), and
[Claude Code gateway compatibility](https://code.claude.com/docs/en/llm-gateway-protocol)
(accessed 2026-12-09). See `docs/ASCEND6_FINAL_REPORT.md` for the broader
platform's results and limitations.
