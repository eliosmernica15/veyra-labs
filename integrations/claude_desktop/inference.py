"""Incremental inference using actual Veyra weights, never a fabricated reply."""
from __future__ import annotations

import logging
import re
import secrets
from dataclasses import dataclass
from pathlib import Path

import torch

from integrations.claude_desktop.config import GatewaySettings
from integrations.claude_desktop.protocol import MessagesRequest, render_prompt
from ml.path_utils import resolve_portable_path
from ml.tokenizer.artifacts import sha256_file
from ml.tokenizer.train_tokenizer import load_tokenizer, tokenizer_sha256
from ml.training.checkpoint import load_checkpoint

logger = logging.getLogger("veyra.claude_gateway")


class ModelLoadError(RuntimeError):
    """The configured files cannot safely be used together."""


class InputError(ValueError):
    """A valid protocol request cannot be represented by this model."""


class DecodeError(RuntimeError):
    """The incremental decoder cannot faithfully complete this output."""


@dataclass(frozen=True)
class PreparedRequest:
    ids: list[int]
    max_tokens: int
    budget: int
    temperature: float
    top_p: float
    top_k: int
    stops: list[str]


@dataclass(frozen=True)
class Step:
    text: str
    done: bool
    output_tokens: int
    stop_reason: str | None = None
    stop_sequence: str | None = None


class StopFilter:
    """Withhold a possible stop prefix so stop strings never leak into SSE."""

    def __init__(self, sequences: list[str]):
        self.sequences = sequences
        self.pending = ""

    def feed(self, text: str) -> tuple[str, str | None]:
        text = self.pending + text
        matches = [(text.find(s), i, s) for i, s in enumerate(self.sequences) if text.find(s) >= 0]
        if matches:
            pos, _, sequence = min(matches)  # earliest match, request order breaks ties
            self.pending = ""
            return text[:pos], sequence
        keep = 0
        for sequence in self.sequences:
            for n in range(1, min(len(sequence) - 1, len(text)) + 1):
                if n > keep and text.endswith(sequence[:n]):
                    keep = n
        if keep:
            self.pending = text[-keep:]
            return text[:-keep], None
        self.pending = ""
        return text, None

    def finish(self) -> str:
        result, self.pending = self.pending, ""
        return result


class NativeModel:
    """Load one explicit native checkpoint and its matching tokenizer once."""

    def __init__(self, settings: GatewaySettings):
        checkpoint = resolve_portable_path(settings.checkpoint)
        tokenizer_path = resolve_portable_path(settings.tokenizer)
        if not checkpoint.is_file():
            raise ModelLoadError(f"Veyra checkpoint not found: {checkpoint}")
        if not tokenizer_path.is_file():
            raise ModelLoadError(f"Veyra tokenizer not found: {tokenizer_path}")
        if settings.checkpoint_sha256 and not secrets.compare_digest(
            sha256_file(checkpoint), settings.checkpoint_sha256.lower()
        ):
            raise ModelLoadError("checkpoint SHA-256 does not match the configured digest")
        try:
            model, state, config = load_checkpoint(checkpoint)
        except Exception as exc:
            raise ModelLoadError(f"incompatible or unsafe Veyra checkpoint: {exc}") from exc

        config_dict = state.get("config") or {}
        arch = config_dict.get("arch_version", state.get("arch_version")) or "veyra-legacy-v1"
        other_arch = state.get("arch_version")
        if arch not in {"veyra-legacy-v1", "veyra-v2"} or (other_arch and other_arch != arch):
            raise ModelLoadError("unsupported or inconsistent checkpoint architecture")
        if (state.get("vocab_size", config.vocab_size) != config.vocab_size or
                config_dict.get("vocab_size", config.vocab_size) != config.vocab_size):
            raise ModelLoadError("checkpoint vocabulary metadata disagrees with its model configuration")
        try:
            # The legacy shared loader is permissive for old tooling. A gateway
            # must not silently serve randomly initialized missing parameters.
            model.load_state_dict(state["model_state_dict"], strict=True)
            if model.tok_embed.weight is model.lm_head.weight:
                a, b = state["model_state_dict"]["tok_embed.weight"], state["model_state_dict"]["lm_head.weight"]
                if not torch.equal(a, b):
                    raise ValueError("tied embedding and output weights disagree")
        except Exception as exc:
            raise ModelLoadError(f"checkpoint state is incomplete or incompatible: {exc}") from exc
        if isinstance(config.context_length, bool) or not isinstance(config.context_length, int) or config.context_length < 2:
            raise ModelLoadError("checkpoint context length must be at least two tokens")

        recorded_hash = state.get("tokenizer_sha256")
        if recorded_hash:
            if not isinstance(recorded_hash, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", recorded_hash):
                raise ModelLoadError("checkpoint contains an invalid tokenizer SHA-256")
            if not secrets.compare_digest(recorded_hash.lower(), tokenizer_sha256(tokenizer_path)):
                raise ModelLoadError("tokenizer SHA-256 does not match the checkpoint")
            self.tokenizer_identity = "sha256_verified"
        else:
            recorded = state.get("tokenizer_path")
            if not isinstance(recorded, str) or not recorded or (
                resolve_portable_path(recorded).resolve() != tokenizer_path.resolve()
            ):
                raise ModelLoadError("checkpoint has no tokenizer hash and its recorded tokenizer path does not match")
            self.tokenizer_identity = "recorded_path_and_vocab_only"
            logger.warning("Checkpoint has no tokenizer hash; tokenizer identity is not cryptographically verified")
        try:
            tokenizer = load_tokenizer(tokenizer_path)
            # A saved tokenizer may itself specify truncation/padding. Disable
            # both rather than silently change the supplied conversation.
            tokenizer.no_truncation()
            tokenizer.no_padding()
            vocab = tokenizer.get_vocab(with_added_tokens=True)
        except Exception as exc:
            raise ModelLoadError(f"could not load the configured tokenizer: {exc}") from exc
        if tokenizer.get_vocab_size(with_added_tokens=True) != config.vocab_size:
            raise ModelLoadError("tokenizer vocabulary size does not match the checkpoint")
        if set(vocab.values()) != set(range(config.vocab_size)) or len(vocab) != config.vocab_size:
            raise ModelLoadError("tokenizer IDs must uniquely cover the checkpoint vocabulary")
        eos = tokenizer.token_to_id("</s>")
        if eos is None or not 0 <= eos < config.vocab_size:
            raise ModelLoadError("tokenizer must define a valid </s> end-of-sequence token")
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.context_length = config.context_length
        self.eos_id = eos
        self.architecture = arch
        self.checkpoint_step = state.get("step")
        self.special_ids = {id_ for id_, token in tokenizer.get_added_tokens_decoder().items() if token.special}
        for unknown_token in ("<unk>", getattr(tokenizer.model, "unk_token", None)):
            if unknown_token is not None:
                unk = tokenizer.token_to_id(unknown_token)
                if unk is not None:
                    self.special_ids.add(unk)

    def prepare(self, request: MessagesRequest) -> PreparedRequest:
        prompt = render_prompt(request)
        try:
            encoding = self.tokenizer.encode(prompt, add_special_tokens=False)
        except Exception as exc:
            raise InputError("the configured tokenizer could not encode the conversation") from exc
        ids = encoding.ids
        if not ids:
            raise InputError("the conversation produced no input tokens")
        if any(id_ in self.special_ids for id_ in ids):
            raise InputError("the tokenizer produced an unknown or literal special token in the conversation")
        # Offsets alone do not establish fidelity: a normalizer can remove or
        # alter characters while the resulting token still spans their offsets.
        # Compare the complete decoded prompt as well. Ignore whitespace in
        # this comparison because legacy tokenizers without a decoder insert
        # spaces between BPE pieces. Consequently this is NOT a lossless
        # round-trip check: whitespace/turn boundaries may still be lost.
        covered = bytearray(len(prompt))
        for start, end in encoding.offsets:
            if not 0 <= start <= end <= len(prompt):
                raise InputError("the tokenizer returned invalid input offsets")
            covered[start:end] = b"\x01" * (end - start)
        if any(not c.isspace() and not covered[i] for i, c in enumerate(prompt)):
            raise InputError("the tokenizer cannot represent every non-whitespace character in this conversation")
        remaining = self.context_length - len(ids)
        if remaining < 1:
            raise InputError(f"prompt is too long for the model's {self.context_length}-token context window")
        try:
            decoded = self.tokenizer.decode(ids, skip_special_tokens=False)
        except Exception as exc:
            raise InputError("the configured tokenizer could not verify the conversation") from exc
        if "".join(decoded.split()) != "".join(prompt.split()):
            raise InputError("the tokenizer cannot preserve this conversation's non-whitespace characters")
        return PreparedRequest(
            ids=ids, max_tokens=request.max_tokens, budget=min(request.max_tokens, remaining),
            temperature=1.0 if request.temperature is None else request.temperature,
            top_p=1.0 if request.top_p is None else request.top_p,
            top_k=0 if request.top_k is None else request.top_k,
            stops=list(request.stop_sequences),
        )

    def begin(self, request: PreparedRequest) -> "Generation":
        return Generation(self, request)


class Generation:
    """One forward pass / sampled token per step. No completed-answer replay."""

    def __init__(self, engine: NativeModel, request: PreparedRequest):
        self.engine = engine
        self.request = request
        self.output_ids: list[int] = []  # excludes EOS, which is never rendered
        self.output_tokens = 0  # includes EOS and tokens containing stop strings
        self.raw_stream = ""
        self.stop_filter = StopFilter(request.stops)
        self.finished = False
        self.rng = torch.Generator(device=engine.model.device)
        self.rng.seed()

    def _sample(self) -> int:
        device = self.engine.model.device
        ids = torch.tensor([self.request.ids + self.output_ids], dtype=torch.long, device=device)
        with torch.inference_mode():
            logits = self.engine.model(ids)[0, -1, :].float().clone()
            if logits.numel() != self.engine.model.config.vocab_size or not bool(torch.isfinite(logits).all()):
                raise RuntimeError("model returned invalid logits")
            if self.request.temperature == 0:
                return int(torch.argmax(logits).item())
            # Subtract the maximum before scaling and use float64 so even a
            # subnormal, positive temperature cannot produce +inf/NaN logits.
            logits = (logits.to(torch.float64) - logits.max().to(torch.float64)) / self.request.temperature
            if 0 < self.request.top_k < logits.numel():
                threshold = torch.topk(logits, self.request.top_k).values[-1]
                logits = logits.masked_fill(logits < threshold, float("-inf"))
            if self.request.top_p < 1:
                sorted_logits, indexes = torch.sort(logits, descending=True)
                cumulative = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
                remove = cumulative > self.request.top_p
                remove[1:] = remove[:-1].clone()
                remove[0] = False
                logits.scatter_(0, indexes, sorted_logits.masked_fill(remove, float("-inf")))
            probabilities = torch.softmax(logits, dim=-1)
            return int(torch.multinomial(probabilities, 1, generator=self.rng).item())

    def step(self) -> Step:
        if self.finished:
            raise RuntimeError("generation is already complete")
        token = self._sample()
        self.output_tokens += 1
        eos = token == self.engine.eos_id
        text, stop = "", None
        if not eos:
            self.output_ids.append(token)
            # Decode the accepted prefix and emit only the delta. Decoding the
            # full prefix (instead of tokenizers.DecodeStream) is exact for
            # every tokenizer and avoids decoder-internal panics on repeated
            # tokens; text is never retracted once streamed.
            decoded = self.engine.tokenizer.decode(self.output_ids, skip_special_tokens=True)
            if not decoded.startswith(self.raw_stream):
                raise DecodeError("incremental decoder output is not a prefix of the final decode")
            chunk = decoded[len(self.raw_stream):]
            self.raw_stream = decoded
            text, stop = self.stop_filter.feed(chunk)

        reason = "stop_sequence" if stop is not None else None
        if reason is None and (eos or self.output_tokens >= self.request.budget):
            # Append only a verified prefix remainder; never retract SSE text.
            decoded = self.engine.tokenizer.decode(self.output_ids, skip_special_tokens=True)
            if not decoded.startswith(self.raw_stream):
                raise DecodeError("incremental decoder output is not a prefix of the final decode")
            tail, stop = self.stop_filter.feed(decoded[len(self.raw_stream):])
            text += tail
            if stop is not None:
                reason = "stop_sequence"
            else:
                text += self.stop_filter.finish()
                reason = ("end_turn" if eos else "max_tokens" if self.request.budget == self.request.max_tokens
                          else "model_context_window_exceeded")
        self.finished = reason is not None
        return Step(text=text, done=self.finished, output_tokens=self.output_tokens,
                    stop_reason=reason, stop_sequence=stop)
