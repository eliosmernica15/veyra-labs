#!/usr/bin/env python3
"""Curated catalog of candidate licensed corpora for Soren pretraining (WP49).

Every entry below was resolved against the public Hugging Face Hub API
(``GET https://huggingface.co/api/datasets/<id>``, metadata only -- no dataset
bytes were downloaded) on 2026-12-27. The ``revision`` is the exact 40-hex Hub
commit SHA returned by that API, ``license``/``hf_license_tags`` are the card
license values returned there, and the size/example fields are the API's
per-config ``download_size`` / ``dataset_size`` / example counts for the pinned
config. Sizes are notes for planning, not proofs of token counts: ingest
counts tokens with the real tokenizer.

Hard rule: **no entry is license-verified.** ``license_verified`` is ``False``
for every catalog entry and the dataclass refuses ``True``. A Hub ``license``
tag is a claim by the dataset publisher; it is not a rights review. Ingestion
(see ``scripts/ingest_corpus.py``) refuses an unverified entry unless the
operator passes an explicit review confirmation plus a review reference, which
is recorded in the ingest reports hashed into the dataset manifest. Corpus
use still requires owner license sign-off per source
(``docs/soren/SOREN_CORPUS_PLAN.md``) -- this catalog is not that sign-off.

Nothing here grants rights to underlying third-party content merely because a
compilation carries an ODC-By / Apache tag (see the per-entry notes for
FineWeb-Edu / FineMath web text and the mixed-license entries).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

_SHA40_HEX = re.compile(r"[a-f0-9]{40}\Z")
_SHA256_HEX = re.compile(r"[a-f0-9]{64}\Z")
_PLACEHOLDER = re.compile(r"^<.*>$|^(unknown|tbd|todo|none|n/?a)$", re.IGNORECASE)
_DATASET_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._\-]*/[A-Za-z0-9][A-Za-z0-9._\-]*\Z")


@dataclass(frozen=True)
class CorpusSource:
    """One pinned, streamable (or explicitly non-streamable) corpus candidate."""

    key: str
    hf_dataset_id: str
    revision: str
    license: str
    domain: str
    config: str | None = None
    split: str = "train"
    text_fields: tuple[str, ...] = ("text",)
    hf_license_tags: tuple[str, ...] = field(default_factory=tuple)
    # Always False in this catalog. Verification is a separate, evidence-backed
    # owner action outside this module; the field exists so callers must look.
    license_verified: bool = False
    gated: bool = False
    gated_mode: str = "false"
    private: bool = False
    streamable: bool = True
    dataset_size_bytes: int | None = None
    download_size_bytes: int | None = None
    num_examples: int | None = None
    approx_tokens_estimate: int | None = None
    share_alike_risk: bool = False
    copyleft_risk: bool = False
    risk_flags: tuple[str, ...] = field(default_factory=tuple)
    redistribution_notes: str = ""
    training_use_notes: str = ""
    provenance_notes: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key.strip() or _PLACEHOLDER.match(self.key.strip()):
            raise ValueError(f"corpus source key is required, got {self.key!r}")
        if not isinstance(self.hf_dataset_id, str) or not _DATASET_ID.fullmatch(self.hf_dataset_id):
            raise ValueError(f"hf_dataset_id must be '<namespace>/<name>', got {self.hf_dataset_id!r}")
        if not isinstance(self.revision, str) or not _SHA40_HEX.fullmatch(self.revision):
            raise ValueError(f"revision must be the exact 40-hex Hub commit SHA, got {self.revision!r}")
        license_name = str(self.license or "").strip()
        if not license_name or _PLACEHOLDER.match(license_name):
            raise ValueError(f"license is required and must not be a placeholder, got {self.license!r}")
        if self.license_verified is not False:
            raise ValueError(
                "license_verified must be False in the catalog: marking a source verified "
                "requires owner license sign-off recorded outside this code, per source"
            )
        if not str(self.domain or "").strip():
            raise ValueError("domain is required (token_count_by_domain key)")
        for name in ("dataset_size_bytes", "download_size_bytes", "num_examples", "approx_tokens_estimate"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
                raise ValueError(f"{name} must be a non-negative int or None, got {value!r}")
        object.__setattr__(self, "text_fields", tuple(self.text_fields))
        object.__setattr__(self, "hf_license_tags", tuple(self.hf_license_tags))
        object.__setattr__(self, "risk_flags", tuple(self.risk_flags))

    @property
    def hub_url(self) -> str:
        return f"https://huggingface.co/datasets/{self.hf_dataset_id}"

    def manifest_source_uri(self, split: str) -> str:
        """Provenance URI for one ingested shard of this source."""
        config = self.config or "default"
        return f"hf://datasets/{self.hf_dataset_id}@{self.revision}/{config}/{split}.jsonl"

    def license_matrix_record(self, review_ref: str = "") -> dict[str, Any]:
        """Honest license-matrix fragment: provenance, never an 'allowed' claim."""
        return {
            "license": self.license,
            "hf_license_tags": list(self.hf_license_tags),
            "license_verified": False,
            "review_ref": review_ref,
            "review_confirmed_by_operator": bool(review_ref),
            "gated": bool(self.gated),
            "gated_mode": self.gated_mode,
            "private": bool(self.private),
            "share_alike_risk": bool(self.share_alike_risk),
            "copyleft_risk": bool(self.copyleft_risk),
            "risk_flags": list(self.risk_flags),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "hf_dataset_id": self.hf_dataset_id,
            "revision": self.revision,
            "config": self.config,
            "split": self.split,
            "text_fields": list(self.text_fields),
            "hub_url": self.hub_url,
            "license": self.license,
            "hf_license_tags": list(self.hf_license_tags),
            "license_verified": False,
            "domain": self.domain,
            "gated": bool(self.gated),
            "gated_mode": self.gated_mode,
            "private": bool(self.private),
            "streamable": bool(self.streamable),
            "dataset_size_bytes": self.dataset_size_bytes,
            "download_size_bytes": self.download_size_bytes,
            "num_examples": self.num_examples,
            "approx_tokens_estimate": self.approx_tokens_estimate,
            "share_alike_risk": bool(self.share_alike_risk),
            "copyleft_risk": bool(self.copyleft_risk),
            "risk_flags": list(self.risk_flags),
            "redistribution_notes": self.redistribution_notes,
            "training_use_notes": self.training_use_notes,
            "provenance_notes": self.provenance_notes,
        }


CORPUS_SOURCES: tuple[CorpusSource, ...] = (
    CorpusSource(
        key="cosmopedia-web-samples-v2",
        hf_dataset_id="HuggingFaceTB/cosmopedia",
        # Hub API 2026-12-27: sha for HuggingFaceTB/cosmopedia.
        revision="0ae6ec63f91742bd2d1eaef4f02232c55d719385",
        license="Apache-2.0",
        hf_license_tags=("apache-2.0",),
        domain="general_language",
        config="web_samples_v2",
        text_fields=("text",),
        dataset_size_bytes=58711802939,
        download_size_bytes=32658254617,
        num_examples=10345867,
        approx_tokens_estimate=14000000000,
        risk_flags=("synthetic-generated-text", "seed-source-provenance"),
        redistribution_notes=(
            "Hub card license is apache-2.0 for the dataset as published. Apache-2.0 "
            "permits redistribution with attribution/NOTICE handling if the owner "
            "confirms the tag. The texts are synthetic (LLM-generated from seed "
            "material); the tag does not prove anything about every seed source."
        ),
        training_use_notes=(
            "Lowest-friction pilot candidate: stream a capped slice to validate the "
            "pipeline end to end before any larger or riskier source. Token estimate "
            "is a planning estimate (~4 bytes/token), not a measured count."
        ),
        provenance_notes=(
            "Config web_samples_v2 per-config Hub API dataset_info (2026-12-27): "
            "10,345,867 examples, dataset_size 58,711,802,939 bytes."
        ),
    ),
    CorpusSource(
        key="wikipedia-en-20231101",
        hf_dataset_id="wikimedia/wikipedia",
        revision="b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
        license="CC-BY-SA-3.0/GFDL",
        hf_license_tags=("cc-by-sa-3.0", "gfdl"),
        domain="general_language",
        config="20231101.en",
        text_fields=("text",),
        dataset_size_bytes=20200062385,
        download_size_bytes=11630929031,
        num_examples=6407814,
        approx_tokens_estimate=5000000000,
        share_alike_risk=True,
        copyleft_risk=True,
        risk_flags=(
            "share-alike",
            "gfdl-copyleft",
            "per-article-attribution",
            "sharealike-on-redistributed-shards",
        ),
        redistribution_notes=(
            "SHARE-ALIKE RISK: Hub card lists cc-by-sa-3.0 and gfdl. Redistributing "
            "verbatim or adapted text shards implicates attribution and share-alike "
            "for those shards; GFDL adds its own copyleft terms. Whether trained "
            "model weights are 'derivative works' is legally unsettled -- this "
            "catalog takes no position and is not legal advice. Do not redistribute "
            "Wikipedia-derived shards (even privately hosted for training) without "
            "owner sign-off that addresses CC-BY-SA/GFDL compliance."
        ),
        training_use_notes=(
            "High-quality encyclopedic English prose, but the share-alike/GFDL "
            "exposure is exactly why it is not the default pilot. If used, keep its "
            "shards and manifest provenance separate from permissive corpora so "
            "obligations stay traceable per source."
        ),
        provenance_notes=(
            "Config 20231101.en per-config Hub API dataset_info (2026-12-27): "
            "6,407,814 train examples, dataset_size 20,200,062,385 bytes, fields "
            "id/url/title/text. Token estimate is a rough planning estimate only."
        ),
    ),
    CorpusSource(
        key="finemath-4plus",
        hf_dataset_id="HuggingFaceTB/finemath",
        revision="e92b25a616738fe95dc186b64dfb19f9c8525594",
        license="ODC-By-1.0",
        hf_license_tags=("odc-by",),
        domain="mathematics",
        config="finemath-4plus",
        text_fields=("text",),
        dataset_size_bytes=39101488149,
        download_size_bytes=18365184633,
        num_examples=6699493,
        risk_flags=("web-scrape-provenance", "underlying-content-rights-unverified"),
        redistribution_notes=(
            "Hub card license is odc-by (Open Data Commons Attribution) for the "
            "database compilation. ODC-By attribution is required on "
            "redistribution. Honest caveat: the underlying texts are maths/education "
            "pages scraped from Common Crawl; a database license tag does not "
            "license each underlying page, whose rights the Soren owner has not "
            "verified. Prefer streaming a capped slice over mirroring the full "
            "config until sign-off covers this point."
        ),
        training_use_notes=(
            "4+ is the higher-quality (classifier score >= 4) subset of FineMath; "
            "the 3+ config advertises 34B tokens in the dataset description, but "
            "the 4+ token count was not stated in the API payload fetched, so no "
            "token estimate is claimed here -- ingest counts with the tokenizer."
        ),
        provenance_notes=(
            "Config finemath-4plus per-config Hub API dataset_info (2026-12-27): "
            "6,699,493 train examples, dataset_size 39,101,488,149 bytes, "
            "fields include text/token_count/language_score."
        ),
    ),
    CorpusSource(
        key="smollm-cosmopedia-v2",
        hf_dataset_id="HuggingFaceTB/smollm-corpus",
        revision="3ba9d605774198c5868892d7a8deda78031a781f",
        license="ODC-By-1.0",
        hf_license_tags=("odc-by",),
        domain="general_language",
        config="cosmopedia-v2",
        text_fields=("text",),
        dataset_size_bytes=212503640747,
        download_size_bytes=122361137711,
        num_examples=39134000,
        risk_flags=("synthetic-generated-text", "seed-source-provenance"),
        redistribution_notes=(
            "Hub card license is odc-by for the SmolLM-Corpus repo; attribution "
            "required on redistribution. Texts are synthetic (Cosmopedia v2, "
            "generated educational text); seed provenance is the publisher's "
            "claim, unverified by Soren. Note the sibling python-edu config in "
            "the same repo carries no text field in its API features "
            "(blob_id/repo_name/path only), so it is deliberately not cataloged "
            "as a text source."
        ),
        training_use_notes=(
            "Designed for small-LM pretraining (SmolLM); a capped streaming slice "
            "is a plausible general-English component after sign-off. Full config "
            "is ~212 GB of text -- ingest is capped per run by --max-bytes."
        ),
        provenance_notes=(
            "Config cosmopedia-v2 per-config Hub API dataset_info (2026-12-27): "
            "39,134,000 train examples, dataset_size 212,503,640,747 bytes."
        ),
    ),
    CorpusSource(
        key="smollm-fineweb-edu-dedup",
        hf_dataset_id="HuggingFaceTB/smollm-corpus",
        revision="3ba9d605774198c5868892d7a8deda78031a781f",
        license="ODC-By-1.0",
        hf_license_tags=("odc-by",),
        domain="general_language",
        config="fineweb-edu-dedup",
        text_fields=("text",),
        dataset_size_bytes=957570164451,
        download_size_bytes=550069279849,
        num_examples=190168005,
        risk_flags=("web-scrape-provenance", "underlying-content-rights-unverified"),
        redistribution_notes=(
            "Hub card license is odc-by for the compilation; attribution required. "
            "Caveat as for finemath: underlying pages are web scrapes whose "
            "individual rights are unverified by Soren. The standalone "
            "HuggingFaceTB/fineweb and HuggingFaceTB/fineweb-edu repos returned "
            "HTTP 401 to the unauthenticated metadata API on 2026-12-27 and are "
            "therefore NOT cataloged; this entry resolves via smollm-corpus."
        ),
        training_use_notes=(
            "Very large (190M documents). Only a stream-capped slice is ever "
            "ingested per run; full mirroring is a storage decision for the owner, "
            "not a default."
        ),
        provenance_notes=(
            "Config fineweb-edu-dedup per-config Hub API dataset_info "
            "(2026-12-27): 190,168,005 train examples, dataset_size "
            "957,570,164,451 bytes, fields text/id/metadata(url...)."
        ),
    ),
    CorpusSource(
        key="cosmopedia-openstax-khanacademy-pilot",
        hf_dataset_id="HuggingFaceTB/cosmopedia",
        revision="0ae6ec63f91742bd2d1eaef4f02232c55d719385",
        license="Apache-2.0",
        hf_license_tags=("apache-2.0",),
        domain="general_language",
        config="openstax",
        text_fields=("text",),
        dataset_size_bytes=667837450,
        download_size_bytes=346992522,
        num_examples=126332,
        risk_flags=("synthetic-generated-text", "seed-source-provenance"),
        redistribution_notes=(
            "Same Apache-2.0 Hub tag and same pinned revision as "
            "cosmopedia-web-samples-v2; this entry pins the small openstax config "
            "as the cheapest end-to-end pilot (khanacademy config in the same "
            "repo is smaller still: 24,123 examples / 108,591,354 bytes)."
        ),
        training_use_notes=(
            "Pilot only: validates streaming, filtering, dedup, manifest and "
            "upload plumbing without betting the corpus plan on any risky source."
        ),
        provenance_notes=(
            "Config openstax per-config Hub API dataset_info (2026-12-27): "
            "126,332 train examples, dataset_size 667,837,450 bytes."
        ),
    ),
    CorpusSource(
        key="starcoderdata-python",
        hf_dataset_id="bigcode/starcoderdata",
        revision="9fc30b578cedaec69e47302df72cf00feed7c8c4",
        license="other (per-file original licenses)",
        hf_license_tags=("other",),
        domain="code",
        config="python",
        text_fields=("content",),
        gated=True,
        gated_mode="auto",
        dataset_size_bytes=None,
        download_size_bytes=None,
        num_examples=None,
        copyleft_risk=True,
        risk_flags=(
            "gated-auto",
            "mixed-per-file-licenses",
            "copyleft-included-possible",
            "removal-requests-sync-required",
            "per-file-attribution",
            "text-field-unverified",
        ),
        redistribution_notes=(
            "RISKY / GATED: Hub API reports gated='auto' and license 'other'. The "
            "repo's terms require each file's original license to be honored, "
            "including copyleft licenses that may be present per-file, plus "
            "acceptance of the gated terms by the account holder and keeping up "
            "with removal-request updates. There is no single license to verify; "
            "a permissive-only per-file filter would be a separate work package. "
            "Not recommended until that filter exists. The datasets-server "
            "metadata endpoint returned HTTP 401 without a token on 2026-12-27, "
            "so even the 'content' text field is expected-but-unverified here."
        ),
        training_use_notes=(
            "Code capability is real value, but ingest must not treat the repo "
            "license tag as permission for every file. Until per-file license "
            "filtering lands, treat this entry as documentation only; the "
            "pipeline's gated handling (env HF_TOKEN, no token argument) will "
            "still refuse or fail cleanly without an accepted agreement."
        ),
        provenance_notes=(
            "Hub API (2026-12-27): sha 9fc30b57..., gated auto, 865 sibling "
            "files, whole-repo usedStorage 310,802,033,041 bytes; per-config "
            "sizes are not in the unauthenticated API payload (cardData has no "
            "dataset_info for this repo)."
        ),
    ),
    CorpusSource(
        key="pile",
        hf_dataset_id="EleutherAI/pile",
        revision="148e1d5e8349977c76f673190424a2faf6980a1d",
        license="other (mixed constituent licenses)",
        hf_license_tags=("other",),
        domain="general_language",
        config=None,
        text_fields=(),
        streamable=False,
        dataset_size_bytes=None,
        download_size_bytes=None,
        num_examples=None,
        copyleft_risk=True,
        risk_flags=(
            "mixed-licenses",
            "not-streamable-via-load-dataset",
            "script-only-hub-repo",
            "constituent-rights-unverified",
        ),
        redistribution_notes=(
            "RISKY / NOT STREAMABLE: Hub API lists license 'other' for 22 pooled "
            "constituent datasets with differing terms; constituent rights are "
            "unverified here. The pinned Hub repo contains only README.md + "
            "pile.py (a legacy dataset script, unsupported by current "
            "`datasets` loaders), so `load_dataset(..., streaming=True)` cannot "
            "ingest it from this revision; data lives at external URLs the owner "
            "would have to vet individually."
        ),
        training_use_notes=(
            "Documented for completeness because The Pile is a common reference "
            "corpus. Do not plan ingestion around it; any future use needs "
            "per-constituent license review and a non-script data path."
        ),
        provenance_notes=(
            "Hub API (2026-12-27): sha 148e1d5e..., private=false, gated=false, "
            "siblings .gitattributes/README.md/pile.py only; description cites "
            "~825 GiB across constituents (external hosting, not this repo)."
        ),
    ),
    CorpusSource(
        key="gsm8k-main",
        hf_dataset_id="openai/gsm8k",
        revision="740312add88f781978c0658806c59bc2815b9866",
        license="MIT",
        hf_license_tags=("mit",),
        domain="mathematics",
        config="main",
        text_fields=("question", "answer"),
        dataset_size_bytes=4676934,
        download_size_bytes=2725633,
        num_examples=8792,
        approx_tokens_estimate=300000,
        risk_flags=("benchmark-contamination-risk", "too-small-for-pretraining"),
        redistribution_notes=(
            "Hub card license is mit -- the cleanest tag in this catalog -- but "
            "license cleanliness is not the issue: GSM8K is a grade-school maths "
            "benchmark. Training on it contaminates that evaluation. Keep it out "
            "of pretraining corpora; use only as held-out eval material under "
            "the split policy in docs/soren/SOREN_DATA.md."
        ),
        training_use_notes=(
            "Cataloged to make the negative decision explicit and machine-visible "
            "(8792 examples across splits, ~0.3M token planning estimate). It "
            "proves nothing about pretraining scale and must not be counted "
            "toward a token budget."
        ),
        provenance_notes=(
            "Config main per-config Hub API dataset_info (2026-12-27): 8,792 "
            "examples across splits, fields question/answer (ingest would join "
            "them); dataset_size 4,676,934 bytes."
        ),
    ),
)

_SOURCES_BY_KEY: dict[str, CorpusSource] = {source.key: source for source in CORPUS_SOURCES}
if len(_SOURCES_BY_KEY) != len(CORPUS_SOURCES):
    raise RuntimeError("duplicate corpus source key in catalog")


def get_source(key: str) -> CorpusSource:
    """Return the catalog entry for ``key`` or raise with the available keys."""
    try:
        return _SOURCES_BY_KEY[str(key)]
    except KeyError:
        available = ", ".join(sorted(_SOURCES_BY_KEY))
        raise KeyError(f"unknown corpus source {key!r}; available: {available}") from None


def catalog_records() -> list[dict[str, Any]]:
    """JSON-serializable catalog records (every record unverified)."""
    return [source.to_dict() for source in CORPUS_SOURCES]


def source_sha256_ok(value: Any) -> bool:
    return isinstance(value, str) and bool(_SHA256_HEX.fullmatch(value))


__all__ = [
    "CORPUS_SOURCES",
    "CorpusSource",
    "catalog_records",
    "get_source",
    "source_sha256_ok",
]
