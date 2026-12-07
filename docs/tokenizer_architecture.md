# Tokenizer Artifacts and Integrity

## Current implementation

New tokenizers are trained as BPE models with the full sorted ByteLevel
alphabet, the `</s>`, `<pad>`, and `<unk>` special tokens, ByteLevel
pre-tokenization, and the ByteLevel decoder. The implementation is in
`ml/tokenizer/train_tokenizer.py`.

The default CLI output is a versioned tokenizer-only release:

```powershell
py -3.11 -m ml.tokenizer.train_tokenizer --raw datasets/raw/sample.txt --vocab-size 4096
```

By default, the release is written under
`artifacts/tokenizers/veyra-bpe-<vocab>-tok<library-version>-<corpus-hash-prefix>/`.
The version is content-derived; an existing release is never overwritten.
`--release-version` permits an explicit version identifier, and `--release-root`
changes the artifact root.

An explicit `--output <path>` retains the legacy unmanifested output behavior.
Use it only where a consumer specifically requires that legacy layout; it does
not create an immutable release manifest.

## Validation and manifest

`ml/tokenizer/artifacts.py` validates deterministic IDs, ID range, the required
special-token IDs, and exact round-trip behavior with special-token skipping
disabled. The validation corpus covers empty text, whitespace, tabs/newlines,
punctuation, numbers, URLs, code, combining accents, Unicode, RTL scripts,
emoji, literal special-token spellings, and a longer sample.

Each published release contains `tokenizer.json` and `manifest.json`. Dataset
preparation accepts the JSON artifact path, verifies its release manifest when
present, and records the tokenizer file and manifest SHA-256 values plus release
version in both train and validation datasets. The
manifest records the tokenizer file SHA-256, version, vocabulary size,
algorithm, special-token IDs, normalizer, pre-tokenizer, decoder,
post-processor, `tokenizers` library version, training configuration, validation
result, and creation timestamp. The release's compatibility state is explicitly
`tokenizer_only`; its checkpoint and model-config fingerprints remain null until
a matching model/checkpoint is produced and bound to that release.

`load_tokenizer_release` fails closed if the manifest or artifact is missing,
the release directory/version disagree, the artifact hash or recorded vocabulary
and special-token IDs differ, validation did not pass, or a supplied expected
checkpoint fingerprint differs. The SHA-256 is an integrity fingerprint, not a
cryptographic signature or proof of artifact provenance.

The artifact checksum and reproducibility test apply to newly trained
tokenizers. They do not repair, validate, or replace historical files
automatically.

## Historical artifact status

The checked-in `datasets/processed/tokenizer.json` and
`datasets/processed/tokenizer_veyra004.json` are preserved. A tested sample
decoded with inserted spaces in the first artifact and an extra leading space
in the second. New-tokenizer round-trip tests passing does not make these
historical artifacts compatible or correct.

The historical checkpoint does not contain a verified tokenizer fingerprint
or training-manifest fingerprint. Matching vocabulary sizes are insufficient
proof of compatibility. New checkpoint records carry tokenizer file and
manifest fingerprints when the dataset provides them, and resumed training
compares the recorded identities. Inference verifies available fingerprints;
historical checkpoints with only a recorded tokenizer path are labeled
`path_only_unverified`. A checkpoint with neither a tokenizer path nor
fingerprint is rejected instead of being paired with a default tokenizer.

Do not pair a newly trained tokenizer with existing weights, remap token IDs,
overwrite historical files, or claim exact compatibility. A SHA-256 comparison
proves byte identity with the recorded artifact, not who produced it or whether
its training provenance is truthful.

## Verification

`tests/unit/test_tokenizer_integrity.py` validates supported strings before and
after serialization. `tests/unit/test_tokenizer_artifacts.py` checks manifest
hashes, immutable version paths, failed-validation rejection, default CLI
release generation, script and module entry points, and reproducible tokenizer
JSON generation.

No model was trained as part of this tokenizer-artifact work. A tokenizer-only
release is not a compatible Veyra Prime checkpoint and does not demonstrate
model quality or long-context capability.
