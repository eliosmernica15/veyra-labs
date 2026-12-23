# {{DISPLAY_NAME}} ({{MODEL_ID}})

<!--
Soren model card template.

`scripts/package_soren_release.py` fills every double-brace placeholder from a
verified checkpoint, the release metadata, and a real evaluation report. The
packager refuses to write a card when a placeholder is left unfilled or when a
value is itself a placeholder (for example "<...>", "tbd" or "unknown"). Do not
add claims that are not backed by a measured artifact.
-->

## Model details

| Field | Value |
|---|---|
| Release ID | `{{MODEL_ID}}` |
| Family | `{{FAMILY}}` |
| Architecture | `{{ARCHITECTURE}}` (`{{ARCHITECTURE_VERSION}}`) |
| Parameters (total) | {{PARAMETER_COUNT}} |
| Parameters (active per token) | {{ACTIVE_PARAMETER_COUNT}} |
| Context length | {{CONTEXT_LENGTH}} tokens |
| Weight format | safetensors |
| License | {{LICENSE}} |

## Lineage and provenance

{{LINEAGE}}

- Source commit: `{{SOURCE_COMMIT}}`
- Training run: `{{TRAINING_RUN_ID}}`
- Dataset manifest SHA-256: `{{DATASET_MANIFEST_SHA256}}`
- Tokenizer: `{{TOKENIZER_ID}}` (SHA-256 `{{TOKENIZER_SHA256}}`)

### Teacher provenance

{{TEACHER_PROVENANCE}}

## Training data

{{TRAINING_DATA_SUMMARY}}

## Evaluation

Evaluation report artifact SHA-256: `{{EVALUATION_REPORT_SHA256}}`

### Benchmark suites

{{EVALUATION_TABLE}}

### Safety metrics

{{SAFETY_TABLE}}

### Throughput

{{THROUGHPUT_TABLE}}

## Intended use

{{INTENDED_USE}}

## Limitations

{{LIMITATIONS}}

## Safety notes

{{SAFETY_NOTES}}

## License

Released under {{LICENSE}}. The full license text is included as `LICENSE` in
this release directory.

## Claims policy

This card contains only measured values supplied with the release artifacts.
"Frontier" or "best" claims require release qualification: a passing release
gate on hidden held-out data against predeclared thresholds, with independent
review (see `docs/soren/SOREN_EVALUATION.md` and
`docs/soren/SOREN_RELEASE_LIFECYCLE.md`). This card does not itself establish
frontier or best status; that status lives on the registry release record.
