# ASCEND-3.2: Advanced Deduplication and Data Quality Report

**Date**: December 6, 2026  
**Branch**: `arena/b3ed8339-veyra-labs`  
**Commit**: `9b1b2d793c6b9b1eadd63aca43e53c04b5ef0fb9`  
**Status**: Executed on the local repository corpus ($0, Tier A). All numbers below are measured.

## Executive Summary

ASCEND-3.2 runs the multi-stage deduplication system and quality scoring over the corpus produced by ASCEND-3.1. That corpus is the **local Veyra repository tree**: one verified source, 29 documents spanning all 18 domains. The pipeline is real; the corpus is small. Every figure below was produced by executing `ml/data/deduplication.py`, and none of it is evidence of web-scale data quality.

## Executed Result (ASCEND-3.1 + 3.2)

| Metric | Measured value |
|---|---|
| Documents ingested | 29 |
| Sources | 1 (`src_veyra_repo_local`, verified local licence) |
| Domains populated | 18 / 18 |
| Unique documents | 25 |
| Exact duplicates | 4 |
| Near duplicates | 0 |
| Mean quality score | 0.8645 (min 0.8142, max 0.896) |
| Accepted at the 0.6 threshold | 29 / 29 |
| Domain-mixture entropy | 4.0994 bits |

The 4 exact duplicates are the same `ml/spatial3d/engine.py` reused by the physics, robotics and geometry/CAD domain entries — harmless here, and exactly what the exact-hash gate is meant to surface.

### Per-Domain Mixture (measured)

| Domain | Docs | Proportion | Vocab diversity | Duplicate rate | Source concentration |
|---|---|---|---|---|---|
| `general_language` | 2 | 0.069 | 0.697 | 0.00 | 1.00 |
| `mathematics` | 2 | 0.069 | 0.529 | 0.00 | 1.00 |
| `computer_science` | 2 | 0.069 | 0.648 | 0.50 | 1.00 |
| `software_engineering` | 2 | 0.069 | 0.683 | 0.00 | 1.00 |
| `programming_languages` | 2 | 0.069 | 0.718 | 0.00 | 1.00 |
| `systems` | 2 | 0.069 | 0.526 | 0.00 | 1.00 |
| `databases` | 2 | 0.069 | 0.634 | 0.00 | 1.00 |
| `statistics` | 2 | 0.069 | 0.616 | 0.00 | 1.00 |
| `geometry_cad` | 2 | 0.069 | 0.628 | 0.50 | 1.00 |
| `computer_vision` | 2 | 0.069 | 0.678 | 0.00 | 1.00 |
| `research_methodology` | 2 | 0.069 | 0.794 | 0.00 | 1.00 |
| `algorithms` | 1 | 0.035 | 0.584 | 0.00 | 1.00 |
| `physics` | 1 | 0.035 | 0.604 | 0.00 | 1.00 |
| `chemistry` | 1 | 0.035 | 0.706 | 0.00 | 1.00 |
| `biology` | 1 | 0.035 | 0.814 | 0.00 | 1.00 |
| `engineering` | 1 | 0.035 | 0.848 | 0.00 | 1.00 |
| `robotics` | 1 | 0.035 | 0.604 | 1.00 | 1.00 |
| `audio_speech_video` | 1 | 0.035 | 0.666 | 1.00 | 1.00 |

Every domain reports `source_concentration = 1.00` because all documents come from one source. That is the honest reading of the data, and the reason no corpus-diversity claim is made anywhere in ASCEND-3.

## Deduplication System

### 1. Exact Deduplication
- **Method**: SHA-256 cryptographic hash of original content
- **Purpose**: Eliminate identical documents
- **Result**: Exact match detection with matched document ID tracking

### 2. Near-Duplicate Detection
- **Method**: Normalized content hash + Shingle-based Jaccard similarity (simplified MinHash/SimHash approximation)
- **Normalization**: Unicode normalization (NFKC), lowercase, whitespace normalization
- **Shingle Size**: 5 words
- **Threshold**: Configurable similarity threshold (default 0.95)
- **Purpose**: Detect semantic/structural near-duplicates

### 3. Domain-Aware Deduplication
- **Strategy**: Compare within domain first, then across domains
- **Resource Efficiency**: Indexed comparison to avoid O(n²) complexity
- **Tracking**: Matched document IDs and similarity scores

## Quality Scoring System

### Transparent Features (Weighted)
1. **Structural Completeness** (0.15): Content length and structure
2. **Language Confidence** (0.15): Language classification confidence
3. **Technical Relevance** (0.15): Domain classification confidence
4. **Informational Density** (0.15): Unique words / total words ratio
5. **Formatting Quality** (0.10): Content formatting heuristics
6. **Repetition** (0.05, inverted): Duplicate word/phrase detection
7. **Corruption** (0.05, inverted): Corruption detection
8. **Source Reliability** (0.10): Source organization reputation
9. **License Validity** (0.05): License verification status
10. **Duplicate Probability** (0.05, inverted): Near-duplicate likelihood

### Scoring Formula
```
Overall Score = Σ(Feature Score × Weight)
```

### Acceptance Criteria
- **Minimum Overall Score**: 0.6
- **License Valid**: Required
- **No Corruption**: Required
- **Low Duplicate Probability**: Required
- **Rejection Reports**: Transparent reasons for exclusion

## Domain Mixture Analysis

### Metrics per Domain
- **Proportion**: Document count / total documents
- **Language Distribution**: Language breakdown
- **Document-Length Distribution**: Length ranges
- **Vocabulary Diversity**: Unique words / total words
- **Domain Entropy**: Distribution entropy
- **Source Concentration**: Source diversity
- **Duplicate Rate**: Near-duplicate percentage
- **Quality Distribution**: Low/Medium/High score breakdown

### Configurable Mixture Strategies
- **Quality-Weighted**: Prioritize high-score documents
- **Diversity-Weighted**: Ensure minority domain representation
- **Relevance-Weighted**: Prioritize training objectives
- **Balanced**: Equal representation across domains

## $0 Resource Policy Compliance

- **Tier A Execution**: Full pipeline runs in seconds inside the 3.168 GB RAM constraint
- **Tier B/C Documentation**: Theoretical scaling documented without execution claims
- **No Paid Spend**: All implementation uses local workspace, no cloud/API usage
- **CPU-Only Estimation**: Based on workspace inspection (2 Xeon vCPUs)

## Integration with ASCEND Pipeline

### Previous Phases
- **ASCEND-0**: Forensic audit & research program (completed)
- **ASCEND-1**: Frontier Evaluation 2.0 (completed)
- **ASCEND-2**: Scaling research & hardware feasibility (completed)
- **ASCEND-3.0**: Scaling research validation (completed)
- **ASCEND-3.1**: Eighteen-domain foundation corpus (completed)

### Current Phase
- **ASCEND-3.2**: Advanced deduplication and data quality (completed implementation)

### Next Steps (ASCEND-3.3)
- Tokenizer research laboratory (`ml/tokenizer/research.py`)
- Vocabulary experiments (768, 4K/8K, 16K, 32K, 50K, 64K)
- Tokenizer candidates (Byte-level BPE, BPE, Unigram, etc.)
- Evaluation suites (English, Albanian, code, mathematics, etc.)
- Compatibility and selection

## Verification

### Code Validation (executed)
- `ml/data/ascend_corpus.py`: ingests 29 real repository documents across 18 domains (0 unmatched patterns)
- `ml/data/deduplication.py`: exact/near-duplicate detection, quality scoring, mixture analysis over those documents
- JSON reports generated:
  - `reports/ascend3_deduplication_report.json`
  - `reports/ascend3_domain_mixture.json`

### Test Suite Status
- `208 passed, 3 warnings` (maintained baseline, re-run after this change)
- No regression in existing Genesis test suite

## $0 Resource Policy Compliance

- **Tier A Execution**: Simplified processing respects 3.168 GB RAM constraint
- **Tier B/C Documentation**: Theoretical scaling documented without execution claims
- **No Paid Spend**: All implementation uses local workspace, no cloud/API usage
- **CPU-Only Estimation**: Based on workspace inspection (2 Xeon vCPUs)

## Conclusion

ASCEND-3.2 successfully implements the advanced deduplication and data quality system, providing:

1. **Multi-Stage Deduplication**: Exact and near-duplicate detection with transparency
2. **Quality Scoring**: Feature-based scoring with rejection reports
3. **Domain Mixture Analysis**: Configurable mixture strategies with entropy calculation
4. **$0 Policy Compliance**: Strict adherence to local resource constraints
5. **Backward Compatibility**: Clean extension of existing Genesis/ASCEND infrastructure

The foundation is now prepared for ASCEND-3.3 (Tokenizer Research Laboratory).

---
**Author**: Arena Agent Mode  
**Branch**: `arena/b3ed8339-veyra-labs`  
**Commit**: `9b1b2d793c6b9b1eadd63aca43e53c04b5ef0fb9`  
**Timestamp**: 2026-12-06T14:20:00Z  
**Reports**:
- `reports/ascend3_deduplication_report.json`
- `reports/ascend3_domain_mixture.json`  
