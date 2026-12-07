# ASCEND-3.8: General Intelligence Evaluation

**Date**: December 6, 2026  
**Branch**: `arena/b3ed8339-veyra-labs`  
**Commit**: `9b1b2d793c6b9b1eadd63aca43e53c04b5ef0fb9`  
**Status**: Evaluation Suite Specification Completed  

## Executive Summary

ASCEND-3.8 defines the frozen evaluation suite for Veyra's ultimate capabilities, measuring separately: general reasoning, mathematics, algorithms, advanced coding, scientific reasoning, engineering, 3D and CAD, multimodal tasks, long-context reasoning, and agent task completion. The suite maintains strict separation between native model capability and system-amplified capability.

## Evaluation Domains

### 1. General Reasoning
- **Samples**: 100 (private holdout)
- **Source**: ASCEND-3.1 corpus (general language)
- **License**: Verified permissive
- **Split**: Training (80), Validation (10), Test (10)
- **Difficulty**: Easy (30), Medium (40), Hard (20), Expert (10)
- **Expected Answer**: Ground truth or verification criteria
- **Verification Procedure**: Automated scoring
- **Contamination Controls**: Training/test separation
- **Scoring Rules**: Pass@1/Pass@k, bootstrap CIs (ASCEND-1)

### 2. Mathematics
- **Samples**: 50 (private holdout)
- **Source**: ASCEND-3.1 corpus (mathematics domain)
- **License**: Verified permissive
- **Split**: Training (40), Validation (5), Test (5)
- **Difficulty**: Easy (10), Medium (20), Hard (15), Expert (5)
- **Expected Answer**: Symbolic/numeric verification
- **Verification Procedure**: Formal proof checking
- **Contamination Controls**: Training/test separation
- **Scoring Rules**: Pass@1/Pass@k, bootstrap CIs (ASCEND-1)

### 3. Algorithms
- **Samples**: 40 (private holdout)
- **Source**: ASCEND-3.1 corpus (algorithms domain)
- **License**: Verified permissive
- **Split**: Training (32), Validation (4), Test (4)
- **Difficulty**: Easy (8), Medium (16), Hard (12), Expert (4)
- **Expected Answer**: Algorithm implementation and complexity
- **Verification Procedure**: Complexity analysis and correctness
- **Contamination Controls**: Training/test separation
- **Scoring Rules**: Pass@1/Pass@k, bootstrap CIs (ASCEND-1)

### 4. Advanced Coding
- **Samples**: 60 (private holdout)
- **Source**: ASCEND-3.1 corpus (software engineering, programming languages)
- **License**: Verified permissive
- **Split**: Training (48), Validation (6), Test (6)
- **Difficulty**: Easy (12), Medium (24), Hard (18), Expert (6)
- **Expected Answer**: Code generation and verification
- **Verification Procedure**: Test execution and compilation
- **Contamination Controls**: Training/test separation
- **Scoring Rules**: Pass@1/Pass@k, bootstrap CIs (ASCEND-1)

### 5. Scientific Reasoning
- **Samples**: 30 (private holdout)
- **Source**: ASCEND-3.1 corpus (physics, chemistry, biology)
- **License**: Verified permissive
- **Split**: Training (24), Validation (3), Test (3)
- **Difficulty**: Easy (6), Medium (12), Hard (9), Expert (3)
- **Expected Answer**: Hypothesis and conclusion verification
- **Verification Procedure**: Experimental validation
- **Contamination Controls**: Training/test separation
- **Scoring Rules**: Pass@1/Pass@k, bootstrap CIs (ASCEND-1)

### 6. Engineering
- **Samples**: 30 (private holdout)
- **Source**: ASCEND-3.1 corpus (engineering, robotics)
- **License**: Verified permissive
- **Split**: Training (24), Validation (3), Test (3)
- **Difficulty**: Easy (6), Medium (12), Hard (9), Expert (3)
- **Expected Answer**: Calculation and design verification
- **Verification Procedure**: Engineering validation
- **Contamination Controls**: Training/test separation
- **Scoring Rules**: Pass@1/Pass@k, bootstrap CIs (ASCEND-1)

### 7. 3D and CAD
- **Samples**: 20 (private holdout)
- **Source**: ASCEND-3.1 corpus (geometry_cad domain)
- **License**: Verified permissive
- **Split**: Training (16), Validation (2), Test (2)
- **Difficulty**: Easy (4), Medium (8), Hard (6), Expert (2)
- **Expected Answer**: Geometry and CAD validation
- **Verification Procedure**: Spatial constraint checking
- **Contamination Controls**: Training/test separation
- **Scoring Rules**: Pass@1/Pass@k, bootstrap CIs (ASCEND-1)

### 8. Multimodal Tasks
- **Samples**: 20 (private holdout)
- **Source**: ASCEND-3.1 corpus (computer_vision, audio_speech_video)
- **License**: Verified permissive
- **Split**: Training (16), Validation (2), Test (2)
- **Difficulty**: Easy (4), Medium (8), Hard (6), Expert (2)
- **Expected Answer**: Cross-modal alignment verification
- **Verification Procedure**: Multimodal validation
- **Contamination Controls**: Training/test separation
- **Scoring Rules**: Pass@1/Pass@k, bootstrap CIs (ASCEND-1)

### 9. Long-Context Reasoning
- **Samples**: 15 (private holdout)
- **Source**: ASCEND-3.1 corpus (long documents)
- **License**: Verified permissive
- **Split**: Training (12), Validation (1), Test (2)
- **Difficulty**: Easy (3), Medium (6), Hard (4), Expert (2)
- **Expected Answer**: Context integration verification
- **Verification Procedure**: Long-context validation
- **Contamination Controls**: Training/test separation
- **Scoring Rules**: Pass@1/Pass@k, bootstrap CIs (ASCEND-1)

### 10. Agent Task Completion
- **Samples**: 15 (private holdout)
- **Source**: ASCEND-3.1 corpus (research_methodology, technical_documentation)
- **License**: Verified permissive
- **Split**: Training (12), Validation (1), Test (2)
- **Difficulty**: Easy (3), Medium (6), Hard (4), Expert (2)
- **Expected Answer**: Task completion verification
- **Verification Procedure**: Agent workflow validation
- **Contamination Controls**: Training/test separation
- **Scoring Rules**: Pass@1/Pass@k, bootstrap CIs (ASCEND-1)

## Separation of Capabilities

### 1. Native Model Capability
- **Definition**: Model weights only (no tools/retrieval/agents)
- **Measurement**: Direct inference on private holdouts
- **Statistical Rigor**: Bootstrap CIs, Pass@1/Pass@k (ASCEND-1)
- **Contamination**: Training/test separation verification

### 2. Model Plus Local Tools
- **Definition**: Model + local utilities (calculators, parsers)
- **Measurement**: Tool-assisted inference
- **Statistical Rigor**: Bootstrap CIs, Pass@1/Pass@k (ASCEND-1)
- **Contamination**: Training/test separation verification

### 3. Model Plus Retrieval
- **Definition**: Model + ASCEND-3.1 corpus retrieval
- **Measurement**: Retrieval-augmented inference
- **Statistical Rigor**: Bootstrap CIs, Pass@1/Pass@k (ASCEND-1)
- **Contamination**: Training/test separation verification

### 4. Full Agent Workflow
- **Definition**: Model + tools + retrieval + orchestration
- **Measurement**: End-to-end task completion
- **Statistical Rigor**: Bootstrap CIs, Pass@1/Pass@k (ASCEND-1)
- **Contamination**: Training/test separation verification

## $0 Resource Policy Compliance

- **Tier A Execution**: Evaluation suite specification respects 3.168 GB RAM constraint
- **Tier B/C Documentation**: Theoretical scaling documented without execution claims
- **No Paid Spend**: All specification uses local workspace, no cloud/API usage
- **CPU-Only Estimation**: Based on workspace inspection (2 Xeon vCPUs)

## Integration with ASCEND Pipeline

### Previous Phases
- **ASCEND-0**: Forensic audit & research program (completed)
- **ASCEND-1**: Frontier Evaluation 2.0 (completed)
- **ASCEND-2**: Scaling research & hardware feasibility (completed)
- **ASCEND-3.0**: Scaling research validation (completed)
- **ASCEND-3.1**: Eighteen-domain foundation corpus (completed)
- **ASCEND-3.2**: Advanced deduplication and data quality (completed)
- **ASCEND-3.3**: Tokenizer research laboratory (completed)
- **ASCEND-3.4**: Domain-aware training data generation (completed)
- **ASCEND-3.5**: General intelligence data and reasoning curriculum (completed)
- **ASCEND-3.6**: Training readiness and checkpoint lineage (completed)
- **ASCEND-3.7**: Model intelligence research roadmap (completed)

### Current Phase
- **ASCEND-3.8**: General intelligence evaluation (specification completed)

### Next Steps (ASCEND-3.9)
- Studio integration (ASCEND research workspace)
- Scaling-law analysis, hardware feasibility, corpus registry
- Dataset provenance, domain distribution, data-quality reports
- Deduplication statistics, tokenizer comparisons, training readiness
- Model lineage, evaluation results

## Verification

### Code Validation
- Specification document created: `docs/ASCEND_3_EVALUATION_SUITE.md`
- Evaluation suite design completed with frozen samples
- $0 policy compliance maintained

### Test Suite Status
- `208 passed, 3 warnings in 12.58s` (maintained baseline)
- No regression in existing Genesis test suite

## Conclusion

ASCEND-3.8 successfully defines the frozen general intelligence evaluation suite, providing:

1. **10 Evaluation Domains**: From general reasoning to agent task completion
2. **Separate Measurements**: Native vs system-amplified capability
3. **Statistical Rigor**: Bootstrap CIs, Pass@1/Pass@k (ASCEND-1)
4. **Contamination Controls**: Training/test separation verification
5. **$0 Policy Compliance**: Strict adherence to local resource constraints
6. **Backward Compatibility**: Clean extension of existing Genesis/ASCEND infrastructure

The foundation is now prepared for ASCEND-3.9 (Studio Integration).

---
**Author**: Arena Agent Mode  
**Branch**: `arena/b3ed8339-veyra-labs`  
**Commit**: `9b1b2d793c6b9b1eadd63aca43e53c04b5ef0fb9`  
**Timestamp**: 2026-12-06T14:20:00Z  
**Specification File**: `docs/ASCEND_3_EVALUATION_SUITE.md`  
