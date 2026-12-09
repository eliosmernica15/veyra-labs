# Veyra Multimodal Intelligence (`ml/multimodal/encoders.py`)

Veyra Phase 9 implements modular, PyTorch-native multimodal encoders and cross-modal adapters projecting into `Veyra005ForCausalLM`'s `llm_embed_dim` token space, accompanied by honest, deterministic capability tests (`evaluate_multimodal_subsystems`).

## 1. Veyra Vision (`VeyraVisionEncoder`)

- **Architecture**: `Conv2d` non-overlapping patch stem (`patch_size=8`) + learnable `[CLS]` and 2D positional embeddings + Pre-Norm Transformer Encoder + `RMSNorm` + 2-layer `SiLU` cross-modal MLP projector (`mm_projector`).
- **Output**: Visual token sequence `(B, N_patches + 1, llm_embed_dim)` ready for prefix concatenation with text embeddings in `Veyra005ForCausalLM`, plus `cls_pooled` global image representation.

## 2. Veyra Voice (`VeyraVoiceEncoder`)

- **Architecture**: Differentiable `torch.stft` Hann-windowed power spectrogram projected onto a normalized filterbank (`compute_log_mel`), followed by 4x strided `Conv1d` + `GELU` subsampling, Pre-Norm Transformer speech encoder, `RMSNorm`, and linear LLM audio token adapter.
- **Real-Time Turn-Taking VAD (`detect_voice_activity`)**: Frame-level RMS energy Voice Activity Detection distinguishing active speech (`turn_state="speaking"`) from background silence (`turn_state="silence"`).

## 3. Veyra Motion & Spatial 3D Intelligence (`VeyraSpatialMotionEncoder`)

- **3D Point-Cloud Encoder**: Translation-centered `SiLU` + `RMSNorm` PointNet-style MLP with symmetric max-pooling across unordered 3D points `(B, N, 3)` — verified bit-exact / `1e-5` **permutation-invariant** under random point reorderings (`test_multimodal_vision_voice_and_spatial_encoders`).
- **6-DoF Trajectory Encoder & Physical Safety Verifier (`verify_trajectory_kinematics`)**: GRU kinematic sequence encoder fused with 3D scene geometry, paired with an independent deterministic safety checker enforcing 3D workspace bounds (`[-10m, +10m]`) and maximum linear velocity limits (`5.0 m/s`).

> **Scope Honesty Note**: These modules provide real, trainable PyTorch multimodal encoders, projections, VAD, and kinematic verifiers verified on local CPU. Large-scale image/speech/robotics pretraining weights require multi-GPU corpora and are documented transparently rather than simulated.
