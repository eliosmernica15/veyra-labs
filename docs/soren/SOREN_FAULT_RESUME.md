# Soren checkpoint fault-injection / resume (WP32)

**Date:** 2026-12-24

## Tested on CPU (tiny checkpoints, filesystem mirror)

| Scenario (§8.5) | Coverage |
|---|---|
| Interrupted save (partial shard, missing `COMPLETED`) | `verify_checkpoint` refuses; `write_completed_marker` rejects markers listing fewer files than on disk (unexpected-file check added in WP32) |
| Tampered shard after completion | manifest re-hash detects mismatch |
| Upload interruption (simulated with `RecordingRunner`) | `sync_checkpoint` refuses without a valid marker; a failed sync never produces a completed checkpoint |
| Last-known-good recovery | newest checkpoint corrupted → resume from the previous verified checkpoint reproduces deterministic losses |
| Data-loading fault | missing / corrupt / invalid-payload datasets reject before any resume output is written |
| Multi-rank topology mismatch | `load_distributed_checkpoint` refuses world-size/backend mismatch |

## Not testable without GPU/provider hardware

- Kill during a real `hf buckets sync` network upload (Hub-side state).
- Multi-node network drop / rendezvous failure.
- NCCL-specific behaviour.

Those remain covered by design review and by the provider job-status parsing in
`ml/training/job_launcher.py`; they are deliberately not claimed as tested.
