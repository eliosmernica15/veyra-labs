# Inference — Veyra Labs

## Overview
Inference loads a real checkpoint (`checkpoints/*.pt`) using `ml/training/checkpoint.load_checkpoint()`, then runs autoregressive generation.

## Commands
```bash
python ml/inference/generate.py --checkpoint checkpoints/checkpoint_final.pt --tokenizer datasets/processed/tokenizer.json --prompt "The quick brown fox" --max-new-tokens 20 --temperature 1.0
```

## Key points
- Generation loads actual model weights.
- Temperature, top-k, and top-p sampling are implemented.
- If using an untrained or randomly initialized checkpoint, output will be random tokens — clearly labeled by the model version/step in the response.
- The currently available checkpoint family is the vocab-155 legacy baseline, not the larger Veyra-004 checkpoint referenced by older reports.
- Its paired legacy tokenizer does not reconstruct ordinary spacing correctly. Keep it unchanged for legacy weight compatibility; `tokenizer_v2.json` belongs only with weights trained against that tokenizer.
- API readiness means the checkpoint can be loaded and inference can run, not that response quality is validated. The current API identifies this explicitly as experimental.
- For measured evaluation, use a distinct dataset whose split is `val` or `test`, whose manifest differs from the checkpoint's training manifest, and whose document hashes do not overlap training. The five-sample smoke dataset is not suitable.
