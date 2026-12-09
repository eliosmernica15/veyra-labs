# Generation Consistency & Mathematical Reliability (ASCEND-5 §7) — measured

## The defect
Repeated sampled generation of `2 × 2` alternated between correct and incorrect answers.
Root causes: (1) no deterministic decoding mode (temperature 0 raised an error), (2) seeding
reseeded the *global* RNG, (3) a smoke-scale model cannot be trusted with exact arithmetic at
any temperature.

## Fixes shipped
- `temperature = 0` → greedy decoding (legacy model and V2); seeds drive a dedicated
  `torch.Generator` (global RNG untouched); repetition penalty added. Identical
  (seed, settings) now reproduce bit-exactly (tested).
- **Mathematical tool router**: arithmetic/algebra/calculus requests are intercepted before
  sampling (`POST /api/chat`, `MathEngine`) and answered by exact `Fraction`-verified
  computation (SymPy for symbolic work). Failures are explicit errors, never sampled guesses.
  Answers to individual benchmark questions are **not** hardcoded — cases are generated from
  unseen operands.

## Measured results (this session, $0 CPU)
| Channel | Suite | Result |
|---|---|---|
| **Tool-assisted** | seeded unseen-operand bank, 20 cases (2-digit, 3-digit, big multiplies, exact division, percents, linear equations, canonical 2×2 / 12×13) | **20/20 exact (100%)**, every result Fraction-verified |
| **Native** (veyra-000, step 35) | 6 questions × 20 greedy repeats (seed 999) | exact correctness **0.00**, consistency **1.00** (deterministically wrong: token fragments, no digits), invalid-output rate **1.00** |

Canonical probes through the tool channel: `2×2=4`, `12×13=156`, `847×936=792792`,
`12345×6789=83810205` — all verified. The native channel's honesty is the point:
greedy decoding made it *consistently* wrong, which is exactly why exact work must not
route through a sampler. Reproduce: `POST /api/benchmarks/math` and
`POST /api/benchmarks/consistency` (Studio → Benchmark Comparison).
