# GENESIS-6: Veyra Reasoning 2.0 & Symbolic Math / Science Lab (`ml/reasoning/v2.py`)

## 1. Adaptive Reasoning Controller (`AdaptiveReasoningController`)
Allocates inference & verification compute dynamically by problem structure:
- `deterministic_calculation` -> AST-restricted `SafeMathVerifier`
- `symbolic_math_verification` -> SymPy symbolic algebra, calculus, and ODE solver (`SymPyMathLab`)
- `code_sandbox_verification` -> Isolated subprocess Python execution (`SandboxedCodeVerifier`)
- `grounded_evidence_synthesis` -> Citation & numeric integrity check (`FactualIntegrityVerifier`)
- `direct_calibrated_response` -> Explicit uncertainty disclosure when formal verification is unavailable.

## 2. Symbolic & Numerical Mathematics Engine (`SymPyMathLab`)
- **Exact Identity Proving**: `verify_algebraic_identity(lhs, rhs)` via `simplify(expand(lhs - rhs)) == 0` + trigonometric reduction.
- **Root-Verified Equation Solving**: `solve_equation(eq, var)` back-substitutes every symbolic root into $f(x)$ to certify $f(r) = 0$.
- **Symbolic Calculus**: Derivatives, definite integrals, limits, and indefinite integrals verified via Fundamental Theorem differentiation ($\frac{d}{dx} F(x) - f(x) = 0$).
- **Ordinary Differential Equations**: `solve_first_order_linear_ode` solves $f'(t) + P(t)f(t) = Q(t)$ via `sympy.dsolve` and verifies the differential residual equals zero.
- **Exact Linear Algebra & Number Theory**: Rational LU exact $Ax = b$ solver, determinant/rank/eigenvalues, primality, prime factorization, Euler $\phi(n)$, and verified modular inverses.

## 3. Formal DPLL Propositional Logic Prover (`PropositionalLogicVerifier`)
Implements exact unit-propagation DPLL CNF satisfiability and refutation entailment ($\Gamma \models L \iff \Gamma \land \neg L$ is `UNSAT`), returning an explicit counterexample model whenever entailment fails.

## 4. Failure-Driven Learning Ledger (`FailureDrivenLearningStore`)
Records failed model drafts (`failed_assumption`, `error_category`, `revised_strategy`) and exports preference pairs `(prompt, chosen=recovered_verified_output, rejected=failed_output)` **exclusively** when `verified_success == True`.
