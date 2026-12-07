# GENESIS-7: Veyra Algorithm Lab (`ml/algorithms/`)

## 1. Certified Algorithmic Primitives (`ml/algorithms/engine.py`)
Every core solver emits a deterministic mathematical certificate alongside its output:
- **Dijkstra Shortest Paths (`GraphAlgorithmSuite.dijkstra_with_certificate`)**: Certifies dual feasibility $\forall (u,v,w): d[v] \le d[u] + w$ and tight shortest-path tree parent edges (`O((V + E) log V)`).
- **Dinic Max-Flow / Min-Cut (`GraphAlgorithmSuite.dinic_max_flow_min_cut`)**: Extracts the residual $S$-partition and proves strong duality $\text{max\_flow} == \text{capacity}(S, V \setminus S)$ (`O(V^2 E)`).
- **Tarjan Strongly Connected Components (`tarjan_scc`)**: Linear-time `O(V + E)` SCC decomposition with partition coverage check.
- **Patience-Sorting LIS (`longest_increasing_subsequence_nlogn`)**: `O(N log N)` subsequence reconstruction with strict index & value monotonicity verification.
- **Knuth-Morris-Pratt (`kmp_pattern_search`)**: `O(N + M)` prefix-function exact string matching.
- **Andrew Monotone Chain 2D Convex Hull (`convex_hull_2d`)**: `O(N log N)` hull construction proving counter-clockwise turn invariants and global point containment.
- **Probabilistic Sketching (`CountMinSketch`)**: Sublinear $(\varepsilon, \delta)$ frequency estimator satisfying the one-sided guarantee $\hat{f}(x) \ge f(x)$.

## 2. 16-Step Synthesis, Differential Fuzzing & Empirical Complexity Fitting (`AlgorithmLabEngine`)
Verified on two original non-contaminated Genesis algorithmic challenges (`runs/genesis_frontier_benchmark.json`):
1. **`genesis_algo_01_bounded_window_max_subarray`**:
   - Selected Paradigm: Monotonic Prefix Deque (`O(N)` time, `O(W)` space) over `O(N * W)` enumeration and `O(N log N)` segment tree.
   - Differential Fuzzing vs Brute-Force Oracle: **40 / 40 random trials + 4 / 4 adversarial cases passed** (including all-negative arrays and `W = 1`).
   - Empirical Least-Squares Complexity Fit (`N = 64..1024`): Fitted **`O(N)`** (`rel_rmse = 0.0518` vs `0.2549` for `O(N^2)`).
2. **`genesis_algo_02_dag_turnaround_critical_path`**:
   - Selected Paradigm: Kahn Topological DP (`O(V + E)`) over `O(2^V)` all-paths backtracking.
   - Differential Fuzzing vs DFS Oracle: **30 / 30 random DAGs + 3 / 3 adversarial cases passed**.
