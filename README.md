# Scalable Web Product Duplicate Detection with MSMP-QB

This repository implements a scalable duplicate product detection pipeline for heterogeneous e-commerce data across multiple Web shops, combining **Locality-Sensitive Hashing (LSH)** candidate preselection (implemented completely from scratch) with the **Multi-component Similarity Method (MSM)** and constrained single-linkage hierarchical clustering.

The experiments evaluate 1,624 television product descriptions collected from four Web shops (`amazon.com`, `newegg.com`, `bestbuy.com`, and `thenerds.net`). Alongside replications of **MSM** [1], **MSMP** [2], and **MSMP+** [3], this codebase introduces **MSMP-QB**, which combines character 3-gram shingling of alphanumeric model identifiers, key-scoped canonical physical specifications, and brand-compatible LSH bucketing.

---

## Project Overview

1. **Stage 1 — LSH Candidate Preselection (`src/lsh.py`):**
   - Extracts binary product representations strictly from shop metadata, product titles, and key-value attribute maps (`modelID` is strictly isolated for post-hoc evaluation only and is never accessed during feature extraction, hashing, similarity scoring, or clustering).
   - Compresses sparse binary feature sets into compact **MinHash** signatures using universal hash functions $h_{a,b}(x) = (a x + b) \bmod p$.
   - Partitions signatures of length $n = 720$ across all exact integer divisor configurations $(b, r)$ with $b \cdot r = 720$ to identify candidate duplicate pairs across varying fractions of comparisons.
   - Compares three LSH representations:
     - **MSMP:** Title model words only.
     - **MSMP+:** Unit-standardized title and key-value pair (KVP) model words plus numeric KVP tokens.
     - **MSMP-QB (Proposed):** Padded character $q$-grams ($q=3$) of non-unit alphanumeric model words (`mw3:...`) paired with key-scoped normalized physical specifications (`brand`, `diag`, `hz`, `res`, `panel`, `aspect`) and brand-compatible LSH bucket filtering (retaining pairs when either product's brand is unknown).
2. **Stage 2 — MSM Similarity & Constrained Single-Linkage Clustering (`src/similarities.py`, `src/clustering.py`):**
   - Computes 3-gram KVP similarity (`avgSim`), unmatched KVP model-word overlap (`mwPerc`), and Title Model Words Method similarity (`tmwm_sim`) only for LSH candidate pairs, setting non-candidate, same-shop, and conflicting-brand pairs to $\infty$.
   - Runs constrained single-linkage hierarchical clustering up to dissimilarity threshold $\epsilon$, enforcing the $\max(d_{C_i, C_k}, d_{C_j, C_k}) = \infty \implies d_{C_n, C_k} = \infty$ barrier so same-shop or cross-brand products cannot merge transitively.

---

## Repository Structure

```text
.
├── data/
│   └── TVs-all-merged.json      # 1,624 TV product descriptions across 4 Web shops
├── outputs/                     # Saved 5-bootstrap LSH sweep JSON and PDF/PNG figures
├── src/
│   ├── __init__.py              # Package exports
│   ├── data_loader.py           # JSON parsing, unit normalization, brand/diagonal extraction
│   ├── similarities.py          # 3-gram similarity, KVP matching, TMWM, MSM aggregation
│   ├── caching.py               # Pairwise component caching, slicing, candidate matrices
│   ├── clustering.py            # Vectorized NumPy constrained single-linkage clustering
│   ├── evaluation.py            # Stratified bootstrapping, grid search, pairwise TP/FP/TN/FN
│   └── lsh.py                   # From-scratch MinHash, (b, r) banding, MSMP / MSMP+ / MSMP-QB
├── tests/                       # Unit test suite (62 tests across all pipeline modules)
├── main.py                      # CLI entry point for all-pairs MSM baseline & grid search
├── run_lsh.py                   # CLI entry point for 5-bootstrap LSH sweeps & plot generation
└── requirements.txt             # Python dependencies (numpy, matplotlib)
```

---

## Installation & Requirements

Requires **Python 3.9+**. No external LSH libraries are used; all shingling, MinHash, and LSH banding routines are implemented from scratch using the Python standard library and NumPy.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## How to Use the Code

Run all commands from the root directory of this repository.

### 1. Run the Unit Tests
```bash
python3 -m unittest discover -s tests -v
```

### 2. Run the All-Pairs MSM Baseline (`main.py`)
Evaluate the full MSM baseline across 5 stratified out-of-sample bootstrap splits:

```bash
# Fast fixed-parameter evaluation
python3 main.py --bootstraps 5 --seed 42

# Tune (alpha, gamma, epsilon, mu) via grid search on each bootstrap training split
python3 main.py --grid-search --bootstraps 5 --seed 42
```

### 3. Run the LSH Benchmark & Generate the 4 Evaluation Plots (`run_lsh.py`)
Run **MSMP**, **MSMP+**, and **MSMP-QB** across all 30 exact integer divisors $(b, r)$ of signature length $n = 720$, averaged over 5 stratified out-of-sample bootstrap splits (using the tuned MSM parameters $\alpha=0.8, \gamma=0.7, \epsilon=0.3, \mu=0.9$, $\beta=0.0$):

```bash
python3 run_lsh.py --bootstraps 5 --seed 42
```

This writes `outputs/lsh_results.json` along with four comparison plots (both `.pdf` vector figures for LaTeX and 300-DPI `.png` images) against the fraction of comparisons:
- `outputs/plot_pc.{pdf,png}` — **Pair Completeness ($PC = D_f / D_n$)**
- `outputs/plot_pq.{pdf,png}` — **Pair Quality ($PQ = D_f / N_c$)**
- `outputs/plot_f1_star.{pdf,png}` — **LSH $F_1^*$-measure ($2 \cdot PC \cdot PQ / (PC + PQ)$)**
- `outputs/plot_f1.{pdf,png}` — **Final post-clustering $F_1$-measure** (with the all-pairs MSM baseline reference line)

To regenerate or restyle the plots directly from `outputs/lsh_results.json` in under a second without re-running the sweep:

```bash
# Re-render default plots
python3 run_lsh.py --plot-only

# Re-render without low-fraction zoom insets or without plot headers (for LaTeX subcaptions)
python3 run_lsh.py --plot-only --no-zoom-inset
python3 run_lsh.py --plot-only --no-titles
```

---

## References

1. van Bezu, R., Borst, S., Rijkse, R., Verhagen, J., Frasincar, F., Vandic, D.: *Multi-component similarity method for Web product duplicate detection*. In: 30th ACM Symposium on Applied Computing (SAC 2015), pp. 761–768 (2015).
2. van Dam, I., van Ginkel, G., Kuipers, W., Nijenhuis, N., Vandic, D., Frasincar, F.: *Duplicate detection in Web shops using LSH to reduce the number of computations*. In: 31st ACM Symposium on Applied Computing (SAC 2016), pp. 772–779 (2016).
3. Hartveld, A., van Keulen, M., Mathol, D., van Noort, T., Plaatsman, T., Frasincar, F., Schouten, K.: *An LSH-based model-words-driven product duplicate detection method*. In: 30th International Conference on Advanced Information Systems Engineering (CAiSE 2018), LNCS, vol. 10816, pp. 149–161 (2018).
