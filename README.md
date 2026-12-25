<p align="right">
  <a href="README_zh.md">
    <img src="https://img.shields.io/badge/Language-%E4%B8%AD%E6%96%87-blue?style=for-the-badge" alt="Switch to Chinese">
  </a>
</p>

# 2D Unit Square Tight Packing Optimization (Squares in Squares)

An independent engineering implementation for the **Kaggle Squares in Squares** geometric combinatorial optimization competition. The objective is to find the minimum enclosing axis-aligned square side length $L_n$ for packing $n$ arbitrarily rotated unit squares across all sizes `n = 1 .. 1000`, minimizing the aggregate normalized excess:

```math
\sum_{n=1}^{1000} \left( \frac{L_n}{\sqrt{n}} - 1 \right)
```

---

## Key Results (Continuously Updated)

- **Latest Public LB Score (2026-12-09)**: **22.0771589292** (Submission `59596708`, a net reduction of `0.01300` from the earlier `22.0901565726`).
- **Precision & Certified Progression**: `22.09016` (`59008469`) → `22.08154` (`59439570`) → `22.08153` (`59498784`) → `22.0771888` (`59578829`) → `22.0771816` (`59582305`) → **`22.0771589292` (`59596708`)**.

---

## Solver, Contact-Mechanics Diagnostics & Numerical Repair Architecture

1. **C++ Basin-Hopping SA, Parallel Strips & Tilted-Window Reconstruction Engine (`src/sa_pack.cpp`, `src/packtool.cpp`, `src/packing_window.cpp`, `src/parallel_packing_lines.cpp`, `src/tilted_strip_frame.cpp`)**:
   - Eliminates overlaps inside a fixed bounding box while driving multi-scale continuous angular relaxation; uses a C++ `long double` SAT verifier to guarantee zero geometric failures;
   - Constructs tilted-strip boundaries and parallel-line window local re-packing operators tailored for medium-to-large lattices.
2. **Closed-Form Radial Compression & Zero-Overlap Safety-Margin Repair (`src/repair3.py`, `src/geometry.py`, `src/build_v10.py`)**:
   - Diagnosed that `17`-digit floating-point truncation at tight contacts induces `1e-11` micro-overlaps that fail 50-digit interval-arithmetic verification;
   - Derived an exact closed-form center-only scaling factor (with a `1e-9` safety gap) that reclaims micro-inflation in one step with zero certification failures across all 1,000 instances:

```math
s = \max_{i,j} \frac{r_i + r_j + \text{GAP}}{\lvert \mathbf{d}_{ij} \cdot \mathbf{w} \rvert}
```

3. **Contact-LP First-Order Rigidity Analysis & Anisotropic Shrink Verification (`src/contactlp.py`, `src/aniso.py`, `src/squash.py`, `src/rot.py`)**:
   - Builds exact contact Jacobians and biaxial symmetry-constrained linear programs (HiGHS / `linprog`) on high-density packings to quantitatively diagnose force-bearing chains and test anisotropic compression or global rotation slack.
4. **Numba L-BFGS / Quench / Simulated Annealing Continuous Optimizers (`src/lbfgs.py`, `src/quench.py`, `src/sa.py`, `src/fault_dp.py`)**:
   - Provides Numba-JIT-accelerated energy gradients for continuous relaxation and fault-line topology ablation studies.

---

## Repository Structure

```text
square-packing/
├── src/
│   ├── sa_pack.cpp / packtool.cpp       # C++ SA shrinking solver and long double SAT merge auditor
│   ├── packing_window.cpp / parallel_packing_lines.cpp / tilted_strip_frame.cpp
│   ├── geometry.py                      # Exact rotated-square SAT collision, clearance, and certification wrapper
│   ├── repair3.py / build_v10.py        # Closed-form radial safe shrinking and literal-robust reconstruction
│   ├── contactlp.py / aniso.py / squash.py / rot.py / corner.py  # Contact-LP rigidity and rotation/squash diagnostics
│   ├── lbfgs.py / quench.py / sa.py / fault_dp.py                # Numba L-BFGS continuous relaxation suite
│   ├── score_fast.py / search_job.py / sq_struct_lib.py / sq_struct_workers.py
├── requirements.txt
└── LICENSE
```

---

## Quick Start

```bash
pip install -r requirements.txt

# Compile C++ engines and verify a submission
g++ -O3 -std=c++17 src/sa_pack.cpp -o sa_pack
g++ -O3 -std=c++17 src/packtool.cpp -o packtool
./packtool score outputs/submission.csv outputs/score_report.csv
python src/score_fast.py outputs/submission.csv --max-gap-report 20
```
