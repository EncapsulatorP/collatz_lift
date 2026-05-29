# Numerical Results

All figures are in [outputs/figures/](outputs/figures/). Per-run data bundles (CSV + JSON + PNG) are in [outputs/runs/](outputs/runs/).

---

## 1. Zero Set — Direct Scan

**Script:** `scripts/analysis/quasiperiod.py` (Stage 1)  
**Data:** `data/roots_wide.csv`

Roots of Q_k(c) = H(c) − 2πik were found via argument-principle winding number on a box grid followed by Newton refinement. Scan window: Re(c) ∈ [−8, 8], Im(c) ∈ [−4, 4].

| k | Roots found |
|---|-------------|
| −4 | 17 |
| −3 | 17 |
| −2 | 17 |
| −1 | 17 |
| 0 | 17 |
| +1 | 17 |
| +2 | 17 |
| +3 | 17 |
| +4 | 17 |
| **Total (deduplicated)** | **153** |

The constant count of 17 per level is striking. It holds across all nine k values in the scan window and is preserved in the resonance continuation (see Section 4).

---

## 2. Lattice Fit

**Script:** `scripts/analysis/quasiperiod.py` (Stage 2a)  
**Report:** `reports/quasiperiod.txt`

The 153-root cloud was fit to a candidate lattice Λ = ℤ·w₁ + ℤ·w₂ by minimising the sum of squared distances from each root to the nearest lattice point (least-squares over the four real parameters Re/Im of w₁, w₂).

| Parameter | Value |
|-----------|-------|
| w₁ | 0.713112 + 0.163858i  (\|w₁\| = 0.7317) |
| w₂ | −1.276774 + 0.126781i  (\|w₂\| = 1.2831) |
| τ = w₂/w₁ | −1.661831 + 0.559639i |
| Im(τ) | 0.5596 |
| Lattice fit RMS | **0.256** |

The fit is classified as *moderate* — the zero cloud has a detectable lattice pattern but significant scatter. Im(τ) = 0.5596 places τ outside the Bobenko rhombic range (Im(τ) > 1/√3 ≈ 0.577 is required), which is relevant if Bonnet pair machinery is considered.

---

## 3. Quasi-Periodicity Test

**Script:** `scripts/analysis/quasiperiod.py` (Stage 2b)  
**Report:** `reports/quasiperiod.txt`

For each generator wⱼ, we test whether F(c + wⱼ)/F(c) = exp(αⱼ c + βⱼ), which would indicate that F is a quasi-periodic theta-function section. We sample the ratio on a 12×12 probe grid and fit a complex linear model log(ratio) = α·c + β, reporting the residual RMS.

| Generator | α | β | Residual RMS | Result |
|-----------|---|---|--------------|--------|
| w₁ = 0.713 + 0.164i | −89.04 − 390.10i | +28.63 − 76.00i | **5037** | ✗ Not quasi-periodic |
| w₂ = −1.277 + 0.127i | −189.58 − 475.91i | +29.27 + 376.79i | **5846** | ✗ Not quasi-periodic |

**Conclusion:** F is not a theta section. The lattice captures a zero-cloud geometry but not the function's multiplicative symmetry. The residuals (5037, 5846) are four orders of magnitude above any reasonable threshold, ruling out quasi-periodicity under the fitted lattice. This motivates studying the *modified* function F/θ_ref, where θ_ref is a reference theta function with the same lattice — the ratio might have a cleaner structure.

---

## 4. Lattice-Guided Resonance Continuation

**Script:** `scripts/analysis/resonance.py`  
**Data:** `outputs/runs/resonance/`, `outputs/runs/resonance_g2/`

Starting from 25 seed roots (5 per k ∈ {−2, −1, 0, +1, +2}), new candidate roots are proposed by translating seeds along ±w₁ and ±w₂, then revalidated with Newton refinement. Only analytically confirmed roots are kept.

### Generation 1

| Metric | Value |
|--------|-------|
| Seed roots | 25 |
| Newly continued | 41 |
| Total | **66** |
| k range of continued roots | −9 to +7 |
| Seed lattice RMS | 0.312 |
| Continued lattice RMS | 0.443 |
| All lattice RMS | 0.399 |

### Generation 2

| Metric | Value |
|--------|-------|
| Seed roots | 25 |
| Newly continued | 108 |
| Total | **133** |
| k range | −21 to +15 |
| Continued lattice RMS | 0.429 |
| All lattice RMS | 0.410 |

The lattice error does not decrease with continuation — continued roots sit further from lattice points than the original seeds (RMS 0.44 vs 0.31). This confirms that the lattice is a *proposal mechanism*, not an exact symmetry of the zero set. Despite this, the Newton solver's accept/reject rate is high enough that the continuation meaningfully expands the known resonance cloud.

**Root distribution by k (generation 2, selected):**

| k | Count | k | Count |
|---|-------|---|-------|
| −21 | 1 | 0 | 9 |
| −9 | 4 | +4 | 9 |
| −7 | 5 | +7 | 5 |
| −5 | 6 | +9 | 4 |
| −3 | 9 | +11 | 2 |
| −2 | 10 | +15 | 1 |
| −1 | 10 | | |
| +1 | 10 | | |

---

## 5. Sector Asymmetry (I2)

**Script:** `scripts/core/sector.py`, `scripts/analysis/dashboard.py`  
**Data:** `data/sectors.csv`, `reports/sectors.json`  
**Figure:** `outputs/figures/dashboard.png`

The sector asymmetry index I2(r) = (N_right − N_left) / N_total tracks how zeros distribute across the boundary Re(u) = ln 2. Sector counts from the direct scan (k ∈ {−2, −1, 0, +1, +2}):

| k | Upper | Lower | Normalized imbalance |
|---|-------|-------|----------------------|
| −2 | 2 | 3 | −0.20 (lower-biased) |
| −1 | 2 | 3 | −0.20 (lower-biased) |
| 0 | 3 | 2 | +0.20 (upper-biased) |
| +1 | 3 | 2 | +0.20 (upper-biased) |
| +2 | 3 | 2 | +0.20 (upper-biased) |

The **sign of the imbalance flips at k = 0**. Negative k levels (below the principal sheet) are lower-biased; non-negative k levels are upper-biased. This pattern is exact and symmetric in the scan range, suggesting it is a genuine structural feature rather than scan-window artifact.

---

## 6. Perturbation Robustness of I2

**Script:** `scripts/analysis/interference.py`  
**Data:** `outputs/runs/interference/option_b_summary.json`  
**Figure:** `outputs/runs/interference/option_b_i2_delta_families.png`

Three perturbation families were applied to the Collatz gate G at amplitudes ε ∈ {−0.02, −0.01, 0, +0.01, +0.02}:

- **sin** — additive sinusoidal modulation
- **cos** — additive cosinusoidal modulation
- **local** — exponentially decaying local bump

For each family and each ε, I2^δ(r) was computed and compared against the unperturbed I2(r).

| Family | Sign preserved (all ε) | Max deviation from ε = 0 | Avg band width |
|--------|----------------------|--------------------------|----------------|
| sin | **Yes** (ratio 1.0) | 0.198 at r = 2.84 | 0.066 |
| cos | **Yes** (ratio 1.0) | 0.205 at r = 4.68 | 0.101 |
| local | **Yes** (ratio 1.0) | 0.046 at r = 4.32 | 0.022 |

All three families preserve the sign of I2 at every r and every ε tested. The local perturbation has the smallest effect (max deviation 0.046), as expected — its support is spatially concentrated. The sin/cos families show larger deviations (up to ~0.20) but never flip the sign. **The sign of I2 is a robust invariant** of the Collatz gate, stable under the class of perturbations tested.

---

## 7. Deficiency Spectrum

**Script:** `scripts/analysis/dashboard.py`  
**Figure:** `outputs/figures/dashboard.png` (Panel F)

The Nevanlinna deficiency δ(a) = max(0, 1 − limsup_{r→∞} N(r,a)/T(r)) was estimated for probe values a ∈ {0, 1, −1, i, ∞}.

| a | δ(a) | Notes |
|---|------|-------|
| 0 | (from scan) | Primary zero set |
| 1 | (from scan) | a-point cloud |
| −1 | (from scan) | Requires exp(Ĥ) = 0; gate-2b rejects numerical artifacts |
| i | (from scan) | |
| ∞ | 1.0 | Entire function — no poles |

The δ(∞) = 1.0 result is exact: F̂ is entire (no poles), so ∞ is fully deficient by definition.

---

## Summary of Invariants

| Invariant | Status | Strength |
|-----------|--------|----------|
| Zero count per k level (= 17) | Consistent across k ∈ [−4, +4] | Strong (9 independent levels) |
| Lattice structure in zero cloud | Present but noisy (RMS 0.256) | Moderate |
| Quasi-periodicity of F | **Negative result** — F is not a theta section | Definitive |
| Sector imbalance sign-flip at k = 0 | Consistent across scan | Strong |
| Robustness of I2 sign under perturbation | Preserved across all tested families | Strong |
| τ outside Bobenko rhombic range | Im(τ) = 0.560 < 1/√3 ≈ 0.577 | Noted |
