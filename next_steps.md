# Next Steps

Ordered by logical dependency — each item builds on the results already established.

---

## 1. Understand the Constant-17 Root Count

**Why:** Every k level in [−4, +4] yields exactly 17 roots in the scan window Re ∈ [−8, 8], Im ∈ [−4, 4]. This is too regular to be coincidental.

**What to do:**
- Compute the winding number of H(c) around the scan boundary explicitly as a function of k. If the winding number is independent of k (which it likely is, since Q_k = H − 2πik is a vertical shift in the image), the count of 17 follows from a fixed topological invariant.
- Verify that the count is stable under scan-window enlargement: repeat with Im ∈ [−8, 8] and check whether new roots appear or the count stays at 17.
- Determine whether any roots lie exactly on the scan boundary (potential undercounting artifact).

**Expected outcome:** A topological explanation for the count, or evidence that the 17 is a window artifact.

---

## 2. Modified Function F/θ_ref

**Why:** The quasi-periodicity test rules out F being a theta section, but the lattice structure in the zero set is real (RMS 0.256). The summary in `reports/quasiperiod.txt` explicitly suggests studying F/θ_ref, where θ_ref is a Jacobi theta function with the same lattice Λ = ℤ·w₁ + ℤ·w₂.

**What to do:**
- Construct θ_ref(c; τ) using the fitted τ = −1.662 + 0.560i. The Jacobi theta function θ₃ with nome q = exp(iπτ) is the natural candidate.
- Compute log|F(c)/θ_ref(c)| on the scan grid. If the ratio is smoother (fewer zeros, lower T(r) growth), the zero cloud is largely explained by the theta factor.
- If the ratio is entire and bounded, the Nevanlinna characteristic of the ratio will be sublogarithmic, which is a strong structural statement.

**Expected outcome:** Quantified evidence on how much of the zero structure is "accounted for" by the lattice theta factor.

---

## 3. Extend Sector Imbalance to the Full Continuation Cloud

**Why:** The seed scan shows an exact ±0.20 imbalance with a sign flip at k = 0. After 2 generations of continuation (133 roots, k ∈ [−21, +15]), the imbalance per k becomes noisy (see `outputs/runs/resonance_g2/summary.json`). It is unclear whether this noise is real or an artifact of the continuation process accepting off-lattice roots.

**What to do:**
- Compute I2(r) using only Newton-verified roots (all 133 from generation 2) and plot against the seed-only I2(r).
- Stratify by generation: check whether generation-1 continued roots show the same ±0.20 pattern as the seeds, or whether the sign flip degrades.
- If the imbalance is preserved in continued roots, it is a property of the zero set independent of the scan window.

---

## 4. Rouché Bound on the Vertical Interface

**Why:** `scripts/analysis/rouche.py` computes an infimum bound on |F̂(u)| along the interface Re(u) = ln 2, but the result is not yet integrated into the main analysis.

**What to do:**
- Run `rouche.py` and record the infimum. If inf|F̂| > 0 on the line Re(u) = ln 2, no zeros can sit on the boundary, which rigorously justifies treating the boundary as a separator for the I2 count.
- Extend to a strip |Re(u) − ln 2| < δ and check how quickly |F̂| can vanish near the interface. This gives a quantitative exclusion zone around the boundary.

---

## 5. Push Lattice Continuation to Generation 3

**Why:** The lattice RMS for continued roots does not decrease with generation (0.312 → 0.443 → 0.429), suggesting the lattice is an approximation that drifts. However, the continuation still finds valid Newton roots. At generation 3 the cloud would cover k roughly in [−30, +25].

**What to do:**
- Run `resonance.py` with `--generations 3`, starting from the generation-2 output.
- Track: (a) accept rate (new proposals / accepted), (b) per-k root count (does the count of ~10 per k persist?), (c) lattice RMS trend.
- If the accept rate drops sharply at generation 3, the lattice has exhausted its predictive power and a different proposal mechanism is needed (e.g. a learned continuation field).

---

## 6. Deficiency Spectrum at Higher Resolution

**Why:** The dashboard currently estimates δ(a) from a 180×500 grid scan, which may miss a-points near the scan boundary or in thin regions. The δ(−1) estimate in particular is fragile (the gate-2b guard was added specifically to handle the a = −1 artifact).

**What to do:**
- Increase the grid to 300×900 and compare δ(a) values. If δ(a) changes significantly, the current grid is undersampling.
- For a = −1 specifically, scan a tighter window around the known zero locations and check whether any genuine solutions of F̂(u) = −1 exist (they would require exp(Ĥ) = 0, which is analytically impossible for entire H, but numerical edge cases could still arise from branch cuts).
- Document the asymptotic N(r,a)/T(r) ratio for each a, not just the limsup, to distinguish functions where the ratio converges from those where it oscillates.

---

## 7. Prove or Disprove the Constant Root Count

**Why:** 17 roots per level is an unexplained structural fact. A rigorous proof would transform this from a numerical observation into a theorem.

**What to do:**
- Apply the argument principle analytically to Q_k(c) = H(c) − 2πik on the scan rectangle. The winding number depends on the image of the boundary ∂R under H, which can in principle be computed symbolically or semi-analytically using the piecewise structure of G.
- Check whether G(c) has any poles or branch points inside the scan rectangle that might contribute to the winding count.
- Compare with the Jensen formula: T(r) growth should be proportional to the average root count, providing an independent check.

---

## 8. Test Alternative Lattice Bases

**Why:** The current lattice fit minimizes root-to-lattice distance, which is a geometric criterion. It does not guarantee the lattice is the "natural" one for the function's symmetry group.

**What to do:**
- Try a lattice basis adapted to the *image* of the zero set under H (i.e. the 2πik grid), rather than the zero positions themselves.
- Apply LLL reduction to the fitted basis (w₁, w₂) to get a more reduced basis — this may yield generators with smaller |w| that better reflect the true periodicity structure.
- Check whether τ_reduced falls inside or outside the Bobenko rhombic range. If inside, the Bonnet pair machinery becomes applicable.

---

## 9. Add a Test Suite

**Why:** There are currently no automated tests. The numerical results are validated only by visual inspection and manual comparison.

**What to do:**
- Unit tests for `scripts/core/collatz.py`: verify G(c) at known special values (c = 1, c = 2, boundary cases), verify F̂(0) = F̂(1) behavior, verify Newton convergence on known roots.
- Regression tests: fix the 153-root list from `data/roots_wide.csv` as a reference; after any change to the core, verify the Newton solver still finds the same roots to tolerance 1e-6.
- Smoke test for each analysis script: run with minimal parameters (small grid, few iterations) and check that output files are created and have expected structure.

---

## 10. Fix the legacy and quarantine Files

**Why:** `scripts/quarantine/robustness.py` is a near-complete script that only needs correct imports. `scripts/quarantine/dashboard_dup.py` duplicates logic that is now cleanly in `dashboard.py`.

**What to do for robustness.py:**
- Add `sys.path.insert` for `scripts/core/` and import `find_roots`, `sector_count` from `collatz`.
- Verify it runs and produces a figure comparable to `outputs/figures/robustness.png`.
- Move it to `scripts/analysis/` once it passes a smoke test.


