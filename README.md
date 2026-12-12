# Nevanlinna Analysis of the Collatz Lift

Numerical investigation of the lifted Collatz function using Nevanlinna theory and complex analysis. The central object is the *log-plane observable* F̂(u) = exp(Ĥ(u)) − 1, studied through its zero set, sectoral asymmetry, Nevanlinna characteristic, and response to lattice-guided continuation.

---

## Mathematical Setup

The Collatz gate in the complex plane is

```
G(c)  = (1/4)c · (1 + exp(2πic)) + (1/4)(3c + 1) · (1 − exp(2πic))
H(c)  = G(c)·Log(c) − log(2)          # closure identity
F(c)  = exp(H(c)) − 1                  # lifted observable
Q_k(c) = H(c) − 2πik                  # level family; zeros = resonance set
```

The change of variables u = log(c) moves to the log-plane, where

```
Ĥ(u) = H(eᵘ)     F̂(u) = exp(Ĥ(u)) − 1
```

The vertical line Re(u) = ln 2 partitions the plane into *left* (Re < ln 2) and *right* (Re ≥ ln 2) sectors. The ratio of zero counts across this boundary defines the sector asymmetry index

```
I2(r) = (N_right(r) − N_left(r)) / N_total(r)
```

and is the primary invariant tracked throughout.

---

## Key Results (summary)

| Quantity | Value |
|----------|-------|
| Zeros found (k ∈ [−4, +4], direct scan) | 153 (17 per k level) |
| Lattice generators | w₁ = 0.713 + 0.164i, w₂ = −1.277 + 0.127i |
| Lattice fit RMS | 0.256 (moderate — structure present, noisy) |
| Modular ratio τ = w₂/w₁ | −1.662 + 0.560i |
| Quasi-periodicity of F | **No** (residual RMS ≫ 1) |
| Sector imbalance sign | Flips at k = 0 (lower-biased for k < 0, upper-biased for k ≥ 0) |
| I2 sign under perturbation | **Preserved** across all three families (ε = ±0.02) |
| Roots after 2-generation lattice continuation | 133 total (25 seeds → 108 new) |

Full numerical results: [results.md](results.md)  
Research directions: [next_steps.md](next_steps.md)

---

## Repository Layout

```
nevanlinna/
├── scripts/
│   ├── core/           # Foundation modules (imported by analysis scripts)
│   │   ├── collatz.py      # G, H, F̂, Newton refinement, I2 curve, T(r)
│   │   ├── nevanlinna.py   # Classical Nevanlinna utilities, log-plus, batch scanning
│   │   └── sector.py       # Stable sector-invariant API (precise + curve + plot)
│   ├── analysis/       # Runnable experiment scripts
│   │   ├── dashboard.py    # 8-panel master visualization (zeros, T(r), I2, deficiency)
│   │   ├── zero_scan.py    # Argument-principle box scanner + Newton root finder
│   │   ├── quasiperiod.py  # Wide scan + lattice fit + quasi-periodicity test
│   │   ├── resonance.py    # Lattice-guided continuation for new resonances
│   │   ├── interference.py # Perturbation-family robustness of I2^delta
│   │   └── rouche.py       # Rouché bound on vertical interface Re(u) = ln 2
│   └── quarantine/     # Non-functional files kept for reference
│       ├── robustness.py       # Incomplete (missing imports)
│       ├── dashboard_dup.py    # Broken duplicate of dashboard.py
│       └── alias.py            # Typo-era compatibility stub
├── data/
│   ├── roots.csv           # Deduplicated roots from argument-principle scan (k ∈ [−2, +2])
│   ├── roots_wide.csv      # Extended scan roots (k ∈ [−4, +4], 153 total)
│   └── sectors.csv         # Sector counts by k and angular sector
├── reports/
│   ├── quasiperiod.txt     # Lattice fit + quasi-periodicity test output
│   └── sectors.json        # Sector imbalance data with normalized differences
└── outputs/
    ├── figures/            # Publication-quality PNG outputs
    │   ├── dashboard.png       # 8-panel Nevanlinna dashboard
    │   ├── phase.png           # Phase plot of Q_k(c) with root overlay
    │   ├── root_branches.png   # Root branch structure (k ∈ [−2, +2])
    │   ├── robustness.png      # I2(r) across scan configurations
    │   ├── sector_test.png     # Sector invariant curve test
    │   └── test.png            # Basic function test plot
    └── runs/               # Per-run output bundles
        ├── interference/       # Perturbation family comparison (JSON + PNG)
        ├── resonance/          # Generation-1 continuation (CSV + JSON + PNG)
        └── resonance_g2/       # Generation-2 continuation (CSV + JSON + PNG)
```

---

## Scripts Reference

### Core modules

| Module | Purpose |
|--------|---------|
| `scripts/core/collatz.py` | Defines G, H, Ĥ, F̂ and their derivatives. Newton-refined zero finder with three-gate acceptance (convergence + residual + deduplication). I2 curve, T(r) via Ahlfors–Shimizu, sector counts. |
| `scripts/core/nevanlinna.py` | Classical Nevanlinna utilities: log⁺, T characteristic, batch radius scanning, type-2 sector invariant. Earlier approach (tolerance-based clustering), kept as reference. |
| `scripts/core/sector.py` | Clean API wrapping the Newton-refined scanner. Functions: `precise_sector_invariant`, `sector_invariant_curve`, `plot_sector_invariant`. CLI-runnable. |

### Analysis scripts

| Script | How to run | Output |
|--------|-----------|--------|
| `dashboard.py` | `python scripts/analysis/dashboard.py` | `outputs/figures/dashboard.png` |
| `zero_scan.py` | `python scripts/analysis/zero_scan.py --help` | CSV of roots + phase PNG |
| `quasiperiod.py` | `python scripts/analysis/quasiperiod.py` | `data/roots_wide.csv`, `reports/quasiperiod.txt` |
| `resonance.py` | `python scripts/analysis/resonance.py --help` | `outputs/runs/resonance/` |
| `interference.py` | `python scripts/analysis/interference.py --help` | `outputs/runs/interference/` |
| `rouche.py` | `python scripts/analysis/rouche.py` | Bound printed to stdout |

---

## Installation

```bash
pip install numpy scipy matplotlib
python -m pytest          # no tests yet — see next_steps.md
```

Python 3.10 or later required (uses `match`, `__future__` annotations).

---

## Notes on Numerical Strategy

Zero finding uses a **three-gate acceptance** protocol to avoid false positives:

1. **Newton convergence** — step size |Δu| < 1 × 10⁻⁹
2. **Residual check** — |F̂(u) − a| < tolerance (blocks stall artifacts, especially near a = −1 where exp(Ĥ) → 0 numerically)
3. **Deduplication** — minimum distance to existing roots > spatial tolerance

The a = −1 case requires an additional guard: F̂(u) = −1 requires exp(Ĥ) = 0, which is analytically impossible. Numerically, the clip at Ĥ → −40 gives |F̂ − (−1)| ≈ 4 × 10⁻¹⁸, which passes a naive residual check. Gate 2b rejects candidates where |exp(Ĥ)| < exp(−35).

## License

Code is released under the [MIT License](LICENSE). Research notes, proofs and
figures are released under [CC BY 4.0](LICENSE-CONTENT.md).

<img src="https://raw.githubusercontent.com/EncapsulatorP/EncapsulatorP.github.io/main/assets/onionline.svg" width="420" alt="Onionline: a wireframe torus turns into an onion and then into a Klein bottle. Free the onions from the torus.">

<sub>The “onionline” mark is decorative project artwork and does not modify or restrict either licence.</sub>
