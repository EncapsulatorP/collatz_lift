"""
collatz_quasiperiod.py
======================
Two-stage pipeline:

Stage 1 — Wide zero scan
    Collect roots of Q_k(c) = H(c) - 2*pi*i*k = 0
    for k in [-4, +4], over an extended rectangle.
    Uses argument-principle winding + Newton refinement
    (same engine as the original script).

Stage 2 — Lattice fit + quasi-periodicity test
    Given the full root cloud, we:
    (a) Fit a candidate lattice  Lambda = Z*w1 + Z*w2
        by minimising the sum of squared distances of
        each root to the nearest lattice point (least-squares
        on the 4 real parameters Re/Im of w1,w2).
    (b) Test quasi-periodicity of F(c) = exp(H(c)) - 1
        under each generator:
            ratio_j(c) = F(c + w_j) / F(c)
        A true theta-function section satisfies
            ratio_j(c) = exp(a_j * c + b_j)
        so  log|ratio_j| is LINEAR in c and
            arg(ratio_j)  is LINEAR in c  (mod 2pi).
        We sample ratio_j on a grid of probe points,
        fit a complex linear model  alpha*c + beta,
        and report the residual.  Small residual = quasi-periodic.

All output is written to stdout (human-readable) and to
reports/quasiperiod.txt.
"""

from __future__ import annotations

import cmath, math, csv, itertools
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
from scipy.optimize import minimize

# ── constants ──────────────────────────────────────────────────────────────
LOG2    = math.log(2.0)
TWO_PI  = 2.0 * math.pi
_ROOT   = Path(__file__).resolve().parents[2]
_DATA   = _ROOT / "data"
_RPTS   = _ROOT / "reports"
_DATA.mkdir(parents=True, exist_ok=True)
_RPTS.mkdir(parents=True, exist_ok=True)

# ── Collatz functions ──────────────────────────────────────────────────────
def G(c: complex) -> complex:
    cp = cmath.cos(math.pi * c)
    return 0.25 * (7.0*c + 2.0 - (5.0*c + 2.0)*cp)

def Gprime(c: complex) -> complex:
    cp = cmath.cos(math.pi * c)
    sp = cmath.sin(math.pi * c)
    return 0.25 * (7.0 - 5.0*cp + math.pi*(5.0*c + 2.0)*sp)

def H(c: complex) -> complex:
    return G(c) * cmath.log(c) - LOG2

def Hprime(c: complex) -> complex:
    return Gprime(c)*cmath.log(c) + G(c)/c

def F(c: complex) -> complex:
    h = H(c)
    if h.real > 700: raise OverflowError
    return cmath.exp(h) - 1.0

def Q(c: complex, k: int) -> complex:
    return H(c) - 1j*TWO_PI*k

def valid(z: complex, ztol=1e-12, ctol=1e-12) -> bool:
    if abs(z) <= ztol: return False
    if abs(z.imag) <= ctol and z.real <= 0: return False
    return True

# ── Newton refinement ──────────────────────────────────────────────────────
def newton(c0: complex, k: int, tol=1e-12, maxiter=80
           ) -> Tuple[complex|None, float]:
    c = complex(c0)
    for _ in range(maxiter):
        if not valid(c, 1e-15, 1e-15): return None, float('inf')
        q  = Q(c, k)
        qp = Hprime(c)
        if not all(math.isfinite(x) for x in [q.real,q.imag,qp.real,qp.imag]):
            return None, float('inf')
        if abs(q) < tol:    return c, abs(q)
        if abs(qp) < 1e-14: return None, abs(q)
        dc = q/qp
        c -= dc
        if abs(dc) < tol:
            res = abs(Q(c,k)) if valid(c,1e-15,1e-15) else float('inf')
            return (c, res) if res < tol*100 else (None, res)
    res = abs(Q(c,k)) if valid(c,1e-15,1e-15) else float('inf')
    return (c, res) if res < tol*100 else (None, res)

# ── Argument-principle winding number ─────────────────────────────────────
def winding(center: complex, hx: float, hy: float,
            k: int, n: int = 28) -> int|None:
    x0,x1 = center.real-hx, center.real+hx
    y0,y1 = center.imag-hy, center.imag+hy
    xs = np.linspace(x0,x1,n,endpoint=False)
    ys = np.linspace(y0,y1,n,endpoint=False)
    pts  = ([complex(x,y0) for x in xs] +
            [complex(x1,y) for y in ys] +
            [complex(x,y1) for x in xs[::-1]] +
            [complex(x0,y) for y in ys[::-1]] +
            [complex(x0,y0)])
    if any(not valid(z) for z in pts): return None
    vals = np.array([Q(z,k) for z in pts])
    if not np.all(np.isfinite(vals.real)) or not np.all(np.isfinite(vals.imag)):
        return None
    if np.min(np.abs(vals)) < 1e-12: return None
    phases = np.unwrap(np.angle(vals))
    return int(round((phases[-1]-phases[0])/TWO_PI))

# ── Zero scan for one k value ──────────────────────────────────────────────
def scan_k(k: int,
           xmin=-8.0, xmax=8.0, ymin=-4.0, ymax=4.0,
           nx=160, ny=80) -> List[complex]:
    xs = np.linspace(xmin, xmax, nx+1)
    ys = np.linspace(ymin, ymax, ny+1)
    roots: List[complex] = []

    for ix in range(nx):
        for iy in range(ny):
            x0,x1 = xs[ix], xs[ix+1]
            y0,y1 = ys[iy], ys[iy+1]
            cx_ = 0.5*(x0+x1); cy_ = 0.5*(y0+y1)
            hx_ = 0.5*(x1-x0); hy_ = 0.5*(y1-y0)
            w = winding(complex(cx_,cy_), hx_, hy_, k)
            if w is None or w == 0: continue

            seeds = [complex(cx_,cy_)]
            for dx,dy in [(0.3,-0.2),(-0.3,0.2),(0.3,0.2),(-0.3,-0.2)]:
                seeds.append(complex(cx_+dx*hx_, cy_+dy*hy_))

            for s in seeds:
                c,res = newton(s, k)
                if c is None: continue
                if not (xmin-1e-8 <= c.real <= xmax+1e-8 and
                        ymin-1e-8 <= c.imag <= ymax+1e-8): continue
                # deduplicate
                if any(abs(c-r) < 1e-6 for r in roots): continue
                roots.append(c)

    return roots

# ── Lattice fit ────────────────────────────────────────────────────────────
def fit_lattice(roots: List[complex]
                ) -> Tuple[complex, complex, float]:
    """
    Find w1, w2 minimising sum_r min_{m,n in Z} |r - m*w1 - n*w2|^2.
    We use a two-step approach:
      1. Estimate w1 from the dominant spacing via FFT of the root cloud.
      2. Estimate w2 from the residuals.
      3. Refine both with Nelder-Mead.
    Returns (w1, w2, residual_rms).
    """
    pts = np.array([[r.real, r.imag] for r in roots])

    # -- step 1: dominant spacings from pair-difference histogram
    diffs = []
    for i,j in itertools.combinations(range(len(pts)), 2):
        d = pts[j]-pts[i]
        diffs.append(d)
    diffs = np.array(diffs)
    # cluster by angle: pick the two most common directions
    angles = np.arctan2(diffs[:,1], diffs[:,0]) % math.pi
    mags   = np.hypot(diffs[:,0], diffs[:,1])
    # filter near-zero
    mask = mags > 0.5
    angles, mags, diffs = angles[mask], mags[mask], diffs[mask]

    # histogram angles into 180 bins
    hist, edges = np.histogram(angles, bins=180, range=(0,math.pi))
    peak1 = np.argmax(hist)
    # mask out peak1 ± 10 bins to find peak2
    hist2 = hist.copy()
    hist2[max(0,peak1-10):min(180,peak1+10)] = 0
    peak2 = np.argmax(hist2)

    def median_in_bin(peak):
        lo = edges[max(0,peak-5)]; hi = edges[min(180,peak+5)]
        m = (angles >= lo) & (angles < hi)
        if not m.any(): return diffs[0]
        return diffs[m][np.argmin(mags[m])]

    d1 = median_in_bin(peak1)
    d2 = median_in_bin(peak2)
    w1_init = complex(d1[0], d1[1])
    w2_init = complex(d2[0], d2[1])

    # -- step 2: refine with Nelder-Mead
    pts_c = np.array(roots)

    def nearest_lattice_dist_sq(w1: complex, w2: complex) -> float:
        total = 0.0
        for r in pts_c:
            best = float('inf')
            for m in range(-4,5):
                for n in range(-4,5):
                    d = abs(r - m*w1 - n*w2)**2
                    if d < best: best = d
            total += best
        return total / len(pts_c)

    def objective(x):
        w1 = complex(x[0],x[1]); w2 = complex(x[2],x[3])
        if abs(w1) < 0.3 or abs(w2) < 0.3: return 1e9
        return nearest_lattice_dist_sq(w1, w2)

    x0 = [w1_init.real, w1_init.imag, w2_init.real, w2_init.imag]
    res = minimize(objective, x0, method='Nelder-Mead',
                   options={'maxiter':8000,'xatol':1e-5,'fatol':1e-8})
    w1 = complex(res.x[0], res.x[1])
    w2 = complex(res.x[2], res.x[3])
    rms = math.sqrt(res.fun)
    return w1, w2, rms

# ── Quasi-periodicity test ─────────────────────────────────────────────────
def test_quasi_periodicity(w1: complex, w2: complex,
                           probe_re=(-3.0,3.0), probe_im=(0.3,2.5),
                           n_probe=12) -> dict:
    """
    Sample F at a grid of probe points c away from branch cut and origin.
    For each generator wj compute ratio_j(c) = F(c+wj)/F(c).
    Fit  log(ratio_j(c)) = alpha_j * c + beta_j  (complex linear).
    Report fit residual RMS and the multiplier parameters alpha_j, beta_j.
    """
    re_pts = np.linspace(probe_re[0], probe_re[1], n_probe)
    im_pts = np.linspace(probe_im[0], probe_im[1], n_probe)
    probes = []
    for re in re_pts:
        for im in im_pts:
            c = complex(re, im)
            if not valid(c): continue
            probes.append(c)

    results = {}
    for label, wj in [('w1', w1), ('w2', w2)]:
        ratios, cs_used = [], []
        for c in probes:
            c2 = c + wj
            if not valid(c2): continue
            try:
                # Use log(F(c+w)/F(c)) = log(exp(H(c+w))-1) - log(exp(H(c))-1)
                # When |H| is large, F≈exp(H), so log(ratio)≈H(c+w)-H(c)
                # Use that directly to avoid overflow
                hc  = H(c)
                hc2 = H(c2)
                # safe F evaluation
                def safe_logF(h):
                    if h.real > 500:
                        return h   # log(exp(h)-1) ≈ h for large Re(h)
                    if h.real < -500:
                        return cmath.exp(h)  # log(exp(h)-1) ≈ exp(h)
                    val = cmath.exp(h) - 1.0
                    if abs(val) < 1e-12: return None
                    return cmath.log(val)
                lf  = safe_logF(hc)
                lf2 = safe_logF(hc2)
                if lf is None or lf2 is None: continue
                lr = lf2 - lf
                if not (math.isfinite(lr.real) and math.isfinite(lr.imag)): continue
            except Exception:
                continue
            ratios.append(lr)
            cs_used.append(c)

        if len(cs_used) < 4:
            results[label] = {'error': 'too few valid probes'}
            continue

        # fit log(ratio) = alpha*c + beta  via least squares
        # real and imag parts simultaneously
        A_mat = np.array([[c.real, -c.imag, 1, 0] for c in cs_used] +
                         [[c.imag,  c.real, 0, 1] for c in cs_used])
        b_vec = np.array([r.real for r in ratios] +
                         [r.imag for r in ratios])
        x, res_ls, rank, sv = np.linalg.lstsq(A_mat, b_vec, rcond=None)
        alpha = complex(x[0], x[1])
        beta  = complex(x[2], x[3])

        # residual
        predicted = [alpha*c + beta for c in cs_used]
        actual    = ratios
        resids    = [abs(p - a) for p,a in zip(predicted, actual)]
        rms_resid = float(np.sqrt(np.mean(np.array(resids)**2)))

        results[label] = {
            'alpha':      alpha,
            'beta':       beta,
            'rms_resid':  rms_resid,
            'n_probes':   len(cs_used),
            'is_quasi':   rms_resid < 0.15,   # threshold
        }
    return results

# ── Main ───────────────────────────────────────────────────────────────────
def main():
    lines = []
    def pr(s=""):
        print(s); lines.append(s)

    pr("=" * 64)
    pr("STAGE 1 — Zero scan  k = -4 … +4")
    pr("  Window: Re ∈ [-8, 8],  Im ∈ [-4, 4]")
    pr("=" * 64)

    all_roots: List[complex] = []
    per_k: dict[int, List[complex]] = {}
    for k in range(-4, 5):
        roots = scan_k(k)
        per_k[k] = roots
        all_roots.extend(roots)
        pr(f"  k={k:+d}  →  {len(roots):3d} roots")

    pr(f"\n  Total deduplicated roots: {len(all_roots)}")

    # save CSV
    csv_path = _DATA / "roots_wide.csv"
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['k','real','imag','abs_H'])
        for k, roots in per_k.items():
            for r in roots:
                w.writerow([k, f"{r.real:.14e}", f"{r.imag:.14e}",
                            f"{abs(Q(r,k)):.4e}"])
    pr(f"\n  CSV saved → {csv_path}")

    if len(all_roots) < 6:
        pr("\nToo few roots — aborting lattice fit."); return

    pr("\n" + "=" * 64)
    pr("STAGE 2a — Lattice fit to root cloud")
    pr("=" * 64)

    w1, w2, lattice_rms = fit_lattice(all_roots)
    pr(f"  w1 = {w1.real:+.6f} {w1.imag:+.6f}i   |w1| = {abs(w1):.5f}")
    pr(f"  w2 = {w2.real:+.6f} {w2.imag:+.6f}i   |w2| = {abs(w2):.5f}")
    pr(f"  Lattice fit RMS (root → nearest lattice point): {lattice_rms:.5f}")
    pr(f"  Im(w2)/Im(w1) = {w2.imag/w1.imag:.6f}  "
       f"(τ = w2/w1 = {(w2/w1).real:+.5f}{(w2/w1).imag:+.5f}i)")

    # Assess lattice quality
    if lattice_rms < 0.15:
        pr("  ✓ Root cloud fits a lattice well (RMS < 0.15)")
    elif lattice_rms < 0.40:
        pr("  ~ Moderate lattice fit — structure present but noisy")
    else:
        pr("  ✗ Poor lattice fit — roots do not form a clean lattice")

    pr("\n" + "=" * 64)
    pr("STAGE 2b — Quasi-periodicity test of F(c) = exp(H(c))-1")
    pr("  Testing:  F(c + wⱼ) / F(c)  =?  exp(αⱼ c + βⱼ)")
    pr("=" * 64)

    qp = test_quasi_periodicity(w1, w2)
    for label, r in qp.items():
        pr(f"\n  Generator {label}:")
        if 'error' in r:
            pr(f"    ERROR: {r['error']}"); continue
        pr(f"    α  = {r['alpha'].real:+.6f} {r['alpha'].imag:+.6f}i")
        pr(f"    β  = {r['beta'].real:+.6f}  {r['beta'].imag:+.6f}i")
        pr(f"    Residual RMS of log-ratio fit: {r['rms_resid']:.5f}")
        pr(f"    Probes used: {r['n_probes']}")
        if r['is_quasi']:
            pr("    ✓ QUASI-PERIODIC under this generator")
        else:
            pr("    ✗ NOT quasi-periodic (residual too large)")

    pr("\n" + "=" * 64)
    pr("SUMMARY")
    pr("=" * 64)
    both_quasi = all(r.get('is_quasi', False)
                     for r in qp.values() if 'error' not in r)
    if both_quasi and lattice_rms < 0.40:
        pr("  ★ F(c) appears to be a THETA-FUNCTION SECTION")
        pr("    on the fitted lattice Λ = Z·w1 + Z·w2.")
        pr("    This is the key structural condition for the")
        pr("    Bonnet pair connection via Nevanlinna theory.")
    elif lattice_rms < 0.40 and not both_quasi:
        pr("  ~ Lattice structure exists in zeros, but F is NOT")
        pr("    quasi-periodic — F is not a theta section.")
        pr("    The zero pattern may still be informative for")
        pr("    a MODIFIED function (e.g. F/theta_ref).")
    else:
        pr("  ✗ No clean lattice + quasi-periodicity structure found.")
        pr("    EncapsulatorP in current form does not generate")
        pr("    Bonnet pairs through the elliptic/theta channel.")

    pr("\n  Lattice parameters for Bonnet pair machinery:")
    pr(f"    τ = w2/w1 = {(w2/w1).real:+.6f}{(w2/w1).imag:+.6f}i")
    pr(f"    Im(τ) = {(w2/w1).imag:.6f}  "
       f"{'(in Bobenko range 0<Im<0.3547)' if 0 < (w2/w1).imag < 0.3547 else '(outside Bobenko rhombic range)'}")

    # save report
    rpt = _RPTS / "quasiperiod.txt"
    rpt.write_text("\n".join(lines))
    print(f"\nReport saved → {rpt}")

if __name__ == "__main__":
    main()
