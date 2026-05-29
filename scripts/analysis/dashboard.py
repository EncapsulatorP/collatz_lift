"""
Nevanlinna Lift v2 — Newton-Refined
=====================================
Replaces grid-threshold zero detection with:
  1. Candidate detection via |F̂| < threshold
  2. Newton refinement to |F̂| < 1e-8
  3. Deduplication with spatial tolerance
  4. Fixed T(r) using log(1 + |F̂|)  [Ahlfors–Shimizu form]
  5. Sector asymmetry index I2(r) = (N_right - N_left) / N_total
"""

import os
import sys as _sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
_sys.path.insert(0, os.path.join(_HERE, "..", "core"))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(_ROOT, ".mplcache"))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from collatz import (
    F_hat,
    F_hat_prime,
    G,
    G_prime,
    H_hat,
    H_hat_prime,
    I2_curve as _I2_curve,
    LN2,
    T_characteristic as _T_characteristic,
    find_roots as _find_roots,
    newton_refine as _newton_refine,
    sector_count as _sector_count,
)


def newton_refine(u0, max_iter=30, tol=1e-9):
    return _newton_refine(u0, max_iter=max_iter, step_tol=tol)


def find_roots(xlim=(-1.5, 1.5), ylim=(-12, 12),
               nx=250, ny=800,
               threshold=0.4, dedup_tol=0.08):
    return _find_roots(
        xlim=xlim,
        ylim=ylim,
        nx=nx,
        ny=ny,
        threshold=threshold,
        dedup_tol=dedup_tol,
        verbose=True,
    )


def sector_count(roots, r=None, boundary=LN2):
    return _sector_count(roots, r=r, boundary=boundary)


def T_characteristic(r_values, n_theta=1000):
    return _T_characteristic(r_values, n_theta=n_theta)


def I2_curve(roots, r_values, boundary=LN2):
    return _I2_curve(roots, r_values, boundary=boundary)


# ─── 6. Deficiency — N(r,a) for finite probe values ──────────────────────────

def find_a_points(a, xlim=(-1.5,1.5), ylim=(-12,12),
                  nx=200, ny=600, threshold=0.4, dedup_tol=0.08,
                  residual_tol=1e-6):
    """
    Find solutions of F̂(u) = a via Newton on F̂(u) − a.

    Three-gate acceptance:
      1. Newton step converged  (|step| < 1e-9)
      2. Post-Newton residual   |F̂(u) − a| < residual_tol   ← NEW
      3. Deduplication          min dist to existing roots > dedup_tol

    Gate 2 kills the fake δ(−1) population: candidates where Newton
    wandered to an overflow/flat region and stalled without actually
    landing on a.
    """
    def Fa(u): return F_hat(u) - a
    def dFa(u): return F_hat_prime(u)

    xs = np.linspace(*xlim, nx)
    ys = np.linspace(*ylim, ny)
    X, Y = np.meshgrid(xs, ys)
    U = (X + 1j*Y).ravel()

    fv = np.abs(Fa(U))
    candidates = U[fv < threshold]

    roots = []
    for u0 in candidates:
        u = complex(u0)
        converged = False
        for _ in range(30):
            try:
                fval  = Fa(u)
                dfval = dFa(u)
            except Exception:
                break
            if not (np.isfinite(fval) and np.isfinite(dfval)):
                break
            if abs(dfval) < 1e-13:
                break
            step = fval / dfval
            u   -= step
            if abs(step) < 1e-9:
                converged = True
                break

        if not converged:
            continue

        # Gate 2a: hard residual check — rejects overflow/stall false hits
        try:
            final_res = abs(F_hat(u) - a)
        except Exception:
            continue
        if not np.isfinite(final_res) or final_res > residual_tol:
            continue

        # Gate 2b: exp(H) floor guard — blocks the a=−1 clipping artifact.
        # F̂ = exp(Ĥ)−1 = a requires exp(Ĥ) = a+1.  For a=−1 this needs
        # exp(Ĥ)=0, analytically impossible.  Numerically the clip at −40
        # gives exp(−40)≈4e−18 so |F̂−(−1)|≈4e−18 passes residual_tol.
        # Reject any candidate where |exp(Ĥ)| < exp(−35).
        try:
            h_val = H_hat(u)
            exp_h_abs = abs(np.exp(complex(np.clip(h_val.real, -40, 40),
                                           h_val.imag)))
        except Exception:
            continue
        if exp_h_abs < np.exp(-35):
            continue   # numerically indistinguishable from 0 → reject

        # Gate 3: deduplication
        if not any(abs(u - ex) < dedup_tol for ex in roots):
            roots.append(u)

    return np.array(roots)


def deficiency_spectrum(a_values, r_values, T_vals, **kwargs):
    results = {}
    for a in a_values:
        label = str(a)
        pts = find_a_points(a, **kwargs)
        N_vals = np.array([np.sum(np.abs(pts) <= r) for r in r_values])
        T_safe = np.where(T_vals > 1e-10, T_vals, 1e-10)
        ratio  = N_vals / T_safe
        tail   = ratio[len(ratio)*3//4:]
        limsup = float(np.max(tail)) if len(tail) else 0.0
        delta  = max(0.0, 1.0 - limsup)
        results[label] = {"a": a, "N_vals": N_vals, "ratio": ratio,
                          "limsup": limsup, "delta": delta, "n_pts": len(pts)}
    return results


# ─── 7. Master plot ───────────────────────────────────────────────────────────

def run():
    print("Nevanlinna v2 — Newton-refined roots")
    print("="*52)

    # ── find roots ────────────────────────────────────────────
    print("  Finding zeros of F̂ (Newton)…")
    roots = find_roots(xlim=(-1.5, 1.5), ylim=(-12, 12),
                       nx=250, ny=800, threshold=0.4, dedup_tol=0.08)

    R_MAX  = min(np.max(np.abs(roots)) * 0.95, 4.0) if len(roots) else 3.0
    r_vals = np.linspace(0.2, R_MAX, 50)

    # ── T(r) ──────────────────────────────────────────────────
    print("  Computing T(r)…")
    T_vals = T_characteristic(r_vals, n_theta=1200)

    # ── I2(r) ────────────────────────────────────────────────
    print("  Computing I2(r) curve…")
    I2_vals, left_vals, right_vals = I2_curve(roots, r_vals)

    # ── deficiency spectrum ───────────────────────────────────
    print("  Computing deficiency spectrum…")
    a_probes = [0.0, 1.0, -1.0, 1j]
    defic = deficiency_spectrum(a_probes, r_vals, T_vals,
                                xlim=(-1.5,1.5), ylim=(-12,12),
                                nx=180, ny=500)

    # ── global sector count ───────────────────────────────────
    sc_all = sector_count(roots)
    print(f"\n  Roots: {sc_all['total']}  (left={sc_all['left']}, right={sc_all['right']})")
    print(f"  I2 (all roots) = {sc_all['I2']:.4f}")
    print(f"  T({R_MAX:.1f}) = {T_vals[-1]:.4f}")
    print("\n  Deficiency spectrum:")
    for k, d in defic.items():
        print(f"    δ(a={k:5s}) = {d['delta']:.4f}  (N={d['n_pts']} points, limsup={d['limsup']:.3f})")

    # ── layout ────────────────────────────────────────────────
    fig = plt.figure(figsize=(18, 13), facecolor="#0a0a0a")
    fig.suptitle(
        "Nevanlinna Lift v2 — Newton-Refined  |  Collatz Log-Plane",
        color="white", fontsize=13, y=0.98
    )
    gs = gridspec.GridSpec(3, 3, figure=fig,
                           hspace=0.45, wspace=0.38,
                           left=0.07, right=0.97, top=0.93, bottom=0.06)

    BG, GRID, TC = "#0a0a0a", "#222", "#cccccc"
    CYAN, ORG, RED, GRN, PURP = "#00e5ff", "#ff9800", "#ff5252", "#69ff47", "#ce93d8"

    def sax(ax, title, xl, yl):
        ax.set_facecolor(BG)
        ax.set_title(title, color=TC, fontsize=9, pad=5)
        ax.set_xlabel(xl, color=TC, fontsize=8)
        ax.set_ylabel(yl, color=TC, fontsize=8)
        ax.tick_params(colors=TC, labelsize=7)
        for sp in ax.spines.values(): sp.set_edgecolor("#444")
        ax.grid(True, color=GRID, lw=0.5)

    # Panel A — zero scatter
    ax = fig.add_subplot(gs[0, 0])
    re_r = np.real(roots);  im_r = np.imag(roots)
    lm = np.real(roots) < LN2
    ax.scatter(re_r[lm],  im_r[lm],  s=12, c=RED,  alpha=0.7, label=f"left  ({sc_all['left']})")
    ax.scatter(re_r[~lm], im_r[~lm], s=12, c=GRN,  alpha=0.7, label=f"right ({sc_all['right']})")
    ax.axvline(LN2, color="#ffeb3b", lw=1.2, ls="--", label=f"Re=ln2≈{LN2:.3f}")
    sax(ax, "Newton-Verified Zeros", "Re(u)", "Im(u)")
    ax.legend(fontsize=7, facecolor="#111", labelcolor=TC)
    ax.set_aspect("equal")

    # Panel B — T(r)
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(r_vals, T_vals, color=CYAN, lw=2, label="T(r)")
    ax.fill_between(r_vals, T_vals, alpha=0.12, color=CYAN)
    # log fit
    m = T_vals > 0.05
    if m.sum() > 4:
        c = np.polyfit(np.log(r_vals[m]+0.01), T_vals[m], 1)
        ax.plot(r_vals[m], np.polyval(c, np.log(r_vals[m]+0.01)),
                "--", color=ORG, lw=1.2, label=f"~{c[0]:.2f}·ln r")
    sax(ax, "Nevanlinna Characteristic  T(r)", "r", "T(r)")
    ax.legend(fontsize=7, facecolor="#111", labelcolor=TC)

    # Panel C — I2(r) curve  ← KEY DIAGNOSTIC
    ax = fig.add_subplot(gs[0, 2])
    ax.plot(r_vals, I2_vals, color=PURP, lw=2, label="I2(r)")
    ax.axhline(0, color="#fff", lw=0.7, ls="--", alpha=0.4, label="I2=0 (symmetric)")
    ax.fill_between(r_vals, I2_vals, 0, where=I2_vals < 0,
                    alpha=0.2, color=RED, label="left-biased")
    ax.fill_between(r_vals, I2_vals, 0, where=I2_vals > 0,
                    alpha=0.2, color=GRN, label="right-biased")
    sax(ax, "Sectoral Asymmetry Index  I2(r)", "r", "I2 = (N_R−N_L)/N_tot")
    ax.legend(fontsize=7, facecolor="#111", labelcolor=TC)
    ax.set_ylim(-1.05, 1.05)

    # Panel D — N_left, N_right vs r
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(r_vals, left_vals + right_vals, color="#e0e0e0", lw=1.8, label="N total")
    ax.plot(r_vals, left_vals,  color=RED, lw=1.5, ls="--", label="N_left")
    ax.plot(r_vals, right_vals, color=GRN, lw=1.5, ls=":",  label="N_right")
    sax(ax, "Sector Counting  N(r,0)", "r", "# zeros")
    ax.legend(fontsize=7, facecolor="#111", labelcolor=TC)

    # Panel E — N/T per sector
    ax = fig.add_subplot(gs[1, 1])
    T_s = np.where(T_vals > 1e-10, T_vals, 1e-10)
    ax.plot(r_vals, (left_vals+right_vals)/T_s, color="#e0e0e0", lw=1.8, label="N/T total")
    ax.plot(r_vals, left_vals/T_s,  color=RED, lw=1.5, ls="--", label="N_left/T")
    ax.plot(r_vals, right_vals/T_s, color=GRN, lw=1.5, ls=":",  label="N_right/T")
    ax.axhline(1.0, color="#fff", lw=0.8, ls="--", alpha=0.4)
    sax(ax, "Normalized Counting  N(r)/T(r)", "r", "ratio")
    ax.legend(fontsize=7, facecolor="#111", labelcolor=TC)

    # Panel F — deficiency bar chart
    ax = fig.add_subplot(gs[1, 2])
    keys   = [str(a) for a in a_probes] + ["inf"]
    labels = ["0", "1", "−1", "i", "∞"]
    d_inf  = {"delta": 1.0}   # entire → no poles
    d_vals_plot = [defic.get(k, d_inf)["delta"] for k in [str(a) for a in a_probes]] + [1.0]
    colors = [CYAN, ORG, RED, PURP, GRN]
    bars = ax.bar(labels, d_vals_plot, color=colors, edgecolor="#333", lw=0.8)
    ax.set_ylim(-0.05, 1.2)
    for bar, val in zip(bars, d_vals_plot):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.03,
                f"{val:.3f}", ha="center", color=TC, fontsize=8)
    sax(ax, "Deficiency Spectrum  δ(a)", "a", "δ(a)")

    # Panel G — heatmap (strip)
    ax = fig.add_subplot(gs[2, :2])
    nx_h, ny_h = 700, 280
    xh = np.linspace(-2.5, 2.5, nx_h)
    yh = np.linspace(-np.pi, np.pi, ny_h)
    Xh, Yh = np.meshgrid(xh, yh)
    logF = np.log(np.abs(F_hat(Xh + 1j*Yh)) + 1e-12)
    logF = np.clip(logF, -6, 8)
    im = ax.pcolormesh(Xh, Yh, logF, cmap="inferno", shading="auto", rasterized=True)
    # overlay Newton roots
    inside_strip = np.abs(np.imag(roots)) <= np.pi
    ax.scatter(np.real(roots[inside_strip]), np.imag(roots[inside_strip]),
               s=8, c="#00e5ff", alpha=0.6, zorder=5, label="Newton zeros")
    ax.axvline(LN2, color=CYAN, lw=1.2, ls="--", alpha=0.7, label=f"Re=ln2")
    plt.colorbar(im, ax=ax, label="log|F̂|", shrink=0.8)
    sax(ax, "Heatmap log|F̂(u)|  with Newton zeros overlaid", "Re(u)", "Im(u)")
    ax.legend(fontsize=8, facecolor="#111", labelcolor=TC)

    # Panel H — I2 interpretation text box
    ax = fig.add_subplot(gs[2, 2])
    ax.set_facecolor(BG)
    ax.axis("off")
    I2_final = I2_vals[-1] if len(I2_vals) else 0.0

    if abs(I2_final) > 0.1:
        case = f"Case A: I2 → {I2_final:.3f} ≠ 0\nReal asymmetry detected.\nSectoral deficiency is a genuine invariant."
        case_col = GRN
    elif abs(I2_final) < 0.05:
        case = f"Case B: I2 → {I2_final:.3f} ≈ 0\nLeft/right symmetry.\nPrevious asymmetry was numerical artifact."
        case_col = ORG
    else:
        case = f"Case C: I2 oscillates ({I2_final:.3f})\nQuasi-periodic structure.\nFurther radial analysis needed."
        case_col = PURP

    summary = (
        f"SUMMARY\n"
        f"{'─'*28}\n"
        f"True roots found:  {sc_all['total']}\n"
        f"Left (Re<ln2):     {sc_all['left']}\n"
        f"Right (Re≥ln2):    {sc_all['right']}\n"
        f"I2 (global):       {sc_all['I2']:.4f}\n"
        f"T({R_MAX:.1f}):          {T_vals[-1]:.4f}\n"
        f"δ(−1):             {defic[str(-1.0)]['delta']:.4f}\n"
        f"δ(∞):              1.0000\n\n"
        f"{case}"
    )
    ax.text(0.05, 0.95, summary, transform=ax.transAxes,
            color=TC, fontsize=9, va="top", ha="left",
            fontfamily="monospace",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#111", edgecolor=case_col, lw=1.5))

    out = os.path.join(_ROOT, "outputs", "figures", "dashboard.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\n  Saved → {out}")
    return out

if __name__ == "__main__":
    run()
