#!/usr/bin/env python3
"""Perturbation-family comparison for the trimmed sector invariant I2^delta."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import tempfile as _tempfile
os.environ.setdefault("MPLCONFIGDIR", os.path.join(_tempfile.gettempdir(), "mplcache"))

import matplotlib
import numpy as np

if not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")

import matplotlib.pyplot as plt


LN2 = float(np.log(2.0))
EXP_CLIP = 40.0


# --------------------------------------------------
# Base gate and perturbations
# --------------------------------------------------

def G_base(z):
    c = np.cos(np.pi * z)
    return (z / 4.0) * (1.0 + c) + ((3.0 * z + 1.0) / 2.0) * (1.0 - c)


def dG_base(z):
    c = np.cos(np.pi * z)
    s = np.sin(np.pi * z)
    return (
        0.25 * (1.0 + c)
        + (z / 4.0) * (-np.pi * s)
        + 1.5 * (1.0 - c)
        + ((3.0 * z + 1.0) / 2.0) * (np.pi * s)
    )


def phi_sin(z):
    return np.sin(np.pi * z)


def dphi_sin(z):
    return np.pi * np.cos(np.pi * z)


def phi_cos(z):
    return np.cos(np.pi * z)


def dphi_cos(z):
    return -np.pi * np.sin(np.pi * z)


def phi_local(z):
    return z * np.exp(-z**2)


def dphi_local(z):
    return np.exp(-z**2) * (1.0 - 2.0 * z**2)


FAMILIES = [
    ("sin", phi_sin, dphi_sin),
    ("cos", phi_cos, dphi_cos),
    ("local", phi_local, dphi_local),
]


def make_gate(phi, dphi, eps):
    def G(z):
        return G_base(z) + eps * phi(z)

    def dG(z):
        return dG_base(z) + eps * dphi(z)

    return G, dG


# --------------------------------------------------
# Lift
# --------------------------------------------------

def safe_exp(z):
    return np.exp(np.clip(np.real(z), -EXP_CLIP, EXP_CLIP) + 1j * np.imag(z))


def make_F(G, dG, alpha=LN2):
    def H(u):
        exp_u = np.exp(u)
        return G(exp_u) - u - alpha

    def dH(u):
        exp_u = np.exp(u)
        return dG(exp_u) * exp_u - 1.0

    def F(u):
        return safe_exp(H(u)) - 1.0

    def dF(u):
        h = H(u)
        return safe_exp(h) * dH(u)

    return F, dF


# --------------------------------------------------
# Newton finder
# --------------------------------------------------

def newton_refine(u0, F, dF, max_iter=30, step_tol=1e-9, residual_tol=1e-7):
    u = complex(u0)

    for _ in range(max_iter):
        with np.errstate(all="ignore"):
            f = complex(F(u))
            df = complex(dF(u))

        if not np.isfinite([f.real, f.imag, df.real, df.imag]).all():
            return None
        if abs(f) <= residual_tol:
            return u
        if abs(df) < 1e-13:
            return None

        step = f / df
        if not np.isfinite([step.real, step.imag]).all():
            return None

        u -= step
        if abs(step) <= step_tol:
            with np.errstate(all="ignore"):
                final_residual = abs(complex(F(u)))
            if np.isfinite(final_residual) and final_residual <= residual_tol:
                return u
            return None

    with np.errstate(all="ignore"):
        final_residual = abs(complex(F(u)))
    if np.isfinite(final_residual) and final_residual <= residual_tol:
        return u
    return None


def find_roots(F, dF, xlim, ylim, nx=320, ny=640, threshold=0.35, dedup_tol=0.08):
    xs = np.linspace(*xlim, nx)
    ys = np.linspace(*ylim, ny)
    X, Y = np.meshgrid(xs, ys)
    U = (X + 1j * Y).ravel()

    with np.errstate(all="ignore"):
        magnitudes = np.abs(F(U))
    candidate_mask = np.isfinite(magnitudes) & (magnitudes < threshold)
    candidates = U[candidate_mask]

    roots = []
    for u0 in candidates:
        r = newton_refine(u0, F, dF)
        if r is None:
            continue
        if not (xlim[0] <= np.real(r) <= xlim[1] and ylim[0] <= np.imag(r) <= ylim[1]):
            continue
        if not any(abs(r - rr) < dedup_tol for rr in roots):
            roots.append(r)

    return np.asarray(roots, dtype=np.complex128)


# --------------------------------------------------
# Trimmed sector invariant I2^delta
# --------------------------------------------------

def sector_count_trimmed(roots, r=None, beta=LN2, delta=0.10):
    roots = np.asarray(roots, dtype=np.complex128)
    if r is not None:
        roots = roots[np.abs(roots) <= r]

    left_mask = np.real(roots) <= beta - delta
    right_mask = np.real(roots) >= beta + delta

    left = int(np.count_nonzero(left_mask))
    right = int(np.count_nonzero(right_mask))
    ignored = int(roots.size - left - right)
    total = left + right
    i2_delta = float((right - left) / total) if total else np.nan

    return {
        "left": left,
        "right": right,
        "ignored": ignored,
        "total": total,
        "I2_delta": i2_delta,
    }


def run_I2_delta_curve_for_gate(
    G,
    dG,
    r_values,
    x_window=(-2.0, 2.0),
    y_window=(-8.0, 8.0),
    beta=LN2,
    delta=0.10,
    nx=320,
    ny=640,
    threshold=0.35,
    dedup_tol=0.08,
):
    F, dF = make_F(G, dG)
    roots = find_roots(
        F,
        dF,
        xlim=x_window,
        ylim=y_window,
        nx=nx,
        ny=ny,
        threshold=threshold,
        dedup_tol=dedup_tol,
    )

    r_arr = np.asarray(r_values, dtype=float)
    out_i2 = np.zeros_like(r_arr)
    out_left = np.zeros_like(r_arr, dtype=int)
    out_right = np.zeros_like(r_arr, dtype=int)
    out_total = np.zeros_like(r_arr, dtype=int)
    out_ignored = np.zeros_like(r_arr, dtype=int)

    for idx, radius in enumerate(r_arr):
        cnt = sector_count_trimmed(roots, r=radius, beta=beta, delta=delta)
        out_i2[idx] = cnt["I2_delta"]
        out_left[idx] = cnt["left"]
        out_right[idx] = cnt["right"]
        out_total[idx] = cnt["total"]
        out_ignored[idx] = cnt["ignored"]

    return {
        "r": r_arr,
        "I2_delta": out_i2,
        "left": out_left,
        "right": out_right,
        "total": out_total,
        "ignored": out_ignored,
        "roots": roots,
    }


# --------------------------------------------------
# Family summary
# --------------------------------------------------

def sign_profile(values, tol=1e-9):
    arr = np.asarray(values, dtype=float)
    sign = np.zeros(arr.shape, dtype=int)
    sign[arr > tol] = 1
    sign[arr < -tol] = -1
    return sign


def max_deviation_info(r_values, curve, reference):
    diff = np.abs(curve - reference)
    valid = np.isfinite(diff)
    if not np.any(valid):
        return {"value": np.nan, "r": np.nan}
    idx = int(np.nanargmax(np.where(valid, diff, np.nan)))
    return {"value": float(diff[idx]), "r": float(r_values[idx])}


def summarize_family(name, family_results):
    base = family_results[0.0]
    r_values = base["r"]
    base_curve = base["I2_delta"]
    base_sign = sign_profile(base_curve)

    eps_values = sorted(family_results)
    stack = np.vstack([family_results[eps]["I2_delta"] for eps in eps_values])
    band_width = np.nanmax(stack, axis=0) - np.nanmin(stack, axis=0)

    per_eps = []
    for eps in eps_values:
        curve = family_results[eps]["I2_delta"]
        curve_sign = sign_profile(curve)
        valid = np.isfinite(curve) & np.isfinite(base_curve) & (base_sign != 0)
        sign_match_ratio = float(np.mean(curve_sign[valid] == base_sign[valid])) if np.any(valid) else 1.0
        deviation = max_deviation_info(r_values, curve, base_curve)
        per_eps.append(
            {
                "eps": float(eps),
                "sign_preserved": bool(sign_match_ratio == 1.0),
                "sign_match_ratio": sign_match_ratio,
                "max_deviation": deviation["value"],
                "r_at_max_deviation": deviation["r"],
                "mean_abs_deviation": float(np.nanmean(np.abs(curve - base_curve))),
            }
        )

    perturbed_rows = [row for row in per_eps if abs(row["eps"]) > 0.0]
    worst = max(perturbed_rows, key=lambda row: row["max_deviation"])

    return {
        "family": name,
        "sign_preserved": bool(all(row["sign_preserved"] for row in perturbed_rows)),
        "min_sign_match_ratio": float(min(row["sign_match_ratio"] for row in perturbed_rows)),
        "average_band": float(np.nanmean(band_width)),
        "max_deviation_from_unperturbed": float(worst["max_deviation"]),
        "eps_at_max_deviation": float(worst["eps"]),
        "r_at_max_deviation": float(worst["r_at_max_deviation"]),
        "per_eps": per_eps,
    }


def build_text_summary(summary_rows):
    lines = ["Option B Summary: I2^delta across perturbation families", ""]
    for row in summary_rows:
        status = "yes" if row["sign_preserved"] else "no"
        lines.append(
            f"{row['family']}: sign preservation={status}, "
            f"average band={row['average_band']:.4f}, "
            f"max deviation={row['max_deviation_from_unperturbed']:.4f} "
            f"(eps={row['eps_at_max_deviation']:+.2f}, r={row['r_at_max_deviation']:.2f})"
        )
    return "\n".join(lines)


# --------------------------------------------------
# Option B run
# --------------------------------------------------

def run_option_b(
    outdir=Path("outputs/runs/interference"),
    r_values=None,
    eps_values=None,
    x_window=(-2.0, 2.0),
    y_window=(-8.0, 8.0),
    beta=LN2,
    delta=0.10,
    nx=320,
    ny=640,
    threshold=0.35,
    dedup_tol=0.08,
    show=False,
):
    if r_values is None:
        r_values = np.linspace(1.0, 8.0, 20)
    if eps_values is None:
        eps_values = [-0.02, -0.01, 0.0, 0.01, 0.02]

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    family_results = {}
    summary_rows = []

    for name, phi, dphi in FAMILIES:
        family_results[name] = {}
        for eps in eps_values:
            G, dG = make_gate(phi, dphi, eps)
            family_results[name][float(eps)] = run_I2_delta_curve_for_gate(
                G,
                dG,
                r_values=r_values,
                x_window=x_window,
                y_window=y_window,
                beta=beta,
                delta=delta,
                nx=nx,
                ny=ny,
                threshold=threshold,
                dedup_tol=dedup_tol,
            )
        summary_rows.append(summarize_family(name, family_results[name]))

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), sharey=True)
    colors = {
        -0.02: "#7c3aed",
        -0.01: "#2563eb",
        0.0: "#111827",
        0.01: "#ea580c",
        0.02: "#dc2626",
    }

    summary_map = {row["family"]: row for row in summary_rows}
    for ax, (name, _, _) in zip(axes, FAMILIES):
        results = family_results[name]
        eps_order = sorted(results)
        stack = np.vstack([results[eps]["I2_delta"] for eps in eps_order])
        r = results[0.0]["r"]

        ax.fill_between(
            r,
            np.nanmin(stack, axis=0),
            np.nanmax(stack, axis=0),
            color="#93c5fd",
            alpha=0.22,
            label="perturbation band",
        )

        for eps in eps_order:
            curve = results[eps]["I2_delta"]
            lw = 2.4 if eps == 0.0 else 1.5
            alpha = 0.95 if eps == 0.0 else 0.85
            label = "eps=+0.00 (base)" if eps == 0.0 else f"eps={eps:+.2f}"
            ax.plot(r, curve, color=colors.get(eps, None), linewidth=lw, alpha=alpha, label=label)

        info = summary_map[name]
        ax.axhline(0.0, ls="--", c="#9ca3af", alpha=0.9, linewidth=1.0)
        ax.set_title(f"{name} family: $I_2^\\delta(r)$")
        ax.set_xlabel("r")
        ax.grid(alpha=0.3)
        ax.text(
            0.03,
            0.97,
            "\n".join(
                [
                    f"sign preserved: {'yes' if info['sign_preserved'] else 'no'}",
                    f"avg band: {info['average_band']:.3f}",
                    f"max dev: {info['max_deviation_from_unperturbed']:.3f}",
                ]
            ),
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=9,
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "#cbd5e1"},
        )

    axes[0].set_ylabel(r"$I_2^\delta(r)$")
    axes[-1].legend(loc="lower right", fontsize=8)
    fig.suptitle("Option B: Trimmed Sector Invariant Across Perturbation Families", fontsize=13, y=1.03)
    fig.tight_layout()

    figure_path = outdir / "option_b_i2_delta_families.png"
    fig.savefig(figure_path, dpi=170, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)

    curves_payload = {
        "config": {
            "r_values": [float(x) for x in np.asarray(r_values, dtype=float)],
            "eps_values": [float(x) for x in eps_values],
            "x_window": list(x_window),
            "y_window": list(y_window),
            "beta": float(beta),
            "delta": float(delta),
            "nx": int(nx),
            "ny": int(ny),
            "threshold": float(threshold),
            "dedup_tol": float(dedup_tol),
        },
        "families": {},
    }

    for name, results in family_results.items():
        curves_payload["families"][name] = {}
        for eps, data in results.items():
            curves_payload["families"][name][f"{eps:+.2f}"] = {
                "r": [float(x) for x in data["r"]],
                "I2_delta": [float(x) if np.isfinite(x) else None for x in data["I2_delta"]],
                "left": [int(x) for x in data["left"]],
                "right": [int(x) for x in data["right"]],
                "total": [int(x) for x in data["total"]],
                "ignored": [int(x) for x in data["ignored"]],
                "root_count": int(len(data["roots"])),
            }

    summary_text = build_text_summary(summary_rows)
    summary_path = outdir / "option_b_summary.txt"
    summary_json_path = outdir / "option_b_summary.json"
    curves_json_path = outdir / "option_b_curves.json"

    summary_path.write_text(summary_text + "\n", encoding="utf-8")
    summary_json_path.write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    curves_json_path.write_text(json.dumps(curves_payload, indent=2), encoding="utf-8")

    return {
        "figure_path": figure_path,
        "summary_path": summary_path,
        "summary_json_path": summary_json_path,
        "curves_json_path": curves_json_path,
        "summary_rows": summary_rows,
    }


def compare_perturbations(**kwargs):
    return run_option_b(**kwargs)


def parse_args():
    parser = argparse.ArgumentParser(description="Run Option B with I2^delta for the perturbation families.")
    parser.add_argument("--outdir", type=Path, default=Path("outputs/runs/interference"))
    parser.add_argument("--r-min", type=float, default=1.0)
    parser.add_argument("--r-max", type=float, default=8.0)
    parser.add_argument("--r-count", type=int, default=20)
    parser.add_argument("--delta", type=float, default=0.10)
    parser.add_argument("--x-min", type=float, default=-2.0)
    parser.add_argument("--x-max", type=float, default=2.0)
    parser.add_argument("--y-min", type=float, default=-8.0)
    parser.add_argument("--y-max", type=float, default=8.0)
    parser.add_argument("--nx", type=int, default=320)
    parser.add_argument("--ny", type=int, default=640)
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--dedup-tol", type=float, default=0.08)
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    result = run_option_b(
        outdir=args.outdir,
        r_values=np.linspace(args.r_min, args.r_max, args.r_count),
        x_window=(args.x_min, args.x_max),
        y_window=(args.y_min, args.y_max),
        delta=args.delta,
        nx=args.nx,
        ny=args.ny,
        threshold=args.threshold,
        dedup_tol=args.dedup_tol,
        show=args.show,
    )

    print(build_text_summary(result["summary_rows"]))
    print(f"\nWrote {result['figure_path']}")
    print(f"Wrote {result['summary_path']}")
    print(f"Wrote {result['summary_json_path']}")
    print(f"Wrote {result['curves_json_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
