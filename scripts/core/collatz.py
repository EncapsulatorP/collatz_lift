#!/usr/bin/env python3
"""Compact Collatz/Nevanlinna utilities.

This module replaces the incomplete ``colltaz_nevanlinna.py`` helper with a
standalone implementation for:

- the lifted Collatz gate ``G``,
- the log-plane field ``F_hat``,
- Newton-refined zero finding,
- sector counts and the ``I2(r)`` asymmetry curve,
- a small robustness plot CLI.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Iterable, Sequence

import tempfile as _tempfile
os.environ.setdefault("MPLCONFIGDIR", os.path.join(_tempfile.gettempdir(), "mplcache"))

import matplotlib
import numpy as np

if not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")

import matplotlib.pyplot as plt


LN2 = float(np.log(2.0))
_EXP_CLIP = 40.0


def G(z: complex | np.ndarray) -> complex | np.ndarray:
    """Smooth Collatz gate on the exponential lift."""
    half_pi_z = 0.5 * np.pi * z
    sin_h = np.sin(half_pi_z)
    cos_h = np.cos(half_pi_z)
    return 0.5 * z * cos_h**2 + 0.5 * (3.0 * z + 1.0) * sin_h**2


def G_prime(z: complex | np.ndarray) -> complex | np.ndarray:
    """Analytic derivative of ``G``."""
    half_pi_z = 0.5 * np.pi * z
    sin_h = np.sin(half_pi_z)
    cos_h = np.cos(half_pi_z)
    sin_sq = sin_h**2
    cos_sq = cos_h**2
    return (
        0.5 * cos_sq
        - 0.5 * np.pi * z * sin_h * cos_h
        + 1.5 * sin_sq
        + 0.5 * np.pi * (3.0 * z + 1.0) * sin_h * cos_h
    )


def H_hat(u: complex | np.ndarray) -> complex | np.ndarray:
    return G(np.exp(u)) - u - LN2


def H_hat_prime(u: complex | np.ndarray) -> complex | np.ndarray:
    exp_u = np.exp(u)
    return G_prime(exp_u) * exp_u - 1.0


def _safe_exp(z: complex | np.ndarray) -> complex | np.ndarray:
    return np.exp(np.clip(np.real(z), -_EXP_CLIP, _EXP_CLIP) + 1j * np.imag(z))


def F_hat(u: complex | np.ndarray) -> complex | np.ndarray:
    return _safe_exp(H_hat(u)) - 1.0


def F_hat_prime(u: complex | np.ndarray) -> complex | np.ndarray:
    # Keep the derivative aligned with the clipped exponential used in F_hat.
    h = H_hat(u)
    return _safe_exp(h) * H_hat_prime(u)


def newton_refine(
    u0: complex,
    max_iter: int = 30,
    step_tol: float = 1e-9,
    residual_tol: float = 1e-7,
) -> complex | None:
    """Refine a candidate zero of ``F_hat`` with guarded Newton steps."""
    u = complex(u0)

    for _ in range(max_iter):
        with np.errstate(all="ignore"):
            f_val = complex(F_hat(u))
            df_val = complex(F_hat_prime(u))

        if not np.isfinite([f_val.real, f_val.imag, df_val.real, df_val.imag]).all():
            return None
        if abs(f_val) <= residual_tol:
            return u
        if abs(df_val) < 1e-13:
            return None

        step = f_val / df_val
        if not np.isfinite([step.real, step.imag]).all():
            return None

        u -= step
        if abs(step) <= step_tol:
            with np.errstate(all="ignore"):
                final_residual = abs(complex(F_hat(u)))
            if np.isfinite(final_residual) and final_residual <= residual_tol:
                return u
            return None

    with np.errstate(all="ignore"):
        final_residual = abs(complex(F_hat(u)))
    if np.isfinite(final_residual) and final_residual <= residual_tol:
        return u
    return None


def deduplicate_roots(roots: Iterable[complex], tol: float = 0.08) -> np.ndarray:
    unique: list[complex] = []
    for root in sorted((complex(z) for z in roots), key=lambda z: (z.real, z.imag)):
        if not any(abs(root - existing) < tol for existing in unique):
            unique.append(root)
    return np.asarray(unique, dtype=np.complex128)


def find_roots(
    xlim: tuple[float, float] = (-1.5, 1.5),
    ylim: tuple[float, float] = (-12.0, 12.0),
    nx: int = 250,
    ny: int = 800,
    threshold: float = 0.4,
    dedup_tol: float = 0.08,
    newton_tol: float = 1e-9,
    residual_tol: float = 1e-7,
    verbose: bool = False,
) -> np.ndarray:
    """Find zeros of ``F_hat`` from a coarse grid followed by Newton refinement."""
    xs = np.linspace(xlim[0], xlim[1], nx)
    ys = np.linspace(ylim[0], ylim[1], ny)
    x_grid, y_grid = np.meshgrid(xs, ys)
    seeds = (x_grid + 1j * y_grid).ravel()

    with np.errstate(all="ignore"):
        magnitudes = np.abs(F_hat(seeds))
    candidate_mask = np.isfinite(magnitudes) & (magnitudes < threshold)
    candidates = seeds[candidate_mask]

    if verbose:
        print(f"candidates (|F_hat| < {threshold}): {len(candidates)}")

    roots: list[complex] = []
    for u0 in candidates:
        root = newton_refine(u0, step_tol=newton_tol, residual_tol=residual_tol)
        if root is None:
            continue
        if not any(abs(root - existing) < dedup_tol for existing in roots):
            roots.append(root)

    if verbose:
        print(f"Newton-verified roots: {len(roots)}")

    return np.asarray(roots, dtype=np.complex128)


def sector_count(
    roots: Sequence[complex],
    r: float | None = None,
    boundary: float = LN2,
) -> dict[str, float | int]:
    """Split roots by the line ``Re(u) = boundary`` and compute ``I2``."""
    arr = np.asarray(roots, dtype=np.complex128)
    if arr.size == 0:
        return {"left": 0, "right": 0, "total": 0, "I2": 0.0}

    if r is not None:
        arr = arr[np.abs(arr) <= r]

    left = int(np.count_nonzero(np.real(arr) < boundary))
    right = int(arr.size - left)
    total = left + right
    i2 = float((right - left) / total) if total else 0.0
    return {"left": left, "right": right, "total": total, "I2": i2}


def T_characteristic(r_values: Sequence[float], n_theta: int = 1000) -> np.ndarray:
    """Ahlfors-Shimizu-style radial characteristic for ``F_hat``."""
    r_arr = np.asarray(r_values, dtype=float)
    theta = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    values = np.zeros(r_arr.shape, dtype=float)

    for idx, radius in enumerate(r_arr):
        u = radius * np.exp(1j * theta)
        with np.errstate(all="ignore"):
            fv = np.abs(F_hat(u))
        values[idx] = np.mean(np.log1p(fv))

    return values


def I2_curve(
    roots: Sequence[complex],
    r_values: Sequence[float],
    boundary: float = LN2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``I2(r)`` and left/right counts for a fixed root set."""
    r_arr = np.asarray(r_values, dtype=float)
    i2_vals = np.zeros(r_arr.shape, dtype=float)
    left_vals = np.zeros(r_arr.shape, dtype=float)
    right_vals = np.zeros(r_arr.shape, dtype=float)

    for idx, radius in enumerate(r_arr):
        counts = sector_count(roots, r=radius, boundary=boundary)
        i2_vals[idx] = float(counts["I2"])
        left_vals[idx] = int(counts["left"])
        right_vals[idx] = int(counts["right"])

    return i2_vals, left_vals, right_vals


def run_I2_curve(
    r_values: Sequence[float],
    x_window: tuple[float, float] = (-2.0, 2.0),
    y_window: tuple[float, float] = (-8.0, 8.0),
    nx: int = 320,
    ny: int = 640,
    candidate_threshold: float = 0.35,
    newton_tol: float = 1e-8,
    residual_tol: float = 1e-7,
    dedup_tol: float = 0.08,
    boundary: float = LN2,
    rescan_per_radius: bool = True,
    verbose: bool = False,
) -> dict[str, np.ndarray]:
    """Compute ``I2(r)`` and left/right counts across a radius grid."""
    r_arr = np.asarray(r_values, dtype=float)
    if r_arr.ndim != 1 or r_arr.size == 0:
        raise ValueError("r_values must be a non-empty 1D sequence")
    if np.any(r_arr <= 0):
        raise ValueError("all r_values must be positive")

    i2_vals: list[float] = []
    left_vals: list[int] = []
    right_vals: list[int] = []
    total_vals: list[int] = []

    full_roots: np.ndarray | None = None
    if not rescan_per_radius:
        full_roots = find_roots(
            xlim=x_window,
            ylim=y_window,
            nx=nx,
            ny=ny,
            threshold=candidate_threshold,
            dedup_tol=dedup_tol,
            newton_tol=newton_tol,
            residual_tol=residual_tol,
            verbose=verbose,
        )

    for radius in r_arr:
        if full_roots is None:
            xlim = (max(x_window[0], -radius), min(x_window[1], radius))
            ylim = (max(y_window[0], -radius), min(y_window[1], radius))
            roots = find_roots(
                xlim=xlim,
                ylim=ylim,
                nx=nx,
                ny=ny,
                threshold=candidate_threshold,
                dedup_tol=dedup_tol,
                newton_tol=newton_tol,
                residual_tol=residual_tol,
                verbose=verbose,
            )
        else:
            roots = full_roots

        counts = sector_count(roots, r=radius, boundary=boundary)
        i2_vals.append(float(counts["I2"]))
        left_vals.append(int(counts["left"]))
        right_vals.append(int(counts["right"]))
        total_vals.append(int(counts["total"]))

    return {
        "r": r_arr,
        "I2": np.asarray(i2_vals, dtype=float),
        "NL": np.asarray(left_vals, dtype=int),
        "NR": np.asarray(right_vals, dtype=int),
        "NT": np.asarray(total_vals, dtype=int),
    }


def rolling_mean(values: Sequence[float], w: int = 3) -> np.ndarray:
    """Trailing moving average with the same length as the input."""
    if w < 1:
        raise ValueError("window size must be at least 1")
    arr = np.asarray(values, dtype=float)
    out = np.full(arr.shape, np.nan, dtype=float)
    for idx in range(arr.size):
        start = max(0, idx - w + 1)
        out[idx] = np.mean(arr[start : idx + 1])
    return out


def robustness_panel(
    r_values: Sequence[float] | None = None,
    x_window: tuple[float, float] = (-2.0, 2.0),
    y_window: tuple[float, float] = (-8.0, 8.0),
    nx: int = 320,
    ny: int = 640,
    configs: Sequence[dict[str, float | str]] | None = None,
    boundary: float = LN2,
    rescan_per_radius: bool = True,
    save_path: str | Path | None = None,
    show: bool = False,
    verbose: bool = False,
) -> plt.Figure:
    """Plot the I2 robustness panel across several scan configurations."""
    if r_values is None:
        r_values = np.linspace(1.0, 8.0, 20)
    if configs is None:
        configs = (
            {"candidate_threshold": 0.20, "dedup_tol": 0.05, "label": "tight"},
            {"candidate_threshold": 0.35, "dedup_tol": 0.08, "label": "mid"},
            {"candidate_threshold": 0.50, "dedup_tol": 0.12, "label": "loose"},
        )

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ("#375e97", "#fb6542", "#3f681c")

    for idx, cfg in enumerate(configs):
        result = run_I2_curve(
            r_values=r_values,
            x_window=x_window,
            y_window=y_window,
            nx=nx,
            ny=ny,
            candidate_threshold=float(cfg["candidate_threshold"]),
            dedup_tol=float(cfg["dedup_tol"]),
            boundary=boundary,
            rescan_per_radius=rescan_per_radius,
            verbose=verbose,
        )
        color = colors[idx % len(colors)]
        smooth = rolling_mean(result["I2"], w=3)
        ax.plot(result["r"], result["I2"], color=color, alpha=0.25, linewidth=1.1)
        ax.plot(result["r"], smooth, color=color, linewidth=2.0, label=str(cfg["label"]))

    ax.axhline(0.0, linestyle="--", color="#666666", alpha=0.9)
    ax.set_xlabel("r")
    ax.set_ylabel("I2(r)")
    ax.set_title("Type 2 Asymmetry Robustness")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=160, bbox_inches="tight")

    if show:
        plt.show()

    return fig


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot a Collatz/Nevanlinna I2 robustness panel.")
    parser.add_argument("--r-min", type=float, default=1.0)
    parser.add_argument("--r-max", type=float, default=8.0)
    parser.add_argument("--r-count", type=int, default=20)
    parser.add_argument("--x-min", type=float, default=-2.0)
    parser.add_argument("--x-max", type=float, default=2.0)
    parser.add_argument("--y-min", type=float, default=-8.0)
    parser.add_argument("--y-max", type=float, default=8.0)
    parser.add_argument("--nx", type=int, default=320)
    parser.add_argument("--ny", type=int, default=640)
    parser.add_argument("--boundary", type=float, default=LN2)
    parser.add_argument(
        "--save",
        type=Path,
        default=Path("outputs/figures/robustness.png"),
        help="PNG output path.",
    )
    parser.add_argument("--show", action="store_true", help="Show the figure after rendering.")
    parser.add_argument(
        "--single-scan",
        action="store_true",
        help="Find roots once on the full window and reuse them for every radius.",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    r_values = np.linspace(args.r_min, args.r_max, args.r_count)
    fig = robustness_panel(
        r_values=r_values,
        x_window=(args.x_min, args.x_max),
        y_window=(args.y_min, args.y_max),
        nx=args.nx,
        ny=args.ny,
        boundary=args.boundary,
        rescan_per_radius=not args.single_scan,
        save_path=args.save,
        show=args.show,
        verbose=args.verbose,
    )
    plt.close(fig)
    print(f"Saved robustness panel to {args.save}")
    return 0


__all__ = [
    "F_hat",
    "F_hat_prime",
    "G",
    "G_prime",
    "H_hat",
    "H_hat_prime",
    "I2_curve",
    "LN2",
    "T_characteristic",
    "deduplicate_roots",
    "find_roots",
    "main",
    "newton_refine",
    "robustness_panel",
    "rolling_mean",
    "run_I2_curve",
    "sector_count",
]


if __name__ == "__main__":
    raise SystemExit(main())
