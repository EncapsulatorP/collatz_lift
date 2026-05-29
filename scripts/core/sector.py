#!/usr/bin/env python3
"""Stable sector-invariant utilities built on the repo's Newton-refined scans."""

from __future__ import annotations

import argparse
import os
import sys as _sys

_SCRIPTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_sys.path.insert(0, os.path.join(_SCRIPTS, "analysis"))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(_SCRIPTS, "..", ".mplcache"))

import matplotlib
import numpy as np

if not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")

import matplotlib.pyplot as plt

from collatz import LN2, find_roots, sector_count
from dashboard import find_a_points


def _value_points(
    a: complex,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    nx: int,
    ny: int,
    threshold: float,
    dedup_tol: float,
) -> np.ndarray:
    """Find Newton-refined solutions of F_hat(u)=a inside a scan window."""
    if abs(a) < 1e-14:
        return find_roots(
            xlim=xlim,
            ylim=ylim,
            nx=nx,
            ny=ny,
            threshold=threshold,
            dedup_tol=dedup_tol,
            verbose=False,
        )

    return find_a_points(
        a=a,
        xlim=xlim,
        ylim=ylim,
        nx=nx,
        ny=ny,
        threshold=threshold,
        dedup_tol=dedup_tol,
    )


def count_sector_roots_exact(
    a: complex,
    R: float,
    c: float = LN2,
    xlim: tuple[float, float] = (-1.5, 1.5),
    ylim: tuple[float, float] = (-12.0, 12.0),
    nx: int = 220,
    ny: int = 700,
    threshold: float = 0.4,
    dedup_tol: float = 0.08,
) -> tuple[int, int]:
    """
    Newton-refined numerical count of F_hat(u)=a in the left/right sectors.

    The function name is kept for compatibility with the existing file, but the
    implementation now follows the repo's actual stable approach: find the
    relevant a-points first, then count them by sector inside |u|<=R.
    """
    if R <= 0:
        raise ValueError("R must be positive.")

    points = _value_points(
        a=a,
        xlim=xlim,
        ylim=ylim,
        nx=nx,
        ny=ny,
        threshold=threshold,
        dedup_tol=dedup_tol,
    )
    counts = sector_count(points, r=R, boundary=c)
    return int(counts["left"]), int(counts["right"])


def precise_sector_invariant(
    a: complex,
    R: float,
    c: float = LN2,
    xlim: tuple[float, float] = (-1.5, 1.5),
    ylim: tuple[float, float] = (-12.0, 12.0),
    nx: int = 220,
    ny: int = 700,
    threshold: float = 0.4,
    dedup_tol: float = 0.08,
) -> float:
    """Return the Newton-refined Type 2 sector invariant at radius R."""
    n_left, n_right = count_sector_roots_exact(
        a=a,
        R=R,
        c=c,
        xlim=xlim,
        ylim=ylim,
        nx=nx,
        ny=ny,
        threshold=threshold,
        dedup_tol=dedup_tol,
    )
    total = n_left + n_right
    if total == 0:
        return 0.0
    return (n_right - n_left) / float(total)


def sector_invariant_curve(
    a: complex,
    r_max: float,
    c: float = LN2,
    n_points: int = 50,
    xlim: tuple[float, float] = (-1.5, 1.5),
    ylim: tuple[float, float] = (-12.0, 12.0),
    nx: int = 220,
    ny: int = 700,
    threshold: float = 0.4,
    dedup_tol: float = 0.08,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample I2(R,a) by reusing one Newton-refined point cloud."""
    if r_max <= 0:
        raise ValueError("r_max must be positive.")

    points = _value_points(
        a=a,
        xlim=xlim,
        ylim=ylim,
        nx=nx,
        ny=ny,
        threshold=threshold,
        dedup_tol=dedup_tol,
    )

    r_min = 0.2
    r_values = np.linspace(r_min, r_max, n_points)
    i2_values = np.zeros_like(r_values)
    left_values = np.zeros_like(r_values)
    right_values = np.zeros_like(r_values)

    for idx, radius in enumerate(r_values):
        counts = sector_count(points, r=radius, boundary=c)
        i2_values[idx] = float(counts["I2"])
        left_values[idx] = int(counts["left"])
        right_values[idx] = int(counts["right"])

    return r_values, i2_values, left_values, right_values


def plot_sector_invariant(
    a: complex,
    r_max: float,
    c: float = LN2,
    n_points: int = 50,
    xlim: tuple[float, float] = (-1.5, 1.5),
    ylim: tuple[float, float] = (-12.0, 12.0),
    nx: int = 220,
    ny: int = 700,
    threshold: float = 0.4,
    dedup_tol: float = 0.08,
    save_path: str | None = None,
    show: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Plot I2(R,a) from the repo's stable point-finding pipeline."""
    r_values, i2_values, left_values, right_values = sector_invariant_curve(
        a=a,
        r_max=r_max,
        c=c,
        n_points=n_points,
        xlim=xlim,
        ylim=ylim,
        nx=nx,
        ny=ny,
        threshold=threshold,
        dedup_tol=dedup_tol,
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(r_values, i2_values, color="#2563eb", linewidth=2.2, label="I2(R, a)")
    ax.axhline(0.0, color="#64748b", linestyle="--", alpha=0.8)
    ax.axvline(c, color="#94a3b8", linestyle=":", alpha=0.8, label=f"Re(u)=ln2={c:.3f}")
    ax.set_xlabel("Radius R")
    ax.set_ylabel("Sector invariant I2")
    ax.set_title(f"Sector invariant for F_hat(u) = {a}")
    ax.grid(alpha=0.3)
    ax.legend()

    info = (
        f"final counts: left={int(left_values[-1])}, right={int(right_values[-1])}\n"
        f"scan window: Re in [{xlim[0]}, {xlim[1]}], Im in [{ylim[0]}, {ylim[1]}]"
    )
    ax.text(
        0.98,
        0.03,
        info,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "#cbd5e1"},
    )

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return r_values, i2_values


def _parse_complex(raw: str) -> complex:
    return complex(raw.replace("i", "j"))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot the Newton-refined Type 2 sector invariant.")
    parser.add_argument("--a", type=_parse_complex, default=0.0, help="Target value a, for example 0, 1, -1, or 1j.")
    parser.add_argument("--r-max", type=float, default=4.0, help="Largest radius to sample.")
    parser.add_argument("--n-points", type=int, default=50)
    parser.add_argument("--boundary", type=float, default=LN2, help="Vertical split line Re(u)=boundary.")
    parser.add_argument("--x-min", type=float, default=-1.5)
    parser.add_argument("--x-max", type=float, default=1.5)
    parser.add_argument("--y-min", type=float, default=-12.0)
    parser.add_argument("--y-max", type=float, default=12.0)
    parser.add_argument("--nx", type=int, default=220)
    parser.add_argument("--ny", type=int, default=700)
    parser.add_argument("--threshold", type=float, default=0.4)
    parser.add_argument("--dedup-tol", type=float, default=0.08)
    parser.add_argument("--save", type=str, default=None, help="Optional PNG output path.")
    parser.add_argument("--no-show", action="store_true", help="Render without opening a window.")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    r_values, i2_values = plot_sector_invariant(
        a=args.a,
        r_max=args.r_max,
        c=args.boundary,
        n_points=args.n_points,
        xlim=(args.x_min, args.x_max),
        ylim=(args.y_min, args.y_max),
        nx=args.nx,
        ny=args.ny,
        threshold=args.threshold,
        dedup_tol=args.dedup_tol,
        save_path=args.save,
        show=not args.no_show,
    )
    print(f"Computed {len(r_values)} radii from {r_values[0]:.3f} to {r_values[-1]:.3f}")
    print(f"I2(R_max, a={args.a}) = {float(i2_values[-1]):.6f}")
    if args.save:
        print(f"Saved plot to {args.save}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
