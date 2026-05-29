#!/usr/bin/env python3
"""Lattice-guided continuation for the Collatz/Nevanlinna zero cloud.

This script turns the repo's current numerical findings into a forward search:

- load the saved root cloud from the zero scan,
- read the fitted lattice generators from the quasi-periodicity report,
- propose new candidate resonances by translating known roots along the fitted
  lattice directions,
- revalidate every proposal with the existing Newton solver for Q_k(c),
- summarize how the continued cloud behaves relative to the lattice and the
  upper/lower sector imbalance already observed in the repo.

The key design choice is deliberate: the report says the zero cloud has a
moderate lattice pattern, but F is not truly quasi-periodic. This script uses
the lattice only as a proposal mechanism and lets the analytic solver decide
what survives.
"""

from __future__ import annotations

import argparse
import cmath
import csv
import json
import math
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

_SCRIPTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys as _sys
_sys.path.insert(0, os.path.join(_SCRIPTS, "analysis"))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(_SCRIPTS, "..", ".mplcache"))

import matplotlib

if not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

from zero_scan import H, SectorSpec, angle_in_sector, newton_refine, valid_on_principal_log_sheet


DEFAULT_W1 = complex(0.713112, 0.163858)
DEFAULT_W2 = complex(-1.276774, 0.126781)
DEFAULT_TAU = DEFAULT_W2 / DEFAULT_W1

UPPER_SECTOR = SectorSpec(label="upper", start_deg=0.0, end_deg=180.0)
LOWER_SECTOR = SectorSpec(label="lower", start_deg=-180.0, end_deg=0.0)


@dataclass(frozen=True)
class RootPoint:
    z: complex
    k: int
    residual: float
    source: str
    generation: int


def _complex_from_groups(match: re.Match[str], real_group: int, imag_group: int) -> complex:
    return complex(float(match.group(real_group)), float(match.group(imag_group)))


def parse_quasi_report(path: Path) -> dict[str, object]:
    text = path.read_text(encoding="utf-8")

    w1_match = re.search(r"w1\s*=\s*([+-]?\d+(?:\.\d+)?)\s*([+-]\d+(?:\.\d+)?)i", text)
    w2_match = re.search(r"w2\s*=\s*([+-]?\d+(?:\.\d+)?)\s*([+-]\d+(?:\.\d+)?)i", text)
    tau_match = re.search(r"w2/w1\s*=\s*([+-]?\d+(?:\.\d+)?)\s*([+-]\d+(?:\.\d+)?)i", text)
    rms_match = re.search(r"Lattice fit RMS .*:\s*([0-9.]+)", text)
    q1_match = re.search(r"Generator w1:.*?Residual RMS of log-ratio fit:\s*([0-9.]+)", text, re.S)
    q2_match = re.search(r"Generator w2:.*?Residual RMS of log-ratio fit:\s*([0-9.]+)", text, re.S)

    w1 = _complex_from_groups(w1_match, 1, 2) if w1_match else DEFAULT_W1
    w2 = _complex_from_groups(w2_match, 1, 2) if w2_match else DEFAULT_W2
    tau = _complex_from_groups(tau_match, 1, 2) if tau_match else w2 / w1

    return {
        "path": str(path),
        "w1": w1,
        "w2": w2,
        "tau": tau,
        "lattice_rms_reported": float(rms_match.group(1)) if rms_match else None,
        "quasi_residual_w1": float(q1_match.group(1)) if q1_match else None,
        "quasi_residual_w2": float(q2_match.group(1)) if q2_match else None,
    }


def load_seed_roots(path: Path) -> list[RootPoint]:
    roots: list[RootPoint] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            z = complex(float(row["real"]), float(row["imag"]))
            roots.append(
                RootPoint(
                    z=z,
                    k=int(row["k"]),
                    residual=float(row.get("abs_residual", 0.0)),
                    source="seed",
                    generation=0,
                )
            )
    return roots


def auto_window(roots: Iterable[RootPoint], w1: complex, w2: complex, generations: int) -> tuple[float, float, float, float]:
    zs = np.asarray([root.z for root in roots], dtype=np.complex128)
    if zs.size == 0:
        raise ValueError("Need at least one seed root to build a search window")
    padding = max(abs(w1), abs(w2)) * max(generations, 1) * 1.4 + 0.4
    return (
        float(np.min(zs.real) - padding),
        float(np.max(zs.real) + padding),
        float(np.min(zs.imag) - padding),
        float(np.max(zs.imag) + padding),
    )


def within_window(z: complex, window: tuple[float, float, float, float]) -> bool:
    xmin, xmax, ymin, ymax = window
    return xmin <= z.real <= xmax and ymin <= z.imag <= ymax


def near_any(z: complex, roots: Iterable[RootPoint], tol: float) -> bool:
    return any(abs(z - root.z) < tol for root in roots)


def estimate_k(z: complex) -> int | None:
    try:
        h = H(z)
    except Exception:
        return None
    if not np.isfinite([h.real, h.imag]).all():
        return None
    return int(round(h.imag / (2.0 * math.pi)))


def refine_candidate(seed: complex, k_span: int = 1) -> tuple[complex, int, float] | None:
    k_center = estimate_k(seed)
    if k_center is None:
        return None

    best: tuple[complex, int, float] | None = None
    for k in range(k_center - k_span, k_center + k_span + 1):
        z_star, residual = newton_refine(seed, k)
        if z_star is None or not valid_on_principal_log_sheet(z_star):
            continue
        if not math.isfinite(residual):
            continue
        k_exact = estimate_k(z_star)
        if k_exact is None:
            continue
        record = (z_star, k_exact, float(residual))
        if best is None or record[2] < best[2]:
            best = record
    return best


def translation_steps(w1: complex, w2: complex, include_diagonals: bool = True) -> list[complex]:
    steps = [w1, -w1, w2, -w2]
    if include_diagonals:
        steps.extend([w1 + w2, w1 - w2, -w1 + w2, -w1 - w2])
    return steps


def continue_roots(
    seed_roots: list[RootPoint],
    w1: complex,
    w2: complex,
    window: tuple[float, float, float, float],
    generations: int,
    candidate_tol: float,
    dedup_tol: float,
    k_span: int,
    include_diagonals: bool = True,
) -> tuple[list[RootPoint], dict[int, int]]:
    all_roots = list(seed_roots)
    frontier = list(seed_roots)
    generation_counts: dict[int, int] = {}
    steps = translation_steps(w1, w2, include_diagonals=include_diagonals)

    for generation in range(1, generations + 1):
        proposed: list[RootPoint] = []
        for root in frontier:
            for step in steps:
                guess = root.z + step
                if not valid_on_principal_log_sheet(guess):
                    continue
                if not within_window(guess, window):
                    continue
                if near_any(guess, all_roots, candidate_tol) or near_any(guess, proposed, candidate_tol):
                    continue

                refined = refine_candidate(guess, k_span=k_span)
                if refined is None:
                    continue

                z_star, k, residual = refined
                if not within_window(z_star, window):
                    continue
                if near_any(z_star, all_roots, dedup_tol) or near_any(z_star, proposed, dedup_tol):
                    continue

                proposed.append(
                    RootPoint(
                        z=z_star,
                        k=k,
                        residual=residual,
                        source="continued",
                        generation=generation,
                    )
                )

        generation_counts[generation] = len(proposed)
        all_roots.extend(proposed)
        frontier = proposed
        if not frontier:
            break

    return sorted(all_roots, key=lambda root: (root.generation, root.k, root.z.real, root.z.imag)), generation_counts


def choose_origin(roots: Iterable[RootPoint], w1: complex, w2: complex, grid_size: int = 41) -> complex:
    roots = list(roots)
    if not roots:
        raise ValueError("Need at least one root to choose a lattice origin")

    base = roots[0].z
    best_origin = base
    best_rms = float("inf")

    for a in np.linspace(0.0, 1.0, grid_size):
        for b in np.linspace(0.0, 1.0, grid_size):
            origin = base + a * w1 + b * w2
            score = rms(lattice_errors(roots, origin, w1, w2))
            if score < best_rms:
                best_rms = score
                best_origin = origin

    return best_origin


def lattice_coordinates(z: complex, origin: complex, w1: complex, w2: complex) -> tuple[int, int, complex, float]:
    basis = np.array([[w1.real, w2.real], [w1.imag, w2.imag]], dtype=float)
    vec = np.array([z.real - origin.real, z.imag - origin.imag], dtype=float)
    coeffs = np.linalg.solve(basis, vec)
    n1, n2 = int(round(coeffs[0])), int(round(coeffs[1]))
    lattice_point = origin + n1 * w1 + n2 * w2
    return n1, n2, lattice_point, abs(z - lattice_point)


def lattice_errors(roots: Iterable[RootPoint], origin: complex, w1: complex, w2: complex) -> np.ndarray:
    return np.asarray([lattice_coordinates(root.z, origin, w1, w2)[3] for root in roots], dtype=float)


def lattice_points_in_window(
    origin: complex,
    w1: complex,
    w2: complex,
    window: tuple[float, float, float, float],
    margin: int = 2,
) -> list[complex]:
    xmin, xmax, ymin, ymax = window
    basis = np.array([[w1.real, w2.real], [w1.imag, w2.imag]], dtype=float)
    inv_basis = np.linalg.inv(basis)
    corners = np.array(
        [
            [xmin - origin.real, ymin - origin.imag],
            [xmin - origin.real, ymax - origin.imag],
            [xmax - origin.real, ymin - origin.imag],
            [xmax - origin.real, ymax - origin.imag],
        ],
        dtype=float,
    )
    coeffs = corners @ inv_basis.T
    n1_min = math.floor(np.min(coeffs[:, 0])) - margin
    n1_max = math.ceil(np.max(coeffs[:, 0])) + margin
    n2_min = math.floor(np.min(coeffs[:, 1])) - margin
    n2_max = math.ceil(np.max(coeffs[:, 1])) + margin

    points: list[complex] = []
    for n1 in range(n1_min, n1_max + 1):
        for n2 in range(n2_min, n2_max + 1):
            point = origin + n1 * w1 + n2 * w2
            if within_window(point, window):
                points.append(point)
    return points


def sector_imbalance(roots: Iterable[RootPoint]) -> list[dict[str, float | int]]:
    by_k: dict[int, list[RootPoint]] = defaultdict(list)
    for root in roots:
        by_k[root.k].append(root)

    rows: list[dict[str, float | int]] = []
    for k in sorted(by_k):
        upper = 0
        lower = 0
        for root in by_k[k]:
            angle_deg = math.degrees(cmath.phase(root.z))
            if angle_in_sector(angle_deg, UPPER_SECTOR):
                upper += 1
            elif angle_in_sector(angle_deg, LOWER_SECTOR):
                lower += 1
        total = upper + lower
        rows.append(
            {
                "k": k,
                "upper": upper,
                "lower": lower,
                "difference": upper - lower,
                "normalized_difference": (upper - lower) / total if total else 0.0,
            }
        )
    return rows


def rms(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(values**2)))


def counts_by_k(roots: Iterable[RootPoint]) -> dict[int, int]:
    counter = Counter(root.k for root in roots)
    return dict(sorted(counter.items()))


def summary_payload(
    roots: list[RootPoint],
    report: dict[str, object],
    generation_counts: dict[int, int],
    origin: complex,
    seed_csv: Path,
) -> dict[str, object]:
    seed_roots = [root for root in roots if root.source == "seed"]
    continued_roots = [root for root in roots if root.source == "continued"]
    seed_errors = lattice_errors(seed_roots, origin, report["w1"], report["w2"])
    all_errors = lattice_errors(roots, origin, report["w1"], report["w2"])

    return {
        "seed_csv": str(seed_csv),
        "report": {
            "path": report["path"],
            "w1": {"real": report["w1"].real, "imag": report["w1"].imag},
            "w2": {"real": report["w2"].real, "imag": report["w2"].imag},
            "tau": {"real": report["tau"].real, "imag": report["tau"].imag},
            "lattice_rms_reported": report["lattice_rms_reported"],
            "quasi_residual_w1": report["quasi_residual_w1"],
            "quasi_residual_w2": report["quasi_residual_w2"],
        },
        "origin": {"real": origin.real, "imag": origin.imag},
        "counts": {
            "seed": len(seed_roots),
            "continued": len(continued_roots),
            "total": len(roots),
            "by_generation": generation_counts,
            "seed_by_k": counts_by_k(seed_roots),
            "all_by_k": counts_by_k(roots),
        },
        "lattice_error": {
            "seed_rms": rms(seed_errors),
            "continued_rms": rms(lattice_errors(continued_roots, origin, report["w1"], report["w2"])),
            "all_rms": rms(all_errors),
        },
        "sector_imbalance": {
            "seed": sector_imbalance(seed_roots),
            "all": sector_imbalance(roots),
        },
    }


def write_roots_csv(path: Path, roots: Iterable[RootPoint], origin: complex, w1: complex, w2: complex) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "source",
                "generation",
                "k",
                "real",
                "imag",
                "abs_residual",
                "arg_deg",
                "lattice_n1",
                "lattice_n2",
                "lattice_error",
            ]
        )
        for root in roots:
            n1, n2, _, error = lattice_coordinates(root.z, origin, w1, w2)
            writer.writerow(
                [
                    root.source,
                    root.generation,
                    root.k,
                    f"{root.z.real:.16e}",
                    f"{root.z.imag:.16e}",
                    f"{root.residual:.6e}",
                    f"{math.degrees(cmath.phase(root.z)):.10f}",
                    n1,
                    n2,
                    f"{error:.8f}",
                ]
            )


def style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor("#0b1220")
    ax.tick_params(colors="#d6deeb", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#5d677a")
    ax.grid(color="#23304a", alpha=0.35, linewidth=0.6)


def plot_dashboard(
    roots: list[RootPoint],
    report: dict[str, object],
    generation_counts: dict[int, int],
    origin: complex,
    window: tuple[float, float, float, float],
    save_path: Path,
    show: bool,
) -> None:
    seeds = [root for root in roots if root.source == "seed"]
    continued = [root for root in roots if root.source == "continued"]
    lattice_points = lattice_points_in_window(origin, report["w1"], report["w2"], window)

    fig = plt.figure(figsize=(17, 10), facecolor="#050814")
    gs = gridspec.GridSpec(
        2,
        3,
        figure=fig,
        height_ratios=[1.35, 1.0],
        width_ratios=[1.2, 1.0, 0.9],
        hspace=0.30,
        wspace=0.24,
        left=0.05,
        right=0.97,
        top=0.92,
        bottom=0.08,
    )

    ax_map = fig.add_subplot(gs[0, :])
    ax_imb = fig.add_subplot(gs[1, 0])
    ax_hist = fig.add_subplot(gs[1, 1])
    ax_text = fig.add_subplot(gs[1, 2])

    for ax in (ax_map, ax_imb, ax_hist):
        style_axis(ax)

    norm = Normalize(vmin=min(root.k for root in roots), vmax=max(root.k for root in roots))
    cmap = plt.cm.turbo

    if lattice_points:
        ax_map.scatter(
            [p.real for p in lattice_points],
            [p.imag for p in lattice_points],
            s=18,
            color="#4dd0e1",
            alpha=0.12,
            linewidths=0,
            label="fitted lattice",
        )

    ax_map.axhline(0.0, color="#6b7280", alpha=0.35, linewidth=0.9)
    ax_map.axvline(0.0, color="#6b7280", alpha=0.35, linewidth=0.9)
    ax_map.plot([window[0], 0.0], [0.0, 0.0], color="#020617", linewidth=2.2, alpha=0.95)

    ax_map.scatter(
        [root.z.real for root in seeds],
        [root.z.imag for root in seeds],
        s=92,
        facecolors="none",
        edgecolors=[cmap(norm(root.k)) for root in seeds],
        linewidths=1.7,
        label="seed roots",
    )

    if continued:
        sizes = [38 + 14 * root.generation for root in continued]
        ax_map.scatter(
            [root.z.real for root in continued],
            [root.z.imag for root in continued],
            s=sizes,
            c=[root.k for root in continued],
            cmap=cmap,
            norm=norm,
            edgecolors="#d9f99d",
            linewidths=0.25,
            alpha=0.95,
            label="continued roots",
        )

    ax_map.quiver(
        [origin.real, origin.real],
        [origin.imag, origin.imag],
        [report["w1"].real, report["w2"].real],
        [report["w1"].imag, report["w2"].imag],
        angles="xy",
        scale_units="xy",
        scale=1.0,
        color=["#8b5cf6", "#22d3ee"],
        width=0.0045,
        alpha=0.95,
    )
    ax_map.scatter([origin.real], [origin.imag], s=80, color="#f8fafc", edgecolors="#111827", linewidths=0.8)

    ax_map.set_xlim(window[0], window[1])
    ax_map.set_ylim(window[2], window[3])
    ax_map.set_xlabel("Re(c)", color="#d6deeb")
    ax_map.set_ylabel("Im(c)", color="#d6deeb")
    ax_map.set_title(
        "Finding-Driven Resonance Continuation: lattice proposals, Newton-validated roots",
        color="#f8fafc",
        fontsize=13,
        pad=10,
    )

    legend_items = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="none", markeredgecolor="#e5e7eb", markersize=8, lw=0, label="seed roots"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#38bdf8", markeredgecolor="#d9f99d", markersize=8, lw=0, label="continued roots"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#4dd0e1", alpha=0.25, markersize=7, lw=0, label="fitted lattice"),
        Line2D([0], [0], color="#8b5cf6", lw=2, label="w1"),
        Line2D([0], [0], color="#22d3ee", lw=2, label="w2"),
    ]
    ax_map.legend(handles=legend_items, loc="upper right", frameon=True, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

    seed_imbalance = {row["k"]: row["normalized_difference"] for row in sector_imbalance(seeds)}
    all_imbalance = {row["k"]: row["normalized_difference"] for row in sector_imbalance(roots)}
    ks = sorted(set(seed_imbalance) | set(all_imbalance))
    ax_imb.plot(ks, [seed_imbalance.get(k, np.nan) for k in ks], color="#f59e0b", linewidth=2.0, marker="o", label="seed")
    ax_imb.plot(ks, [all_imbalance.get(k, np.nan) for k in ks], color="#22c55e", linewidth=2.2, marker="o", label="continued")
    ax_imb.axhline(0.0, color="#94a3b8", linestyle="--", alpha=0.55)
    ax_imb.set_title("Upper/Lower Sector Imbalance by k", color="#f8fafc", fontsize=11)
    ax_imb.set_xlabel("k", color="#d6deeb")
    ax_imb.set_ylabel("(upper - lower) / total", color="#d6deeb")
    ax_imb.legend(frameon=True, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

    seed_errors = lattice_errors(seeds, origin, report["w1"], report["w2"])
    all_errors = lattice_errors(roots, origin, report["w1"], report["w2"])
    bins = np.linspace(0.0, max(np.max(all_errors), 0.4), 18) if all_errors.size else np.linspace(0.0, 0.4, 18)
    ax_hist.hist(seed_errors, bins=bins, color="#38bdf8", alpha=0.55, label=f"seed RMS={rms(seed_errors):.3f}")
    ax_hist.hist(all_errors, bins=bins, color="#f472b6", alpha=0.45, label=f"all RMS={rms(all_errors):.3f}")
    ax_hist.set_title("Distance to Nearest Fitted Lattice Node", color="#f8fafc", fontsize=11)
    ax_hist.set_xlabel("lattice mismatch", color="#d6deeb")
    ax_hist.set_ylabel("count", color="#d6deeb")
    ax_hist.legend(frameon=True, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

    ax_text.set_facecolor("#08111f")
    ax_text.axis("off")
    lines = [
        "Applied Findings",
        "",
        f"seed roots:      {len(seeds)}",
        f"new roots:       {len(continued)}",
        f"generations:     {max(generation_counts) if generation_counts else 0}",
        f"tau:             {report['tau'].real:+.4f}{report['tau'].imag:+.4f}i",
        f"w1:              {report['w1'].real:+.4f}{report['w1'].imag:+.4f}i",
        f"w2:              {report['w2'].real:+.4f}{report['w2'].imag:+.4f}i",
        "",
        "Interpretation",
        "",
        "The fitted lattice is used only to",
        "propose continuations.",
        "",
        "Every point shown as continued was",
        "accepted by Newton refinement of Q_k,",
        "which respects the report's warning",
        "that F is not a genuine theta section.",
        "",
        f"reported lattice RMS: {report['lattice_rms_reported']!s}",
        f"reported quasi RMS w1: {report['quasi_residual_w1']!s}",
        f"reported quasi RMS w2: {report['quasi_residual_w2']!s}",
    ]
    ax_text.text(
        0.03,
        0.97,
        "\n".join(lines),
        va="top",
        ha="left",
        color="#d6deeb",
        fontsize=10,
        family="monospace",
        linespacing=1.35,
    )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def resolve_default_seed_csv() -> Path:
    candidates = [
        Path("roots_all (1).csv"),
        Path("roots_all.csv"),
        Path("outputs/zero_scan/roots_all.csv"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Could not find a root CSV. Pass --seed-csv explicitly or place roots_all.csv in the workspace."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Use the existing lattice fit as a candidate generator for new resonances.")
    parser.add_argument("--seed-csv", type=Path, default=None, help="CSV with columns k,real,imag,abs_residual.")
    parser.add_argument("--report", type=Path, default=Path("reports/quasiperiod.txt"), help="Existing quasi-periodicity report.")
    parser.add_argument("--outdir", type=Path, default=Path("outputs/runs/resonance"))
    parser.add_argument("--generations", type=int, default=1, help="How many continuation rounds to run.")
    parser.add_argument("--candidate-tol", type=float, default=0.16, help="Prune guesses close to known roots before Newton.")
    parser.add_argument("--dedup-tol", type=float, default=1e-6, help="Deduplicate refined roots.")
    parser.add_argument("--k-span", type=int, default=1, help="Try k_est +/- k_span when refining a candidate.")
    parser.add_argument("--xmin", type=float, default=None)
    parser.add_argument("--xmax", type=float, default=None)
    parser.add_argument("--ymin", type=float, default=None)
    parser.add_argument("--ymax", type=float, default=None)
    parser.add_argument("--no-diagonals", action="store_true", help="Disable diagonal lattice steps w1 +/- w2.")
    parser.add_argument("--show", action="store_true", help="Display the plot window after saving.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    seed_csv = args.seed_csv or resolve_default_seed_csv()
    report = parse_quasi_report(args.report)
    seeds = load_seed_roots(seed_csv)

    if args.xmin is None or args.xmax is None or args.ymin is None or args.ymax is None:
        window = auto_window(seeds, report["w1"], report["w2"], args.generations)
    else:
        window = (args.xmin, args.xmax, args.ymin, args.ymax)

    roots, generation_counts = continue_roots(
        seed_roots=seeds,
        w1=report["w1"],
        w2=report["w2"],
        window=window,
        generations=args.generations,
        candidate_tol=args.candidate_tol,
        dedup_tol=args.dedup_tol,
        k_span=args.k_span,
        include_diagonals=not args.no_diagonals,
    )
    origin = choose_origin(seeds, report["w1"], report["w2"])

    roots_csv = args.outdir / "continued_roots.csv"
    summary_json = args.outdir / "summary.json"
    figure_png = args.outdir / "resonance.png"

    write_roots_csv(roots_csv, roots, origin, report["w1"], report["w2"])
    payload = summary_payload(roots, report, generation_counts, origin, seed_csv)
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    plot_dashboard(roots, report, generation_counts, origin, window, figure_png, show=args.show)

    print(f"Seed CSV: {seed_csv}")
    print(
        f"Window: Re in [{window[0]:+.3f}, {window[1]:+.3f}], "
        f"Im in [{window[2]:+.3f}, {window[3]:+.3f}]"
    )
    print(f"Seed roots: {sum(1 for root in roots if root.source == 'seed')}")
    print(f"Continued roots: {sum(1 for root in roots if root.source == 'continued')}")
    if generation_counts:
        print("By generation:")
        for generation in sorted(generation_counts):
            print(f"  gen {generation}: {generation_counts[generation]}")
    print(f"Wrote {roots_csv}")
    print(f"Wrote {summary_json}")
    print(f"Wrote {figure_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
