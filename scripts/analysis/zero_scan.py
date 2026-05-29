#!/usr/bin/env python3
"""
Numerical zero-set explorer for the lifted Collatz closure identity.

We study either
    H(c) = G(c) * Log(c) - log(2)
or the level family
    Q_k(c) = H(c) - 2*pi*i*k
whose zeros correspond to the lifted resonance set of
    F(c) = exp(H(c)) - 1.

Features
--------
- phase plots of H or Q_k on a rectangle in the complex c-plane,
- argument-principle box scanning,
- Newton refinement of candidate roots,
- CSV export of roots,
- optional overlay of roots on top of the phase map,
- optional sector counts for user-defined angular sectors.

Important branch convention
---------------------------
The principal branch of the complex logarithm is used throughout.
The slit is therefore the non-positive real axis, including c = 0.
Boxes that intersect the slit or the origin are skipped by the argument scan.
"""

from __future__ import annotations

import argparse
import csv
import cmath
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

import tempfile as _tempfile
os.environ.setdefault("MPLCONFIGDIR", os.path.join(_tempfile.gettempdir(), "mplcache"))

import matplotlib.pyplot as plt
import numpy as np


LOG2 = math.log(2.0)
TWO_PI = 2.0 * math.pi


@dataclass(frozen=True)
class RootRecord:
    k: int
    z: complex
    residual: float
    cell_x: int
    cell_y: int
    winding: int


@dataclass(frozen=True)
class SectorSpec:
    label: str
    start_deg: float
    end_deg: float


def principal_log(z: complex) -> complex:
    return cmath.log(z)


def G(c: complex) -> complex:
    cp = cmath.cos(math.pi * c)
    return 0.25 * (7.0 * c + 2.0 - (5.0 * c + 2.0) * cp)


def Gprime(c: complex) -> complex:
    cp = cmath.cos(math.pi * c)
    sp = cmath.sin(math.pi * c)
    return 0.25 * (7.0 - 5.0 * cp + math.pi * (5.0 * c + 2.0) * sp)


def H(c: complex) -> complex:
    return G(c) * principal_log(c) - LOG2


def Hprime(c: complex) -> complex:
    return Gprime(c) * principal_log(c) + G(c) / c


def Q(c: complex, k: int) -> complex:
    return H(c) - 1j * TWO_PI * k


def Qprime(c: complex, k: int) -> complex:
    _ = k
    return Hprime(c)


def F(c: complex) -> complex:
    return cmath.exp(H(c)) - 1.0


def valid_on_principal_log_sheet(z: complex, zero_tol: float = 1e-12, cut_tol: float = 1e-12) -> bool:
    if abs(z) <= zero_tol:
        return False
    if abs(z.imag) <= cut_tol and z.real <= 0.0:
        return False
    return True


def rectangle_boundary(center: complex, hx: float, hy: float, n_per_edge: int) -> List[complex]:
    x0, x1 = center.real - hx, center.real + hx
    y0, y1 = center.imag - hy, center.imag + hy

    pts: List[complex] = []
    xs = np.linspace(x0, x1, n_per_edge, endpoint=False)
    ys = np.linspace(y0, y1, n_per_edge, endpoint=False)

    pts.extend(complex(x, y0) for x in xs)
    pts.extend(complex(x1, y) for y in ys)
    pts.extend(complex(x, y1) for x in xs[::-1])
    pts.extend(complex(x0, y) for y in ys[::-1])
    pts.append(complex(x0, y0))
    return pts


def winding_number(values: Sequence[complex]) -> int | None:
    arr = np.asarray(values, dtype=np.complex128)
    if np.any(~np.isfinite(arr.real)) or np.any(~np.isfinite(arr.imag)):
        return None
    if np.min(np.abs(arr)) <= 1e-12:
        return None
    phases = np.unwrap(np.angle(arr))
    total = phases[-1] - phases[0]
    return int(round(total / TWO_PI))


def box_zero_count(center: complex, hx: float, hy: float, k: int, n_per_edge: int) -> int | None:
    boundary = rectangle_boundary(center, hx, hy, n_per_edge)
    if any(not valid_on_principal_log_sheet(z) for z in boundary):
        return None
    vals = [Q(z, k) for z in boundary]
    return winding_number(vals)


def newton_refine(
    z0: complex,
    k: int,
    max_iter: int = 50,
    tol: float = 1e-12,
    step_tol: float = 1e-12,
) -> tuple[complex | None, float]:
    z = complex(z0)
    for _ in range(max_iter):
        if not valid_on_principal_log_sheet(z, zero_tol=1e-15, cut_tol=1e-15):
            return None, float("inf")
        f = Q(z, k)
        fp = Qprime(z, k)
        if not (math.isfinite(f.real) and math.isfinite(f.imag) and math.isfinite(fp.real) and math.isfinite(fp.imag)):
            return None, float("inf")
        if abs(f) < tol:
            return z, abs(f)
        if abs(fp) < 1e-14:
            return None, abs(f)
        dz = f / fp
        z_next = z - dz
        if abs(dz) < step_tol:
            res = abs(Q(z_next, k)) if valid_on_principal_log_sheet(z_next) else float("inf")
            if res < tol * 100:
                return z_next, res
            return None, res
        z = z_next
    res = abs(Q(z, k)) if valid_on_principal_log_sheet(z) else float("inf")
    if res < tol * 100:
        return z, res
    return None, res


def deduplicate_roots(roots: Iterable[RootRecord], tol: float = 1e-7) -> List[RootRecord]:
    out: List[RootRecord] = []
    for rec in sorted(roots, key=lambda r: (r.k, r.z.real, r.z.imag)):
        merged = False
        for i, old in enumerate(out):
            if old.k == rec.k and abs(old.z - rec.z) <= tol:
                if rec.residual < old.residual:
                    out[i] = rec
                merged = True
                break
        if not merged:
            out.append(rec)
    return out


def find_roots_in_box(
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    nx: int,
    ny: int,
    k: int,
    contour_samples: int,
    seed_perturbations: int = 4,
    newton_tol: float = 1e-12,
) -> List[RootRecord]:
    xs = np.linspace(xmin, xmax, nx + 1)
    ys = np.linspace(ymin, ymax, ny + 1)
    roots: List[RootRecord] = []

    for ix in range(nx):
        for iy in range(ny):
            x0, x1 = xs[ix], xs[ix + 1]
            y0, y1 = ys[iy], ys[iy + 1]
            center = complex(0.5 * (x0 + x1), 0.5 * (y0 + y1))
            hx = 0.5 * (x1 - x0)
            hy = 0.5 * (y1 - y0)

            winding = box_zero_count(center, hx, hy, k, contour_samples)
            if winding is None or winding == 0:
                continue

            seeds = [center]
            offsets = [
                complex(0.30 * hx, 0.20 * hy),
                complex(-0.30 * hx, 0.20 * hy),
                complex(0.30 * hx, -0.20 * hy),
                complex(-0.30 * hx, -0.20 * hy),
            ]
            seeds.extend(center + offsets[j] for j in range(min(seed_perturbations, len(offsets))))
            seeds.extend([
                complex(x0 + 0.25 * (x1 - x0), y0 + 0.25 * (y1 - y0)),
                complex(x0 + 0.75 * (x1 - x0), y0 + 0.25 * (y1 - y0)),
                complex(x0 + 0.25 * (x1 - x0), y0 + 0.75 * (y1 - y0)),
                complex(x0 + 0.75 * (x1 - x0), y0 + 0.75 * (y1 - y0)),
            ])

            for seed in seeds:
                z_star, residual = newton_refine(seed, k, tol=newton_tol)
                if z_star is None:
                    continue
                if not (xmin - 1e-9 <= z_star.real <= xmax + 1e-9 and ymin - 1e-9 <= z_star.imag <= ymax + 1e-9):
                    continue
                roots.append(RootRecord(k=k, z=z_star, residual=residual, cell_x=ix, cell_y=iy, winding=winding))

    return deduplicate_roots(roots)


def evaluate_grid(func_name: str, k: int, xmin: float, xmax: float, ymin: float, ymax: float, width: int, height: int) -> np.ndarray:
    xs = np.linspace(xmin, xmax, width)
    ys = np.linspace(ymin, ymax, height)
    grid = np.empty((height, width), dtype=np.complex128)

    for j, y in enumerate(ys[::-1]):
        for i, x in enumerate(xs):
            z = complex(x, y)
            if not valid_on_principal_log_sheet(z):
                grid[j, i] = np.nan + 1j * np.nan
                continue
            if func_name == "H":
                grid[j, i] = H(z)
            elif func_name == "Q":
                grid[j, i] = Q(z, k)
            elif func_name == "F":
                grid[j, i] = F(z)
            else:
                raise ValueError(f"Unknown function: {func_name}")
    return grid


def complex_to_rgb_phase(values: np.ndarray, mag_scale: float = 1.0) -> np.ndarray:
    rgb = np.zeros(values.shape + (3,), dtype=float)
    mask = np.isfinite(values.real) & np.isfinite(values.imag)
    if not np.any(mask):
        return rgb

    vals = values[mask]
    hue = (np.angle(vals) + math.pi) / TWO_PI
    mag = np.abs(vals)
    val = 1.0 - np.exp(-mag_scale / np.maximum(mag, 1e-12))
    sat = np.ones_like(val) * 0.95

    import colorsys

    flat = np.array([colorsys.hsv_to_rgb(h, s, v) for h, s, v in zip(hue, sat, val)], dtype=float)
    rgb[mask] = flat
    rgb[~mask] = 0.05
    return rgb


def save_phase_plot(
    func_name: str,
    k: int,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    width: int,
    height: int,
    out_png: Path,
    roots: Sequence[RootRecord] | None = None,
) -> None:
    grid = evaluate_grid(func_name, k, xmin, xmax, ymin, ymax, width, height)
    rgb = complex_to_rgb_phase(grid, mag_scale=1.0)

    plt.figure(figsize=(10, 7), dpi=140)
    plt.imshow(rgb, extent=[xmin, xmax, ymin, ymax], origin="lower", aspect="auto")
    plt.xlabel(r"Re$(c)$")
    plt.ylabel(r"Im$(c)$")

    if func_name == "Q":
        title = rf"Phase plot of $Q_{{{k}}}(c)=H(c)-2\,\pi i\,{k}$"
    elif func_name == "H":
        title = r"Phase plot of $H(c)=G(c)\,\,\mathrm{Log}(c)-\log 2$"
    else:
        title = r"Phase plot of $F(c)=e^{H(c)}-1$"
    plt.title(title)

    plt.axhline(0.0, color="white", lw=0.6, alpha=0.35)
    plt.axvline(0.0, color="white", lw=0.6, alpha=0.35)
    plt.plot([xmin, 0], [0, 0], color="black", lw=2.0, alpha=0.9)

    if roots:
        xs = [r.z.real for r in roots]
        ys = [r.z.imag for r in roots]
        plt.scatter(xs, ys, s=24, facecolors="none", edgecolors="cyan", linewidths=1.0, label="roots")
        plt.legend(loc="upper right")

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, bbox_inches="tight")
    plt.close()


def write_roots_csv(out_csv: Path, roots: Sequence[RootRecord]) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["k", "real", "imag", "abs_residual", "cell_x", "cell_y", "winding", "arg_deg", "abs_c"])
        for r in roots:
            arg_deg = math.degrees(cmath.phase(r.z))
            writer.writerow([
                r.k,
                f"{r.z.real:.16e}",
                f"{r.z.imag:.16e}",
                f"{r.residual:.6e}",
                r.cell_x,
                r.cell_y,
                r.winding,
                f"{arg_deg:.10f}",
                f"{abs(r.z):.10f}",
            ])


def summarize_roots(roots: Sequence[RootRecord]) -> str:
    if not roots:
        return "No roots found."
    lines = [f"Found {len(roots)} deduplicated roots:"]
    for r in roots:
        lines.append(
            f"  k={r.k:+d}  c={r.z.real:+.12f}{r.z.imag:+.12f}i  |Q_k(c)|={r.residual:.3e}"
        )
    return "\n".join(lines)


def parse_k_values(raw: str) -> List[int]:
    ks: List[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            a, b = part.split(":", 1)
            start = int(a)
            stop = int(b)
            step = 1 if stop >= start else -1
            ks.extend(list(range(start, stop + step, step)))
        else:
            ks.append(int(part))
    return sorted(set(ks))


def normalize_angle_deg(theta: float) -> float:
    out = ((theta + 180.0) % 360.0) - 180.0
    if out == -180.0:
        return 180.0
    return out


def parse_sector_spec(raw: str) -> SectorSpec:
    parts = raw.split(":")
    if len(parts) != 3:
        raise ValueError(f"Invalid sector spec '{raw}'. Expected label:start:end in degrees.")
    label, a, b = parts
    return SectorSpec(label=label, start_deg=float(a), end_deg=float(b))


def angle_in_sector(theta_deg: float, sector: SectorSpec) -> bool:
    theta = normalize_angle_deg(theta_deg)
    start = normalize_angle_deg(sector.start_deg)
    end = normalize_angle_deg(sector.end_deg)
    # Half-open sectors avoid double-counting roots exactly on shared boundaries.
    if start <= end:
        return start <= theta < end
    return theta >= start or theta < end


def compute_sector_counts(roots: Sequence[RootRecord], sectors: Sequence[SectorSpec]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    ks = sorted(set(r.k for r in roots))
    for k in ks:
        k_roots = [r for r in roots if r.k == k]
        for sector in sectors:
            count = sum(1 for r in k_roots if angle_in_sector(math.degrees(cmath.phase(r.z)), sector))
            rows.append({
                "k": k,
                "sector": sector.label,
                "start_deg": sector.start_deg,
                "end_deg": sector.end_deg,
                "count": count,
            })
    return rows


def write_sector_counts_csv(out_csv: Path, rows: Sequence[dict[str, object]]) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["k", "sector", "start_deg", "end_deg", "count"])
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def pair_imbalance(rows: Sequence[dict[str, object]], sectors: Sequence[SectorSpec]) -> list[dict[str, object]]:
    if len(sectors) != 2:
        return []
    out: list[dict[str, object]] = []
    by_k = {}
    for row in rows:
        by_k.setdefault(row["k"], {})[row["sector"]] = int(row["count"])
    a, b = sectors[0].label, sectors[1].label
    for k in sorted(by_k):
        ca = by_k[k].get(a, 0)
        cb = by_k[k].get(b, 0)
        denom = ca + cb
        out.append({
            "k": k,
            "sector_a": a,
            "sector_b": b,
            "count_a": ca,
            "count_b": cb,
            "difference": ca - cb,
            "normalized_difference": (ca - cb) / denom if denom else 0.0,
        })
    return out


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-set explorer for H(c)-2πik and F(c)=exp(H(c))-1.")
    parser.add_argument("--xmin", type=float, default=-2.5)
    parser.add_argument("--xmax", type=float, default=1.5)
    parser.add_argument("--ymin", type=float, default=-2.0)
    parser.add_argument("--ymax", type=float, default=2.0)
    parser.add_argument("--nx", type=int, default=220, help="Number of scan boxes along Re(c).")
    parser.add_argument("--ny", type=int, default=220, help="Number of scan boxes along Im(c).")
    parser.add_argument("--contour-samples", type=int, default=24, help="Boundary samples per edge for winding counts.")
    parser.add_argument("--k-values", type=str, default="0", help="Comma list or inclusive ranges like -2:2.")
    parser.add_argument("--grid-width", type=int, default=1000, help="Phase-plot pixel width.")
    parser.add_argument("--grid-height", type=int, default=900, help="Phase-plot pixel height.")
    parser.add_argument("--plot-func", choices=["H", "Q", "F"], default="Q")
    parser.add_argument("--newton-tol", type=float, default=1e-12)
    parser.add_argument("--sector", action="append", default=[], help="Repeatable sector spec label:start_deg:end_deg, e.g. upper:0:180")
    parser.add_argument("--outdir", type=Path, default=Path("outputs/zero_scan"))
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    ks = parse_k_values(args.k_values)
    sectors = [parse_sector_spec(s) for s in args.sector]
    all_roots: List[RootRecord] = []

    for k in ks:
        roots = find_roots_in_box(
            xmin=args.xmin,
            xmax=args.xmax,
            ymin=args.ymin,
            ymax=args.ymax,
            nx=args.nx,
            ny=args.ny,
            k=k,
            contour_samples=args.contour_samples,
            newton_tol=args.newton_tol,
        )
        all_roots.extend(roots)

        print(summarize_roots(roots))
        out_csv = args.outdir / f"roots_k_{k:+d}.csv"
        write_roots_csv(out_csv, roots)
        print(f"Wrote {out_csv}")

        if not args.no_plot:
            out_png = args.outdir / f"phase_{args.plot_func}_k_{k:+d}.png"
            phase_roots = roots if args.plot_func == "Q" else None
            save_phase_plot(
                func_name=args.plot_func,
                k=k,
                xmin=args.xmin,
                xmax=args.xmax,
                ymin=args.ymin,
                ymax=args.ymax,
                width=args.grid_width,
                height=args.grid_height,
                out_png=out_png,
                roots=phase_roots,
            )
            print(f"Wrote {out_png}")

    combined_roots = deduplicate_roots(all_roots)
    combined_csv = args.outdir / "roots_all.csv"
    write_roots_csv(combined_csv, combined_roots)
    print(f"Wrote {combined_csv}")

    if sectors:
        sector_rows = compute_sector_counts(combined_roots, sectors)
        sector_csv = args.outdir / "sector_counts.csv"
        write_sector_counts_csv(sector_csv, sector_rows)
        print(f"Wrote {sector_csv}")
        summary = {"sectors": [s.__dict__ for s in sectors], "counts": sector_rows}
        imbalance = pair_imbalance(sector_rows, sectors)
        if imbalance:
            summary["pair_imbalance"] = imbalance
            print("Sector imbalance summary:")
            for row in imbalance:
                print(
                    f"  k={row['k']:+d} {row['sector_a']}={row['count_a']} {row['sector_b']}={row['count_b']} "
                    f"diff={row['difference']:+d} norm={row['normalized_difference']:+.3f}"
                )
        write_json(args.outdir / "sector_summary.json", summary)


if __name__ == "__main__":
    main()
