import os

import tempfile as _tempfile
os.environ.setdefault("MPLCONFIGDIR", os.path.join(_tempfile.gettempdir(), "mplcache"))

import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Iterable, Dict, Tuple, List


# ============================================================
# 1. Smooth Collatz gate and Nevanlinna-style lift
# ============================================================

def G(z: np.ndarray) -> np.ndarray:
    """
    Smooth Collatz gate (unnormalized odd branch style).
    
    G(z) = z/4 * (1 + cos(pi z)) + (3z + 1)/2 * (1 - cos(pi z))

    On integers:
    - even n:   G(n) = n/2
    - odd n:    G(n) = 3n + 1
    """
    c = np.cos(np.pi * z)
    return (z / 4.0) * (1.0 + c) + ((3.0 * z + 1.0) / 2.0) * (1.0 - c)


def H_hat(u: np.ndarray) -> np.ndarray:
    """
    Lifted field:
        H_hat(u) = G(e^u) - u - ln 2
    """
    return G(np.exp(u)) - u - np.log(2.0)


def F_hat(u: np.ndarray) -> np.ndarray:
    """
    Lifted observable:
        F_hat(u) = exp(H_hat(u)) - 1
    """
    return np.exp(H_hat(u)) - 1.0


# ============================================================
# 2. Nevanlinna-style quantities
# ============================================================

def log_plus(x: np.ndarray) -> np.ndarray:
    """
    log^+(x) = max(log(x), 0)
    Safe for x >= 0.
    """
    x = np.asarray(x)
    out = np.zeros_like(x, dtype=float)
    mask = x > 1.0
    out[mask] = np.log(x[mask])
    return out


def T_characteristic(
    r: float,
    M: int = 720
) -> float:
    """
    Radial characteristic:
        T(r) ≈ (1/2π) ∫ log^+ |F_hat(r e^{iθ})| dθ
    """
    theta = np.linspace(0.0, 2.0 * np.pi, M, endpoint=False)
    u = r * np.exp(1j * theta)
    vals = np.abs(F_hat(u))
    return float(np.mean(log_plus(vals)))


@dataclass
class ValueCountResult:
    total: int
    left: int
    right: int
    points: np.ndarray  # representative cluster centers


def count_value_hits(
    a: complex,
    xlim: Tuple[float, float] = (-1.3, 1.2),
    ylim: Tuple[float, float] = (-20.0, 20.0),
    nx: int = 500,
    ny: int = 900,
    tol: float = 0.15,
    cluster_radius: float = 0.18,
    sector_boundary: float = np.log(2.0),
    rmax: float | None = None,
) -> ValueCountResult:
    """
    Approximate count of solutions F_hat(u) = a on a rectangular grid.

    Strategy:
    - sample grid
    - keep points where |F_hat(u) - a| < tol
    - cluster nearby hits to avoid overcounting
    - split counts by Re(u) < boundary vs > boundary

    This is a numerical proxy, not exact zero finding.
    """
    xs = np.linspace(*xlim, nx)
    ys = np.linspace(*ylim, ny)
    X, Y = np.meshgrid(xs, ys)
    U = X + 1j * Y

    if rmax is not None:
        radial_mask = np.abs(U) <= rmax
    else:
        radial_mask = np.ones_like(U, dtype=bool)

    V = F_hat(U)
    mask = radial_mask & (np.abs(V - a) < tol)

    hits = U[mask]
    if hits.size == 0:
        return ValueCountResult(total=0, left=0, right=0, points=np.array([], dtype=complex))

    # Greedy clustering
    hits_list = list(hits)
    centers: List[complex] = []

    while hits_list:
        seed = hits_list.pop(0)
        cluster = [seed]

        remaining = []
        for p in hits_list:
            if abs(p - seed) <= cluster_radius:
                cluster.append(p)
            else:
                remaining.append(p)

        hits_list = remaining
        center = sum(cluster) / len(cluster)
        centers.append(center)

    centers_arr = np.array(centers, dtype=complex)

    left = int(np.sum(np.real(centers_arr) < sector_boundary))
    right = int(np.sum(np.real(centers_arr) > sector_boundary))

    return ValueCountResult(
        total=len(centers_arr),
        left=left,
        right=right,
        points=centers_arr,
    )


def type2_sector_invariant(left: int, right: int, eps: float = 1e-12) -> float:
    """
    Type 2 sector invariant:
        I2 = (N_R - N_L) / (N_R + N_L)
    """
    return float((right - left) / (right + left + eps))


def deficiency_proxy(
    N_ra: float,
    T_r: float,
    eps: float = 1e-9
) -> float:
    """
    Finite-radius deficiency proxy:
        δ_r(a) = 1 - N(r,a)/(T(r)+eps)

    Warning:
    - this is not the classical normalized Nevanlinna deficiency
    - it is just a practical numerical diagnostic
    """
    return float(1.0 - N_ra / (T_r + eps))


# ============================================================
# 3. Batch runner
# ============================================================

def scan_radii(
    radii: Iterable[float],
    a_values: Iterable[complex] = (0.0, 1.0, -1.0),
    xlim: Tuple[float, float] = (-1.3, 1.2),
    ylim: Tuple[float, float] = (-20.0, 20.0),
    nx: int = 500,
    ny: int = 900,
    tol: float = 0.15,
    cluster_radius: float = 0.18,
    sector_boundary: float = np.log(2.0),
) -> Dict[complex, Dict[str, List[float]]]:
    """
    For each radius r:
    - compute T(r)
    - approximate N(r,a), N_L(r,a), N_R(r,a)
    - compute I2(r,a)
    - compute deficiency proxy

    Returns a nested dict.
    """
    radii = list(radii)
    T_vals = [T_characteristic(r) for r in radii]

    results: Dict[complex, Dict[str, List[float]]] = {}

    for a in a_values:
        results[a] = {
            "r": [],
            "T": [],
            "N": [],
            "N_left": [],
            "N_right": [],
            "I2": [],
            "delta_proxy": [],
        }

        for r, T_r in zip(radii, T_vals):
            cnt = count_value_hits(
                a=a,
                xlim=xlim,
                ylim=ylim,
                nx=nx,
                ny=ny,
                tol=tol,
                cluster_radius=cluster_radius,
                sector_boundary=sector_boundary,
                rmax=r,
            )

            I2 = type2_sector_invariant(cnt.left, cnt.right)
            delta_r = deficiency_proxy(cnt.total, T_r)

            results[a]["r"].append(r)
            results[a]["T"].append(T_r)
            results[a]["N"].append(cnt.total)
            results[a]["N_left"].append(cnt.left)
            results[a]["N_right"].append(cnt.right)
            results[a]["I2"].append(I2)
            results[a]["delta_proxy"].append(delta_r)

    return results


# ============================================================
# 4. Diagnostics and plots
# ============================================================

def plot_results(results: Dict[complex, Dict[str, List[float]]]) -> None:
    """
    Basic plot panel:
    - T(r)
    - N(r,a)
    - I2(r,a)
    - delta_proxy(r,a)
    """
    a_keys = list(results.keys())
    r = results[a_keys[0]]["r"]
    T = results[a_keys[0]]["T"]

    plt.figure(figsize=(12, 9))

    plt.subplot(2, 2, 1)
    plt.plot(r, T, marker="o")
    plt.title("Characteristic T(r)")
    plt.xlabel("r")
    plt.ylabel("T(r)")
    plt.grid(alpha=0.3)

    plt.subplot(2, 2, 2)
    for a in a_keys:
        plt.plot(r, results[a]["N"], marker="o", label=f"a={a}")
    plt.title("Approximate value counts N(r,a)")
    plt.xlabel("r")
    plt.ylabel("N(r,a)")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.subplot(2, 2, 3)
    for a in a_keys:
        plt.plot(r, results[a]["I2"], marker="o", label=f"a={a}")
    plt.title("Type 2 sector invariant I2(r,a)")
    plt.xlabel("r")
    plt.ylabel("I2")
    plt.axhline(0.0, linestyle="--", linewidth=1)
    plt.legend()
    plt.grid(alpha=0.3)

    plt.subplot(2, 2, 4)
    for a in a_keys:
        plt.plot(r, results[a]["delta_proxy"], marker="o", label=f"a={a}")
    plt.title("Finite-radius deficiency proxy")
    plt.xlabel("r")
    plt.ylabel("δ_r(a)")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()


def plot_hits(
    a: complex = 0.0,
    xlim: Tuple[float, float] = (-1.3, 1.2),
    ylim: Tuple[float, float] = (-20.0, 20.0),
    nx: int = 500,
    ny: int = 900,
    tol: float = 0.15,
    cluster_radius: float = 0.18,
    sector_boundary: float = np.log(2.0),
    rmax: float | None = None,
) -> None:
    """
    Visualize clustered approximate solutions of F_hat(u)=a.
    """
    cnt = count_value_hits(
        a=a,
        xlim=xlim,
        ylim=ylim,
        nx=nx,
        ny=ny,
        tol=tol,
        cluster_radius=cluster_radius,
        sector_boundary=sector_boundary,
        rmax=rmax,
    )

    plt.figure(figsize=(8, 6))
    if cnt.points.size > 0:
        plt.scatter(np.real(cnt.points), np.imag(cnt.points), s=30, label=f"{cnt.total} clusters")
    plt.axvline(sector_boundary, linestyle="--", label=f"Re(u)=ln2≈{sector_boundary:.3f}")
    plt.title(f"Approximate solutions of F_hat(u) = {a}")
    plt.xlabel("Re(u)")
    plt.ylabel("Im(u)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()


# ============================================================
# 5. Example run
# ============================================================

if __name__ == "__main__":
    radii = np.linspace(1.0, 18.0, 12)

    results = scan_radii(
        radii=radii,
        a_values=(0.0, 1.0, -1.0),
        xlim=(-1.3, 1.2),
        ylim=(-20.0, 20.0),
        nx=350,
        ny=700,
        tol=0.18,
        cluster_radius=0.22,
        sector_boundary=np.log(2.0),
    )

    plot_results(results)
    plot_hits(a=0.0, rmax=18.0)
