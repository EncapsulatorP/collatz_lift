import numpy as np
import matplotlib.pyplot as plt


def run_I2_curve(
    r_values,
    x_window=(-2.0, 2.0),
    y_window=(-8.0, 8.0),
    nx=320,
    ny=640,
    candidate_threshold=0.35,
    newton_tol=1e-8,
    dedup_tol=0.08,
    boundary=np.log(2.0),
):
    I2_vals = []
    NL_vals = []
    NR_vals = []
    NT_vals = []

    for r in r_values:
        roots = find_roots(
            xlim=(max(x_window[0], -r), min(x_window[1], r)),
            ylim=(max(y_window[0], -r), min(y_window[1], r)),
            nx=nx,
            ny=ny,
            threshold=candidate_threshold,
            dedup_tol=dedup_tol,
        )

        # radial cutoff
        roots = np.array([z for z in roots if abs(z) <= r], dtype=complex)

        counts = sector_count(roots, boundary=boundary)
        I2_vals.append(counts["I2"])
        NL_vals.append(counts["left"])
        NR_vals.append(counts["right"])
        NT_vals.append(counts["total"])

    return {
        "r": np.array(r_values),
        "I2": np.array(I2_vals),
        "NL": np.array(NL_vals),
        "NR": np.array(NR_vals),
        "NT": np.array(NT_vals),
    }


def rolling_mean(x, w=3):
    x = np.asarray(x, dtype=float)
    out = np.full_like(x, np.nan)
    for i in range(len(x)):
        a = max(0, i - w + 1)
        out[i] = np.mean(x[a:i+1])
    return out


def robustness_panel():
    r_values = np.linspace(1.0, 8.0, 20)

    configs = [
        {"candidate_threshold": 0.20, "dedup_tol": 0.05, "label": "tight"},
        {"candidate_threshold": 0.35, "dedup_tol": 0.08, "label": "mid"},
        {"candidate_threshold": 0.50, "dedup_tol": 0.12, "label": "loose"},
    ]

    plt.figure(figsize=(10, 6))

    for cfg in configs:
        res = run_I2_curve(
            r_values=r_values,
            x_window=(-2, 2),
            y_window=(-8, 8),
            nx=320,
            ny=640,
            candidate_threshold=cfg["candidate_threshold"],
            dedup_tol=cfg["dedup_tol"],
            boundary=np.log(2.0),
        )
        smooth = rolling_mean(res["I2"], w=3)
        plt.plot(res["r"], res["I2"], alpha=0.35)
        plt.plot(res["r"], smooth, label=cfg["label"])

    plt.axhline(0.0, ls="--", c="white", alpha=0.7)
    plt.xlabel("r")
    plt.ylabel("I2(r)")
    plt.title("Type 2 asymmetry robustness")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()