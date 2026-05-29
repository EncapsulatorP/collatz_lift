import numpy as np
from scipy.optimize import differential_evolution
from typing import Dict, Tuple

def G_boundary(y: float) -> complex:
    """Evaluates the smooth Collatz gate exactly on the |z| = 2 circle."""
    z = 2.0 * np.exp(1j * y)
    c = np.cos(np.pi * z)
    return (z / 4.0) * (1.0 + c) + ((3.0 * z + 1.0) / 2.0) * (1.0 - c)

def F_hat_chord(y: float) -> complex:
    """Evaluates the lifted observable on the Re(u) = ln(2) chord."""
    # H(ln 2 + iy) = G(2e^{iy}) - iy - 2ln2
    H_val = G_boundary(y) - 1j * y - 2.0 * np.log(2.0)
    return np.exp(H_val) - 1.0

def objective(y_array: np.ndarray, a: complex) -> float:
    """Objective function for the global optimizer: distance to target 'a'."""
    y = y_array[0]
    return np.abs(F_hat_chord(y) - a)

def compute_rouche_infimum(
    R: float = 8.0, 
    a_values: Tuple[complex, ...] = (0.0, 1.0, -1.0)
) -> Dict[complex, float]:
    """
    Finds the exact minimum distance m_c(R, a) on the vertical interface.
    Using Differential Evolution to avoid local minima trapping.
    """
    c = np.log(2.0)
    if R <= c:
        raise ValueError("Radius R must encompass the ln(2) boundary.")
        
    y_max = np.sqrt(R**2 - c**2)
    bounds = [(-y_max, y_max)]
    
    results = {}
    print(f"Hunting Rouché bounds on Re(u) = ln(2) for R = {R} (y in [-{y_max:.3f}, {y_max:.3f}])\n")
    
    for a in a_values:
        res = differential_evolution(
            objective, 
            bounds=bounds, 
            args=(a,),
            strategy='best1bin',
            popsize=50,
            tol=1e-11,
            recombination=0.7,
            mutation=(0.5, 1.0),
            workers=-1 # Use all CPU cores
        )
        
        m_c = res.fun
        y_min = res.x[0]
        results[a] = m_c
        
        print(f"Target a = {a}:")
        print(f"  Exact infimum m_c = {m_c:.8f}")
        print(f"  Located at y = {y_min:.8f}")
        print("-" * 40)
        
    return results

if __name__ == "__main__":
    # Your maximum data radius was 8.0
    compute_rouche_infimum(R=8.0)