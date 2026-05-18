"""
baseline.py — Failure Analysis of Existing Baseline Methods
=============================================================
Simulates and plots the two baseline positioning strategies described in
thesis Chapter 2 to illustrate their fundamental failure modes under NLOS:

  Baseline 1 — Pure 6G only (represents the WLS-RKF divergence scenario).
               Under deep NLOS, the exponential bias causes unbounded error.

  Baseline 2 — Pure UWB + Dead Reckoning (DR).
               With no absolute position correction, cumulative DR drift
               grows unbounded over time.

NLOS zone: x ∈ (40, 70) m — consistent with SixGSensor.nlos_x_range.
"""

import numpy as np
import matplotlib.pyplot as plt


# ─────────────────────────────────────────────────────────────────────────────
# NLOS zone boundaries — must match sensor_6g.SixGSensor.nlos_x_range
# ─────────────────────────────────────────────────────────────────────────────
NLOS_X_LO = 40.0   # m
NLOS_X_HI = 70.0   # m

# Exponential bias mean — must match sensor_6g.SixGSensor.mu_b
MU_B = 8.0          # m


def simulate_baselines(steps: int = 200, dt: float = 0.1) -> dict:
    """Run both baseline simulations and return result arrays.

    Args:
        steps: Number of simulation time steps.
        dt:    Sampling interval (s).

    Returns:
        Dict with keys: 'true', '6g_only', 'uwb_dr', 'nlos_flag'.
    """
    history_true    = []
    history_6g_only = []
    history_uwb_dr  = []
    history_nlos    = []

    # Ground-truth state: [x, y, speed, heading]
    x_true = np.array([0.0, 0.0, 10.0, 0.0])

    # Baseline 2 state: accumulated DR position
    x_uwb_dr  = np.array([0.0, 0.0])
    dr_drift  = np.array([0.0, 0.0])

    for i in range(steps):
        # Gentle turn after step 50 to create a non-trivial trajectory
        turn = 0.05 if i > 50 else 0.0
        x_true[3] += turn * dt
        x_true[0] += x_true[2] * np.cos(x_true[3]) * dt
        x_true[1] += x_true[2] * np.sin(x_true[3]) * dt
        history_true.append(x_true[:2].copy())

        is_nlos = NLOS_X_LO < x_true[0] < NLOS_X_HI
        history_nlos.append(is_nlos)

        # --- Baseline 1: Pure 6G ---
        if is_nlos:
            # Exponential bias along heading direction (matches sensor_6g model)
            bias_mag = np.random.exponential(scale=MU_B)
            heading = np.array([np.cos(x_true[3]), np.sin(x_true[3])])
            b_nlos  = bias_mag * heading
            x_6g    = x_true[:2] + b_nlos + np.random.normal(0, 2.0, 2)
        else:
            x_6g = x_true[:2] + np.random.normal(0, 0.2, 2)
        history_6g_only.append(x_6g.copy())

        # --- Baseline 2: UWB + Dead Reckoning (accumulating drift) ---
        dr_drift[0] += np.random.normal(0.05, 0.02)
        dr_drift[1] += np.random.normal(0.10, 0.05)
        x_uwb_dr = x_true[:2] + dr_drift + np.random.normal(0, 0.5, 2)
        history_uwb_dr.append(x_uwb_dr.copy())

    return {
        'true':    np.array(history_true),
        '6g_only': np.array(history_6g_only),
        'uwb_dr':  np.array(history_uwb_dr),
        'nlos_flag': np.array(history_nlos),
    }


def compute_rmse(estimated: np.ndarray, true: np.ndarray) -> float:
    """Root Mean Square Error of 2D position estimates."""
    return float(np.sqrt(np.mean(np.sum((estimated - true) ** 2, axis=1))))


def plot_baselines(results: dict, dt: float = 0.1) -> None:
    """Plot trajectory comparison and per-step error for both baselines."""
    hist_true  = results['true']
    hist_6g    = results['6g_only']
    hist_uwb   = results['uwb_dr']
    nlos_flag  = results['nlos_flag']

    rmse_6g  = compute_rmse(hist_6g,  hist_true)
    rmse_uwb = compute_rmse(hist_uwb, hist_true)

    print(f"Baseline 1 (Pure 6G)   Overall RMSE: {rmse_6g:.3f} m")
    print(f"Baseline 2 (UWB + DR)  Overall RMSE: {rmse_uwb:.3f} m")

    err_6g  = np.linalg.norm(hist_6g  - hist_true, axis=1)
    err_uwb = np.linalg.norm(hist_uwb - hist_true, axis=1)
    steps   = len(hist_true)
    time    = np.arange(steps) * dt

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Failure Analysis of Existing Baselines", fontsize=14, fontweight='bold')

    # --- Trajectory ---
    ax = axes[0]
    ax.axvspan(NLOS_X_LO, NLOS_X_HI, color='gray', alpha=0.15, label="NLOS Zone")
    ax.plot(hist_true[:, 0], hist_true[:, 1], 'k-',  lw=3,   label="Ground Truth")
    ax.plot(hist_6g[:, 0],   hist_6g[:, 1],   'r--', lw=2,
            label=f"Baseline 1: Pure 6G (RMSE={rmse_6g:.2f} m)")
    ax.plot(hist_uwb[:, 0],  hist_uwb[:, 1],  'b-.', lw=2,
            label=f"Baseline 2: UWB+DR (RMSE={rmse_uwb:.2f} m)")
    ax.set_xlabel("Global X (m)")
    ax.set_ylabel("Global Y (m)")
    ax.set_title("Trajectory Comparison")
    ax.legend(fontsize=8)
    ax.grid(True)
    ax.set_aspect('equal')

    # --- Error over time ---
    ax = axes[1]
    ax.axvspan(
        time[nlos_flag][0] if nlos_flag.any() else 0,
        time[nlos_flag][-1] if nlos_flag.any() else 0,
        color='gray', alpha=0.15, label="NLOS Zone",
    )
    ax.plot(time, err_6g,  'r-', lw=1.5, label=f"Baseline 1 Error (RMSE={rmse_6g:.2f} m)")
    ax.plot(time, err_uwb, 'b-', lw=1.5, label=f"Baseline 2 Error (RMSE={rmse_uwb:.2f} m)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Position Error (m)")
    ax.set_title("Position Error vs. Time")
    ax.legend(fontsize=8)
    ax.grid(True)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    results = simulate_baselines(steps=200, dt=0.1)
    plot_baselines(results, dt=0.1)
