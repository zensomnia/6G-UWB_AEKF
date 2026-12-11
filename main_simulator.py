"""
main_simulator.py — End-to-end simulation for the AEKF 6G+UWB fusion system
=============================================================================
Runs the full pipeline described in Chapter 4 of the thesis:
  1. Generate ground-truth trajectory
  2. Generate 6G measurements (LOS/NLOS via SixGSensor)
  3. Generate UWB ranging measurements (via Vehicle + UWB classes)
  4. Apply Sector-Based Anchor Selection
  5. Run AEKF_Fusion step-by-step (and Standard EKF for comparison)
  6. Plot trajectory comparison and RMSE over time
"""

import numpy as np
import matplotlib.pyplot as plt

from aekf_fusion import AEKF_Fusion, select_uwb_anchors, GAMMA_TH
from baseline_ekf import StandardEKF
from sensor_6g import SixGSensor
from sensor_uwb import Vehicle, UWB
from plot_config import (
    SEED, NLOS_X_LO, NLOS_X_HI, FIGSIZE_4PANEL, DPI,
    COLOR_GT, COLOR_6G_LOS, COLOR_6G_NLOS, COLOR_AEKF, COLOR_SEKF,
    SCATTER_SIZE, SCATTER_ALPHA,
    XLABEL_POS, YLABEL_POS, XLABEL_TIME, YLABEL_ERR,
    LEGEND_FONTSIZE, add_nlos_zone, save_figure,
)

# ─────────────────────────────────────────────────────────────────────────────
# Simulation parameters
# ─────────────────────────────────────────────────────────────────────────────
DT = 0.1          # s   — sampling interval Δt
N_STEPS = 200     # number of time steps
SIGMA_A = 1.0     # m/s² — process noise (matches thesis Q definition)

# UWB anchor offsets in ego-vehicle LOCAL frame (metres)
HALF_W = 0.9   # half-width  (vehicle width  = 1.8 m)
HALF_L = 2.25  # half-length (vehicle length = 4.5 m)
ANCHOR_LOCAL = {
    'A': np.array([ HALF_L,  HALF_W]),   # front-left
    'B': np.array([ HALF_L, -HALF_W]),   # front-right
    'C': np.array([-HALF_L, -HALF_W]),   # rear-right
    'D': np.array([-HALF_L,  HALF_W]),   # rear-left
}


def rmse(err):
    return np.sqrt(np.mean(err ** 2))


# ─────────────────────────────────────────────────────────────────────────────
# Fixed seed for reproducibility
# ─────────────────────────────────────────────────────────────────────────────
np.random.seed(SEED)

# ─────────────────────────────────────────────────────────────────────────────
# Initialise objects
# ─────────────────────────────────────────────────────────────────────────────
sensor_6g = SixGSensor()
uwb = UWB(std_dev=0.1)

ego = Vehicle(start_pos=[0.0, 0.0], velocity=10.0, name="Ego")
target = Vehicle(start_pos=[20.0, 0.0], velocity=10.0, name="Target")

x0 = np.array([20.0, 0.0, 10.0, 0.0])
aekf = AEKF_Fusion(dt=DT, sigma_a=SIGMA_A, x0=x0.copy())
sekf = StandardEKF(dt=DT, sigma_a=SIGMA_A, x0=x0.copy())

# ─────────────────────────────────────────────────────────────────────────────
# Storage
# ─────────────────────────────────────────────────────────────────────────────
hist_true   = []
hist_6g     = []
hist_aekf   = []
hist_sekf   = []
hist_nlos   = []
hist_alpha  = []
hist_eps    = []

# ─────────────────────────────────────────────────────────────────────────────
# Main loop
# ─────────────────────────────────────────────────────────────────────────────
turn_rate = 0.0
for k in range(N_STEPS):
    if k == 80:
        turn_rate = 0.03

    ego.move(DT, turn_rate=0.0)
    target.move(DT, turn_rate=turn_rate)

    true_target_pos = target.state[:2]
    ego_pos         = ego.state[:2]
    ego_heading     = ego.state[3]

    # --- 6G measurement (shared by both filters) ---
    leader_heading = np.array([np.cos(target.state[3]), np.sin(target.state[3])])
    z_6g, is_nlos = sensor_6g.read(true_target_pos, heading=leader_heading)

    # --- UWB measurements (AEKF only) ---
    active_labels = select_uwb_anchors(ego_pos, ego_heading, true_target_pos, ANCHOR_LOCAL)
    uwb_measurements = []
    for label in active_labels:
        anchor_local = ANCHOR_LOCAL[label]
        anchor_global = ego.get_sensor_global_pos(anchor_local)
        dist = uwb.range(anchor_global, true_target_pos)
        uwb_measurements.append((dist, anchor_global))

    # --- AEKF step (6G + UWB + adaptation) ---
    x_aekf = aekf.step(z_6g, uwb_measurements)

    # --- Standard EKF step (6G only, fixed R) ---
    x_sekf = sekf.step(z_6g)

    # --- Store ---
    hist_true.append(true_target_pos.copy())
    hist_6g.append(z_6g.copy())
    hist_aekf.append(x_aekf[:2].copy())
    hist_sekf.append(x_sekf[:2].copy())
    hist_nlos.append(is_nlos)
    hist_alpha.append(aekf.last_alpha)
    hist_eps.append(aekf.last_eps)

# Convert to arrays
hist_true  = np.array(hist_true)
hist_6g    = np.array(hist_6g)
hist_aekf  = np.array(hist_aekf)
hist_sekf  = np.array(hist_sekf)
hist_nlos  = np.array(hist_nlos)
hist_alpha = np.array(hist_alpha)
hist_eps   = np.array(hist_eps)

# ─────────────────────────────────────────────────────────────────────────────
# RMSE computation
# ─────────────────────────────────────────────────────────────────────────────
err_6g   = np.linalg.norm(hist_6g   - hist_true, axis=1)
err_aekf = np.linalg.norm(hist_aekf - hist_true, axis=1)
err_sekf = np.linalg.norm(hist_sekf - hist_true, axis=1)

print("=" * 70)
print(f"AEKF SIMULATION RESULTS (seed={SEED}, {N_STEPS} steps)")
print("=" * 70)
print(f"{'Metric':<25} {'Raw 6G':>10} {'Std EKF':>10} {'AEKF':>10}")
print("-" * 70)
print(f"{'Overall RMSE (m)':<25} {rmse(err_6g):>10.3f} {rmse(err_sekf):>10.3f} {rmse(err_aekf):>10.3f}")
if hist_nlos.any():
    print(f"{'NLOS RMSE (m)':<25} {rmse(err_6g[hist_nlos]):>10.3f} {rmse(err_sekf[hist_nlos]):>10.3f} {rmse(err_aekf[hist_nlos]):>10.3f}")
if (~hist_nlos).any():
    print(f"{'LOS RMSE (m)':<25} {rmse(err_6g[~hist_nlos]):>10.3f} {rmse(err_sekf[~hist_nlos]):>10.3f} {rmse(err_aekf[~hist_nlos]):>10.3f}")
print(f"{'Max error (m)':<25} {err_6g.max():>10.2f} {err_sekf.max():>10.2f} {err_aekf.max():>10.2f}")
print(f"{'NLOS steps':<25} {hist_nlos.sum():>10d}")
print("=" * 70)

# ─────────────────────────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────────────────────────
nlos_idx = np.where(hist_nlos)[0]
los_idx  = np.where(~hist_nlos)[0]

fig, axes = plt.subplots(2, 2, figsize=FIGSIZE_4PANEL)
fig.suptitle("AEKF 6G+UWB Fusion — Simulation Results", fontsize=14, fontweight='bold')

# --- Plot 1: Trajectory ---
ax = axes[0, 0]
add_nlos_zone(ax, mode='x')
ax.plot(hist_true[:, 0],  hist_true[:, 1],  color=COLOR_GT, ls='-', lw=2.5, label='Ground Truth')
ax.scatter(hist_6g[los_idx, 0],   hist_6g[los_idx, 1],
           c=COLOR_6G_LOS, s=SCATTER_SIZE, alpha=SCATTER_ALPHA, label='6G (LOS)')
ax.scatter(hist_6g[nlos_idx, 0],  hist_6g[nlos_idx, 1],
           c=COLOR_6G_NLOS, s=SCATTER_SIZE, alpha=SCATTER_ALPHA, label='6G (NLOS)')
ax.plot(hist_sekf[:, 0], hist_sekf[:, 1], color=COLOR_SEKF, ls='--', lw=2,
        label=f'Std EKF (RMSE={rmse(err_sekf):.2f} m)')
ax.plot(hist_aekf[:, 0], hist_aekf[:, 1], color=COLOR_AEKF, ls='--', lw=2,
        label=f'AEKF (RMSE={rmse(err_aekf):.2f} m)')
ax.set_xlabel(XLABEL_POS); ax.set_ylabel(YLABEL_POS)
ax.set_title('Trajectory Comparison'); ax.legend(fontsize=LEGEND_FONTSIZE); ax.grid(True)

# --- Plot 2: Position Error over time ---
ax = axes[0, 1]
steps = np.arange(N_STEPS) * DT
add_nlos_zone(ax, mode='time')
ax.plot(steps, err_6g,   color=COLOR_6G_NLOS, lw=1, alpha=0.5,
        label=f'Raw 6G (RMSE={rmse(err_6g):.2f} m)')
ax.plot(steps, err_sekf, color=COLOR_SEKF, lw=1.5,
        label=f'Std EKF (RMSE={rmse(err_sekf):.2f} m)')
ax.plot(steps, err_aekf, color=COLOR_AEKF, lw=1.5,
        label=f'AEKF (RMSE={rmse(err_aekf):.2f} m)')
ax.set_xlabel(XLABEL_TIME); ax.set_ylabel(YLABEL_ERR)
ax.set_title('Position Error vs. Time'); ax.legend(fontsize=LEGEND_FONTSIZE); ax.grid(True)

# --- Plot 3: Mahalanobis distance ε_k and threshold ---
ax = axes[1, 0]
add_nlos_zone(ax, mode='time')
ax.plot(steps, hist_eps, color='purple', lw=1.5, label=r'Mahalanobis $\varepsilon_k$')
ax.axhline(y=GAMMA_TH, color=COLOR_6G_NLOS, linestyle='--', lw=1.5,
           label=f'$\\gamma_{{th}}$ = {GAMMA_TH:.3f}')
ax.set_xlabel(XLABEL_TIME); ax.set_ylabel(r'$\varepsilon_k$')
ax.set_title('NLOS Detection: Mahalanobis Distance'); ax.legend(fontsize=LEGEND_FONTSIZE); ax.grid(True)

# --- Plot 4: Inflation factor α_k ---
ax = axes[1, 1]
add_nlos_zone(ax, mode='time')
ax.plot(steps, hist_alpha, color='darkorange', lw=1.5, label=r'Inflation $\alpha_k$')
ax.axhline(y=1.0, color='grey', linestyle='--', lw=1.0, label=r'$\alpha=1$ (no inflation)')
ax.set_xlabel(XLABEL_TIME); ax.set_ylabel(r'$\alpha_k$')
ax.set_title('Adaptive Covariance Inflation Factor'); ax.legend(fontsize=LEGEND_FONTSIZE); ax.grid(True)

plt.tight_layout(w_pad=1.5, h_pad=2.0, rect=[0, 0, 1, 0.95])
save_figure(fig, 'AEKF_output.png')
plt.show()
