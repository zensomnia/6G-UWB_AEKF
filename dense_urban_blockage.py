
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys
import os

plt.rcParams.update({'font.size': 11, 'axes.labelsize': 12, 'axes.titlesize': 12, 'legend.fontsize': 10})

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from aekf_fusion import AEKF_Fusion, select_uwb_anchors, GAMMA_TH
from baseline_ekf import StandardEKF
from sensor_uwb import Vehicle, UWB
from plot_config import (
    SEED, FIGSIZE_4PANEL, DPI,
    COLOR_GT, COLOR_6G_LOS, COLOR_6G_NLOS, COLOR_AEKF, COLOR_SEKF,
    SCATTER_SIZE, SCATTER_ALPHA,
    XLABEL_POS, YLABEL_POS, XLABEL_TIME, YLABEL_ERR,
    LEGEND_FONTSIZE, add_nlos_zone, save_figure, OUTPUT_DIR,
)

# ─────────────────────────────────────────────────────────────────────────────
# Scenario parameters
# ─────────────────────────────────────────────────────────────────────────────
DT = 0.1          # s
N_STEPS = 400     # 40 s total — longer to show blockage + recovery
SIGMA_A = 1.0     # m/s²

# Blockage parameters
BLOCK_START = 120   # step 120 = 12.0 s  — bus cuts in
BLOCK_END   = 170   # step 170 = 17.0 s  — bus clears (5 s blockage)
BLOCK_NLOS_MEAN = 25.0   # m — severe Exponential bias during deep blockage
BLOCK_NLOS_NOISE_STD = 8.0  # m — elevated scatter during blockage

# UWB anchor local offsets (same as main_simulator)
HALF_W, HALF_L = 0.9, 2.25
ANCHOR_LOCAL = {
    'A': np.array([ HALF_L,  HALF_W]),
    'B': np.array([ HALF_L, -HALF_W]),
    'C': np.array([-HALF_L, -HALF_W]),
    'D': np.array([-HALF_L,  HALF_W]),
}


# ─────────────────────────────────────────────────────────────────────────────
# Modified 6G sensor for dense urban blockage
# ─────────────────────────────────────────────────────────────────────────────
class DenseUrbanSixGSensor:
    """6G sensor model with dynamic deep blockage and multipath outliers.

    In addition to the standard LOS/NLOS behaviour (controlled by x-range),
    this sensor accepts a time-step-based 'deep_block' flag that triggers:

        - Severe Exponential bias (mean = 25 m) instead of standard 8 m.
        - Elevated Gaussian scatter noise (σ = 8 m).
        - Random multipath outlier spikes (10-20 m) every few steps.
    """

    def __init__(self):
        # Standard LOS/NLOS params (as in SixGSensor)
        self.sigma_los = 0.2
        self.sigma_nlos = 2.0
        self.mu_b = 8.0
        self.nlos_x_range = (40.0, 150.0)  # extended for longer trajectory

        # Deep blockage params
        self.mu_b_deep = BLOCK_NLOS_MEAN
        self.sigma_deep = BLOCK_NLOS_NOISE_STD

    def read(self, true_pos, heading=None, deep_block=False, step=None):
        """Generate 6G measurement with optional deep blockage.

        Args:
            true_pos:  2D ground-truth position [x, y].
            heading:   Unit heading vector [cosθ, sinθ].
            deep_block: If True, apply severe NLOS bias (Exponential μ=25 m).
            step:      Current simulation step (for multipath outlier injection).

        Returns:
            z_meas (ndarray): Noisy 2D position measurement.
            is_nlos (bool):   True if NLOS (standard or deep) was applied.
            is_deep_block (bool): True if deep blockage was triggered.
        """
        true_pos = np.asarray(true_pos, dtype=float)
        x = true_pos[0]

        # Standard NLOS zone check (x-coordinate based)
        standard_nlos = self.nlos_x_range[0] < x < self.nlos_x_range[1]

        if deep_block:
            # ── Deep blockage: severe Exponential bias ──
            if heading is not None:
                heading = np.asarray(heading, dtype=float)
                norm = np.linalg.norm(heading)
                bias_dir = heading / norm if norm > 1e-9 else np.array([1.0, 0.0])
            else:
                bias_dir = np.array([1.0, 0.0])

            bias_magnitude = np.random.exponential(scale=self.mu_b_deep)
            b_nlos = bias_magnitude * bias_dir

            # Elevated scatter noise
            noise = np.random.normal(0.0, self.sigma_deep, 2)

            # Random multipath outlier spikes (occur ~30% of steps in deep block)
            if np.random.rand() < 0.30:
                outlier_mag = np.random.uniform(10.0, 20.0)
                outlier_angle = np.random.uniform(-np.pi, np.pi)
                outlier = outlier_mag * np.array([np.cos(outlier_angle),
                                                  np.sin(outlier_angle)])
                noise += outlier

            z_meas = true_pos + b_nlos + noise
            return z_meas, True, True

        elif standard_nlos:
            # ── Standard NLOS (Exponential μ=8 m, as in SixGSensor) ──
            if heading is not None:
                heading = np.asarray(heading, dtype=float)
                norm = np.linalg.norm(heading)
                bias_dir = heading / norm if norm > 1e-9 else np.array([1.0, 0.0])
            else:
                bias_dir = np.array([1.0, 0.0])

            bias_magnitude = np.random.exponential(scale=self.mu_b)
            b_nlos = bias_magnitude * bias_dir
            noise = np.random.normal(0.0, self.sigma_nlos, 2)
            z_meas = true_pos + b_nlos + noise
            return z_meas, True, False

        else:
            # ── LOS: zero-mean Gaussian ──
            noise = np.random.normal(0.0, self.sigma_los, 2)
            z_meas = true_pos + noise
            return z_meas, False, False


# ─────────────────────────────────────────────────────────────────────────────
def rmse(err):
    return np.sqrt(np.mean(err ** 2))


# ─────────────────────────────────────────────────────────────────────────────
# Main simulation
# ─────────────────────────────────────────────────────────────────────────────
def main():
    np.random.seed(SEED)

    # ── Initialise objects ──
    sensor = DenseUrbanSixGSensor()
    uwb = UWB(std_dev=0.1)

    ego = Vehicle(start_pos=[0.0, 0.0], velocity=10.0, name="Ego")
    target = Vehicle(start_pos=[20.0, 0.0], velocity=10.0, name="Target")

    x0 = np.array([20.0, 0.0, 10.0, 0.0])
    aekf = AEKF_Fusion(dt=DT, sigma_a=SIGMA_A, x0=x0.copy())
    sekf = StandardEKF(dt=DT, sigma_a=SIGMA_A, x0=x0.copy())

    # ── Storage ──
    hist_true = []
    hist_6g = []
    hist_aekf = []
    hist_sekf = []
    hist_nlos = []
    hist_deep_block = []
    hist_alpha = []
    hist_eps = []

    # ── Main loop ──
    turn_rate = 0.0
    for k in range(N_STEPS):
        # S-curve: gentle weave to create a more realistic urban trajectory
        if k < 80:
            turn_rate = 0.0
        elif k < 160:
            turn_rate = 0.02   # gentle right turn
        elif k < 240:
            turn_rate = -0.02  # gentle left turn
        elif k < 320:
            turn_rate = 0.01   # slight right
        else:
            turn_rate = 0.0    # straighten out

        ego.move(DT, turn_rate=0.0)
        target.move(DT, turn_rate=turn_rate)

        true_target_pos = target.state[:2]
        ego_pos = ego.state[:2]
        ego_heading = ego.state[3]

        # ── Determine if deep blockage is active ──
        deep_block = BLOCK_START <= k < BLOCK_END

        # ── 6G measurement ──
        leader_heading = np.array([np.cos(target.state[3]),
                                   np.sin(target.state[3])])
        z_6g, is_nlos, is_deep = sensor.read(
            true_target_pos, heading=leader_heading,
            deep_block=deep_block, step=k
        )

        # ── UWB measurements (AEKF only) ──
        active_labels = select_uwb_anchors(
            ego_pos, ego_heading, true_target_pos, ANCHOR_LOCAL
        )
        uwb_measurements = []
        for label in active_labels:
            anchor_local = ANCHOR_LOCAL[label]
            anchor_global = ego.get_sensor_global_pos(anchor_local)
            dist = uwb.range(anchor_global, true_target_pos)
            uwb_measurements.append((dist, anchor_global))

        # ── AEKF step ──
        x_aekf = aekf.step(z_6g, uwb_measurements)

        # ── Standard EKF step ──
        x_sekf = sekf.step(z_6g)

        # ── Store ──
        hist_true.append(true_target_pos.copy())
        hist_6g.append(z_6g.copy())
        hist_aekf.append(x_aekf[:2].copy())
        hist_sekf.append(x_sekf[:2].copy())
        hist_nlos.append(is_nlos)
        hist_deep_block.append(is_deep)
        hist_alpha.append(aekf.last_alpha)
        hist_eps.append(aekf.last_eps)

    # ── Convert to arrays ──
    hist_true = np.array(hist_true)
    hist_6g = np.array(hist_6g)
    hist_aekf = np.array(hist_aekf)
    hist_sekf = np.array(hist_sekf)
    hist_nlos = np.array(hist_nlos)
    hist_deep_block = np.array(hist_deep_block)
    hist_alpha = np.array(hist_alpha)
    hist_eps = np.array(hist_eps)

    # ── RMSE ──
    err_6g = np.linalg.norm(hist_6g - hist_true, axis=1)
    err_aekf = np.linalg.norm(hist_aekf - hist_true, axis=1)
    err_sekf = np.linalg.norm(hist_sekf - hist_true, axis=1)

    # ── Console output ──
    print("=" * 72)
    print("DENSE URBAN BLOCKAGE SCENARIO — AEKF vs Standard EKF")
    print(f"Deep blockage active: steps [{BLOCK_START}, {BLOCK_END}) "
          f"= {BLOCK_END-BLOCK_START} samples ({BLOCK_END*DT-BLOCK_START*DT:.1f} s)")
    print("=" * 72)
    print(f"{'Metric':<30} {'Raw 6G':>10} {'Std EKF':>10} {'AEKF':>10}")
    print("-" * 72)
    print(f"{'Overall RMSE (m)':<30} {rmse(err_6g):>10.3f} {rmse(err_sekf):>10.3f} {rmse(err_aekf):>10.3f}")

    nlos_only = hist_nlos
    if nlos_only.any():
        print(f"{'NLOS RMSE (m)':<30} {rmse(err_6g[nlos_only]):>10.3f} "
              f"{rmse(err_sekf[nlos_only]):>10.3f} {rmse(err_aekf[nlos_only]):>10.3f}")
    if (~hist_nlos).any():
        print(f"{'LOS RMSE (m)':<30} {rmse(err_6g[~hist_nlos]):>10.3f} "
              f"{rmse(err_sekf[~hist_nlos]):>10.3f} {rmse(err_aekf[~hist_nlos]):>10.3f}")

    deep_mask = hist_deep_block
    if deep_mask.any():
        print(f"{'Deep Block RMSE (m)':<30} {rmse(err_6g[deep_mask]):>10.3f} "
              f"{rmse(err_sekf[deep_mask]):>10.3f} {rmse(err_aekf[deep_mask]):>10.3f}")

    print(f"{'Max error (m)':<30} {err_6g.max():>10.2f} {err_sekf.max():>10.2f} {err_aekf.max():>10.2f}")

    imp_vs_raw = 100 * (1 - rmse(err_aekf) / rmse(err_6g))
    imp_vs_sekf = 100 * (1 - rmse(err_aekf) / rmse(err_sekf))
    print(f"{'AEKF vs Raw 6G':<30} {imp_vs_raw:>+9.1f}%")
    print(f"{'AEKF vs Std EKF':<30} {imp_vs_sekf:>+9.1f}%")

    if deep_mask.any():
        imp_deep_raw = 100 * (1 - rmse(err_aekf[deep_mask]) / rmse(err_6g[deep_mask]))
        imp_deep_sekf = 100 * (1 - rmse(err_aekf[deep_mask]) / rmse(err_sekf[deep_mask]))
        print(f"{'AEKF vs Raw (Deep Block)':<30} {imp_deep_raw:>+9.1f}%")
        print(f"{'AEKF vs StdEKF (Deep Block)':<30} {imp_deep_sekf:>+9.1f}%")

    print("=" * 72)

## ── Plotting ──
    plt.rcParams.update({
        'font.size': 14,         
        'axes.labelsize': 14,    
        'axes.titlesize': 15,     
        'xtick.labelsize': 12,   
        'ytick.labelsize': 12,   
        'legend.fontsize': 12    
    })

    nlos_idx = np.where(hist_nlos)[0]
    los_idx = np.where(~hist_nlos)[0]
    deep_idx = np.where(hist_deep_block)[0]
    steps_t = np.arange(N_STEPS) * DT

   
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    fig.suptitle(
        "Dense Urban Blockage Scenario — AEKF vs Standard EKF\n"
        f"(5 s deep blockage + multipath outliers, seed={SEED})",
        fontsize=18, fontweight='bold'
    )

    # ── Plot 1: Trajectory ──
    ax = axes[0, 0]
    if len(deep_idx) > 0:
        x_min = hist_true[deep_idx[0], 0]
        x_max = hist_true[deep_idx[-1], 0]
        ax.axvspan(x_min, x_max, color='red', alpha=0.12, label='Deep Blockage Zone')
    add_nlos_zone(ax, mode='x')
    ax.plot(hist_true[:, 0], hist_true[:, 1], color=COLOR_GT, ls='-', lw=2.5, label='Ground Truth')
    ax.scatter(hist_6g[los_idx, 0], hist_6g[los_idx, 1], c=COLOR_6G_LOS, s=SCATTER_SIZE, alpha=SCATTER_ALPHA, label='6G (LOS)')
    ax.scatter(hist_6g[nlos_idx, 0], hist_6g[nlos_idx, 1], c=COLOR_6G_NLOS, s=SCATTER_SIZE, alpha=SCATTER_ALPHA, label='6G (NLOS)')
    if len(deep_idx) > 0:
        ax.scatter(hist_6g[deep_idx, 0], hist_6g[deep_idx, 1], c='darkred', s=SCATTER_SIZE*2, alpha=0.8, label='6G (Deep Block)')
    ax.plot(hist_sekf[:, 0], hist_sekf[:, 1], color=COLOR_SEKF, ls='--', lw=2.5, label=f'Std EKF')
    ax.plot(hist_aekf[:, 0], hist_aekf[:, 1], color=COLOR_AEKF, ls='-', lw=2.5, label=f'AEKF Fusion')
    ax.set_xlabel(XLABEL_POS)
    ax.set_ylabel(YLABEL_POS)
    ax.set_title('Trajectory Comparison')

    ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5))
    ax.grid(True)

    # ── Plot 2: Position Error over time ──
    ax = axes[0, 1]
    ax.axvspan(BLOCK_START * DT, BLOCK_END * DT, color='red', alpha=0.15, label='Deep Blockage (5 s)')
    add_nlos_zone(ax, mode='time')
    ax.plot(steps_t, err_6g, color=COLOR_6G_NLOS, lw=1.0, alpha=0.4, label=f'Raw 6G')
    ax.plot(steps_t, err_sekf, color=COLOR_SEKF, lw=2.0, label=f'Std EKF')
    ax.plot(steps_t, err_aekf, color=COLOR_AEKF, lw=2.5, label=f'AEKF Fusion')
    if len(deep_idx) > 0:
        peak = deep_idx[np.argmax(err_sekf[deep_idx])]
        ax.annotate(f'Std EKF diverges:\n{err_sekf[peak]:.1f} m',
                    xy=(peak * DT, err_sekf[peak]), xytext=(peak * DT + 1.5, err_sekf[peak] + 5),
                    arrowprops=dict(arrowstyle='->', color=COLOR_SEKF), fontsize=12, color=COLOR_SEKF)
    ax.set_xlabel(XLABEL_TIME)
    ax.set_ylabel(YLABEL_ERR)
    ax.set_title('Position Error vs. Time')

    ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5))
    ax.grid(True)

    # ── Plot 3: Mahalanobis distance ──
    ax = axes[1, 0]
    ax.axvspan(BLOCK_START * DT, BLOCK_END * DT, color='red', alpha=0.15, label='Deep Blockage')
    add_nlos_zone(ax, mode='time')
    ax.plot(steps_t, hist_eps, color='purple', lw=2.0, label=r'Mahalanobis $\varepsilon_k$')
    ax.axhline(y=GAMMA_TH, color=COLOR_6G_NLOS, ls='--', lw=2.0, label=f'$\\gamma_{{th}}$ = {GAMMA_TH:.3f}')
    ax.set_xlabel(XLABEL_TIME)
    ax.set_ylabel(r'$\varepsilon_k$')
    ax.set_title('NLOS Detection: Mahalanobis Distance')

    ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5))
    ax.grid(True)

    # ── Plot 4: Inflation factor α_k ──
    ax = axes[1, 1]
    ax.axvspan(BLOCK_START * DT, BLOCK_END * DT, color='red', alpha=0.15, label='Deep Blockage (5 s)')
    add_nlos_zone(ax, mode='time')
    ax.plot(steps_t, hist_alpha, color='darkorange', lw=2.0, label=r'Inflation $\alpha_k$')
    if deep_mask.any():
        alpha_peak = np.max(hist_alpha[deep_mask])
        ax.annotate(f'$\\alpha_k \\approx {alpha_peak:.0f}$', xy=(BLOCK_START * DT + 1.0, alpha_peak), fontsize=12, color='darkorange', fontweight='bold')
    ax.axhline(y=1.0, color='grey', ls='--', lw=1.5, label=r'$\alpha=1$ (no inflation)')
    ax.set_xlabel(XLABEL_TIME)
    ax.set_ylabel(r'$\alpha_k$')
    ax.set_title('Adaptive Covariance Inflation Factor')
   
    ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5))
    ax.grid(True)

    
    plt.subplots_adjust(left=0.05, right=0.82, bottom=0.08, top=0.90, wspace=0.6, hspace=0.35)
    
    save_path = os.path.join(os.path.dirname(__file__), '..', 'images', 'dense_urban_blockage.png')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close(fig)

if __name__ == "__main__":
    main()