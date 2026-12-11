"""
baseline_ekf.py — Standard EKF Baseline (6G Only, No UWB, No Adaptation)
=========================================================================
Implements Baseline 1-A from the simulation validation summary:
  - Same CV motion model and Q matrix as AEKF (Eq. 3.3–3.4)
  - 6G measurement update with FIXED R = R_LOS (no chi-square gating)
  - NO UWB fusion
  - NO adaptive covariance inflation

This isolates the contribution of UWB anchors and adaptive R by providing
a filtered baseline (unlike baseline.py which uses raw unfiltered data).

Usage:
    python3 baseline_ekf.py
"""

import numpy as np
from aekf_fusion import build_F, build_Q, H_6G, SIGMA_LOS


class StandardEKF:
    """Standard Extended Kalman Filter using 6G measurements only.

    Identical process model to AEKF_Fusion but:
      - No UWB measurement updates
      - No chi-square NLOS detection
      - No adaptive R inflation (R = R_LOS always)

    This serves as the fair filtered baseline for evaluating the
    added value of UWB fusion and adaptive covariance mechanisms.
    """

    def __init__(
        self,
        dt: float,
        sigma_a: float = 1.0,
        sigma_los: float = SIGMA_LOS,
        x0: np.ndarray | None = None,
        P0: np.ndarray | None = None,
    ):
        self.F = build_F(dt)
        self.Q = build_Q(dt, sigma_a)
        self.H = H_6G.copy()
        self.R = (sigma_los ** 2) * np.eye(2)

        self.x = np.zeros(4) if x0 is None else np.asarray(x0, dtype=float)
        self.P = 100.0 * np.eye(4) if P0 is None else np.asarray(P0, dtype=float)

    def predict(self) -> np.ndarray:
        """CV prediction — identical to AEKF_Fusion.predict()."""
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x.copy()

    def update(self, z_6g: np.ndarray) -> np.ndarray:
        """6G measurement update with FIXED R (no adaptation).

        Standard Kalman update using Joseph form for numerical stability.
        R is always R_LOS regardless of innovation magnitude.
        """
        z_6g = np.asarray(z_6g, dtype=float)
        nu = z_6g - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = np.linalg.solve(S.T, (self.P @ self.H.T).T).T
        self.x = self.x + K @ nu

        # Joseph form
        I_KH = np.eye(4) - K @ self.H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T
        return self.x.copy()

    def step(self, z_6g: np.ndarray) -> np.ndarray:
        """Full step: predict then update."""
        self.predict()
        return self.update(z_6g)


# ─────────────────────────────────────────────────────────────────────────────
# Comparison runner
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from aekf_fusion import AEKF_Fusion, select_uwb_anchors, GAMMA_TH
    from sensor_6g import SixGSensor
    from sensor_uwb import Vehicle, UWB

    # ── Fixed seed for reproducibility ──
    SEED = 42
    DT = 0.1
    N_STEPS = 200
    NLOS_X_LO, NLOS_X_HI = 40.0, 70.0
    HALF_W, HALF_L = 0.9, 2.25
    ANCHOR_LOCAL = {
        'A': np.array([HALF_L,  HALF_W]),
        'B': np.array([HALF_L, -HALF_W]),
        'C': np.array([-HALF_L, -HALF_W]),
        'D': np.array([-HALF_L,  HALF_W]),
    }

    # ── Run with same seed for fair comparison ──
    x0 = np.array([20.0, 0.0, 10.0, 0.0])

    np.random.seed(SEED)

    sensor_6g = SixGSensor()
    uwb = UWB(std_dev=0.1)
    ego = Vehicle([0.0, 0.0], 10.0, name="Ego")
    target = Vehicle([20.0, 0.0], 10.0, name="Target")

    aekf = AEKF_Fusion(dt=DT, sigma_a=1.0, x0=x0.copy())
    sekf = StandardEKF(dt=DT, sigma_a=1.0, x0=x0.copy())

    hist_true, hist_6g, hist_aekf, hist_sekf = [], [], [], []
    hist_nlos = []

    turn_rate = 0.0
    for k in range(N_STEPS):
        if k == 80:
            turn_rate = 0.03

        ego.move(DT, turn_rate=0.0)
        target.move(DT, turn_rate=turn_rate)

        true_pos = target.state[:2]
        heading = np.array([np.cos(target.state[3]), np.sin(target.state[3])])

        # ── Same 6G measurement for both filters ──
        z_6g, is_nlos = sensor_6g.read(true_pos, heading=heading)

        # ── UWB measurements (only used by AEKF) ──
        labels = select_uwb_anchors(
            ego.state[:2], ego.state[3], true_pos, ANCHOR_LOCAL
        )
        uwb_meas = []
        for label in labels:
            a_global = ego.get_sensor_global_pos(ANCHOR_LOCAL[label])
            d = uwb.range(a_global, true_pos)
            uwb_meas.append((d, a_global))

        # ── AEKF step (6G + UWB + adaptation) ──
        x_aekf = aekf.step(z_6g, uwb_meas)

        # ── Standard EKF step (6G only, fixed R) ──
        x_sekf = sekf.step(z_6g)

        hist_true.append(true_pos.copy())
        hist_6g.append(z_6g.copy())
        hist_aekf.append(x_aekf[:2].copy())
        hist_sekf.append(x_sekf[:2].copy())
        hist_nlos.append(is_nlos)

    # ── Convert to arrays ──
    T  = np.array(hist_true)
    G  = np.array(hist_6g)
    A  = np.array(hist_aekf)
    SE = np.array(hist_sekf)
    NF = np.array(hist_nlos)

    err_6g   = np.linalg.norm(G  - T, axis=1)
    err_aekf = np.linalg.norm(A  - T, axis=1)
    err_sekf = np.linalg.norm(SE - T, axis=1)

    # ── RMSE computation ──
    def rmse(e):
        return np.sqrt(np.mean(e ** 2))

    print("=" * 70)
    print("BASELINE COMPARISON (seed={}, {} steps)".format(SEED, N_STEPS))
    print("=" * 70)
    print(f"{'Metric':<25} {'Raw 6G':>10} {'Std EKF':>10} {'AEKF':>10}")
    print("-" * 70)
    print(f"{'Overall RMSE (m)':<25} {rmse(err_6g):>10.3f} {rmse(err_sekf):>10.3f} {rmse(err_aekf):>10.3f}")

    if NF.any():
        print(f"{'NLOS RMSE (m)':<25} {rmse(err_6g[NF]):>10.3f} {rmse(err_sekf[NF]):>10.3f} {rmse(err_aekf[NF]):>10.3f}")
    if (~NF).any():
        print(f"{'LOS RMSE (m)':<25} {rmse(err_6g[~NF]):>10.3f} {rmse(err_sekf[~NF]):>10.3f} {rmse(err_aekf[~NF]):>10.3f}")

    print(f"{'Max error (m)':<25} {err_6g.max():>10.2f} {err_sekf.max():>10.2f} {err_aekf.max():>10.2f}")
    print(f"{'NLOS steps':<25} {NF.sum():>10d}")
    print("-" * 70)

    imp_vs_raw  = 100 * (1 - rmse(err_aekf) / rmse(err_6g))
    imp_vs_sekf = 100 * (1 - rmse(err_aekf) / rmse(err_sekf))
    print(f"{'AEKF vs Raw 6G':<25} {imp_vs_raw:>+9.1f}%")
    print(f"{'AEKF vs Std EKF':<25} {imp_vs_sekf:>+9.1f}%")

    if NF.any():
        imp_nlos_raw  = 100 * (1 - rmse(err_aekf[NF]) / rmse(err_6g[NF]))
        imp_nlos_sekf = 100 * (1 - rmse(err_aekf[NF]) / rmse(err_sekf[NF]))
        print(f"{'AEKF vs Raw (NLOS)':<25} {imp_nlos_raw:>+9.1f}%")
        print(f"{'AEKF vs StdEKF (NLOS)':<25} {imp_nlos_sekf:>+9.1f}%")

    print("=" * 70)

    # ── Plots ──
    from plot_config import (
        FIGSIZE_4PANEL, COLOR_GT, COLOR_6G_LOS, COLOR_6G_NLOS,
        COLOR_AEKF, COLOR_SEKF, SCATTER_SIZE, SCATTER_ALPHA,
        XLABEL_POS, YLABEL_POS, XLABEL_TIME, YLABEL_ERR,
        LEGEND_FONTSIZE, add_nlos_zone, save_figure,
    )

    nlos_idx = np.where(NF)[0]
    los_idx  = np.where(~NF)[0]
    steps    = np.arange(N_STEPS) * DT

    fig, axes = plt.subplots(2, 2, figsize=FIGSIZE_4PANEL)
    fig.suptitle(
        "Fair Baseline Comparison: Raw 6G vs Standard EKF vs AEKF\n"
        f"(seed={SEED}, {N_STEPS} steps, Δt={DT}s)",
        fontsize=13, fontweight='bold'
    )

    # ── Plot 1: Trajectory ──
    ax = axes[0, 0]
    add_nlos_zone(ax, mode='x')
    ax.plot(T[:, 0],  T[:, 1],  color=COLOR_GT, ls='-', lw=2.5, label='Ground Truth')
    ax.scatter(G[nlos_idx, 0], G[nlos_idx, 1],
               c=COLOR_6G_NLOS, s=SCATTER_SIZE, alpha=SCATTER_ALPHA, label='6G (NLOS)')
    ax.scatter(G[los_idx, 0],  G[los_idx, 1],
               c=COLOR_6G_LOS, s=SCATTER_SIZE, alpha=SCATTER_ALPHA-0.1, label='6G (LOS)')
    ax.plot(SE[:, 0], SE[:, 1], color=COLOR_SEKF, ls='--', lw=2,
            label=f'Std EKF (RMSE={rmse(err_sekf):.2f} m)')
    ax.plot(A[:, 0],  A[:, 1],  color=COLOR_AEKF, ls='--', lw=2,
            label=f'AEKF (RMSE={rmse(err_aekf):.2f} m)')
    ax.set_xlabel(XLABEL_POS); ax.set_ylabel(YLABEL_POS)
    ax.set_title('Trajectory Comparison'); ax.legend(fontsize=LEGEND_FONTSIZE); ax.grid(True)

    # ── Plot 2: Error over time ──
    ax = axes[0, 1]
    add_nlos_zone(ax, mode='time')
    ax.plot(steps, err_6g,   color=COLOR_6G_NLOS, lw=1, alpha=0.5,
            label=f'Raw 6G ({rmse(err_6g):.2f} m)')
    ax.plot(steps, err_sekf, color=COLOR_SEKF, lw=1.5,
            label=f'Std EKF ({rmse(err_sekf):.2f} m)')
    ax.plot(steps, err_aekf, color=COLOR_AEKF, lw=1.5,
            label=f'AEKF ({rmse(err_aekf):.2f} m)')
    ax.set_xlabel(XLABEL_TIME); ax.set_ylabel(YLABEL_ERR)
    ax.set_title('Position Error vs Time'); ax.legend(fontsize=LEGEND_FONTSIZE); ax.grid(True)

    # ── Plot 3: NLOS-zone zoom ──
    ax = axes[1, 0]
    nlos_time_lo = (nlos_idx[0] * DT) if len(nlos_idx) > 0 else 0
    nlos_time_hi = (nlos_idx[-1] * DT) if len(nlos_idx) > 0 else 0
    margin = 1.0
    add_nlos_zone(ax, mode='time')
    ax.plot(steps, err_sekf, color=COLOR_SEKF, lw=2, label='Std EKF')
    ax.plot(steps, err_aekf, color=COLOR_AEKF, lw=2, label='AEKF')
    ax.set_xlim(nlos_time_lo - margin, nlos_time_hi + margin)
    ax.set_xlabel(XLABEL_TIME); ax.set_ylabel(YLABEL_ERR)
    ax.set_title('NLOS Zone Detail (Std EKF vs AEKF)')
    ax.legend(fontsize=LEGEND_FONTSIZE); ax.grid(True)

    # ── Plot 4: Bar chart comparison ──
    ax = axes[1, 1]
    methods = ['Raw 6G', 'Std EKF\n(6G only)', 'AEKF\n(6G+UWB)']
    overall = [rmse(err_6g), rmse(err_sekf), rmse(err_aekf)]
    nlos_rmses = [rmse(err_6g[NF]), rmse(err_sekf[NF]), rmse(err_aekf[NF])] if NF.any() else [0,0,0]

    x_bar = np.arange(len(methods))
    w = 0.35
    bars1 = ax.bar(x_bar - w/2, overall, w, label='Overall RMSE',
                   color=[COLOR_6G_NLOS, COLOR_SEKF, COLOR_AEKF])
    bars2 = ax.bar(x_bar + w/2, nlos_rmses, w, label='NLOS RMSE',
                   color=[COLOR_6G_NLOS, COLOR_SEKF, COLOR_AEKF], alpha=0.6)
    ax.set_xticks(x_bar); ax.set_xticklabels(methods)
    ax.set_ylabel('RMSE (m)'); ax.set_title('RMSE Comparison')
    ax.legend(fontsize=LEGEND_FONTSIZE); ax.grid(axis='y')

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f'{bar.get_height():.2f}', ha='center', va='bottom', fontsize=8)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f'{bar.get_height():.2f}', ha='center', va='bottom', fontsize=8)

    plt.tight_layout(w_pad=3.0, h_pad=3.5, rect=[0, 0, 1, 0.96])
    save_figure(fig, 'baseline_comparison.png')
    plt.show()
