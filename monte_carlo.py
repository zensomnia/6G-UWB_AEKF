"""
monte_carlo.py — Monte Carlo validation for AEKF vs Standard EKF vs Raw 6G
===========================================================================
Runs 50 independent trials with different random seeds on the same trajectory.
Produces:
  - results_summary.json  (verified metrics for Chapter 4)
  - ../images/monte_carlo_results.png  (box plot + CDF)
"""

import json
import numpy as np
import matplotlib.pyplot as plt

from aekf_fusion import AEKF_Fusion, select_uwb_anchors, GAMMA_TH
from baseline_ekf import StandardEKF
from sensor_6g import SixGSensor
from sensor_uwb import Vehicle, UWB
from plot_config import (
    SEED, FIGSIZE_2PANEL, FIGSIZE_4PANEL,
    COLOR_6G_NLOS, COLOR_AEKF, COLOR_SEKF,
    XLABEL_TIME, YLABEL_ERR, LEGEND_FONTSIZE,
    add_nlos_zone, save_figure,
)

# ── Simulation parameters (must match main_simulator.py) ──
DT = 0.1
N_STEPS = 200
N_TRIALS = 50
HALF_W, HALF_L = 0.9, 2.25
ANCHOR_LOCAL = {
    'A': np.array([HALF_L,  HALF_W]),
    'B': np.array([HALF_L, -HALF_W]),
    'C': np.array([-HALF_L, -HALF_W]),
    'D': np.array([-HALF_L,  HALF_W]),
}
x0 = np.array([20.0, 0.0, 10.0, 0.0])


def rmse(e):
    return float(np.sqrt(np.mean(e ** 2)))


def run_single_trial(seed):
    """Run one simulation trial, return per-step errors and NLOS flags."""
    np.random.seed(seed)
    s6 = SixGSensor()
    u = UWB(std_dev=0.1)
    ego = Vehicle([0, 0], 10.0)
    tgt = Vehicle([20, 0], 10.0)
    aekf = AEKF_Fusion(dt=DT, sigma_a=1.0, x0=x0.copy())
    sekf = StandardEKF(dt=DT, sigma_a=1.0, x0=x0.copy())

    ht, hg, ha, hs, hn = [], [], [], [], []
    h_eps, h_alpha = [], []
    turn = 0.0

    for k in range(N_STEPS):
        if k == 80:
            turn = 0.03
        ego.move(DT)
        tgt.move(DT, turn_rate=turn)
        heading = np.array([np.cos(tgt.state[3]), np.sin(tgt.state[3])])
        z, nlos = s6.read(tgt.state[:2], heading)
        labs = select_uwb_anchors(ego.state[:2], ego.state[3], tgt.state[:2], ANCHOR_LOCAL)
        um = [
            (u.range(ego.get_sensor_global_pos(ANCHOR_LOCAL[l]), tgt.state[:2]),
             ego.get_sensor_global_pos(ANCHOR_LOCAL[l]))
            for l in labs
        ]
        xa = aekf.step(z, um)
        xs = sekf.step(z)

        ht.append(tgt.state[:2].copy())
        hg.append(z.copy())
        ha.append(xa[:2].copy())
        hs.append(xs[:2].copy())
        hn.append(nlos)
        h_eps.append(aekf.last_eps)
        h_alpha.append(aekf.last_alpha)

    T = np.array(ht); G = np.array(hg); A = np.array(ha)
    S = np.array(hs); NF = np.array(hn)
    return {
        'err_6g': np.linalg.norm(G - T, axis=1),
        'err_aekf': np.linalg.norm(A - T, axis=1),
        'err_sekf': np.linalg.norm(S - T, axis=1),
        'nlos': NF,
        'eps': np.array(h_eps),
        'alpha': np.array(h_alpha),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Run Monte Carlo
# ─────────────────────────────────────────────────────────────────────────────
print(f"Running {N_TRIALS} Monte Carlo trials...")

mc = {'raw_all': [], 'sekf_all': [], 'aekf_all': [],
      'raw_nlos': [], 'sekf_nlos': [], 'aekf_nlos': [],
      'raw_los': [], 'sekf_los': [], 'aekf_los': [],
      'raw_max': [], 'sekf_max': [], 'aekf_max': [],
      'nlos_tp': [], 'nlos_fp': []}

seed42_result = None

for trial in range(N_TRIALS):
    seed = trial
    r = run_single_trial(seed)
    e6, ea, es, nf = r['err_6g'], r['err_aekf'], r['err_sekf'], r['nlos']

    mc['raw_all'].append(rmse(e6))
    mc['sekf_all'].append(rmse(es))
    mc['aekf_all'].append(rmse(ea))
    mc['raw_max'].append(float(e6.max()))
    mc['sekf_max'].append(float(es.max()))
    mc['aekf_max'].append(float(ea.max()))

    if nf.any():
        mc['raw_nlos'].append(rmse(e6[nf]))
        mc['sekf_nlos'].append(rmse(es[nf]))
        mc['aekf_nlos'].append(rmse(ea[nf]))
    if (~nf).any():
        mc['raw_los'].append(rmse(e6[~nf]))
        mc['sekf_los'].append(rmse(es[~nf]))
        mc['aekf_los'].append(rmse(ea[~nf]))

    # NLOS detection stats (from AEKF's chi-square gate)
    detected_nlos = r['eps'] > GAMMA_TH
    if nf.any():
        mc['nlos_tp'].append(float(np.sum(detected_nlos & nf) / np.sum(nf)))
    if (~nf).any():
        mc['nlos_fp'].append(float(np.sum(detected_nlos & ~nf) / np.sum(~nf)))

    if seed == SEED:
        seed42_result = r

# ── Also get seed=42 single-run results ──
r42 = run_single_trial(SEED)

# ─────────────────────────────────────────────────────────────────────────────
# Print results
# ─────────────────────────────────────────────────────────────────────────────
def ms(arr):
    a = np.array(arr)
    return f"{a.mean():.3f} +/- {a.std():.3f}"

print()
print("=" * 75)
print(f"MONTE CARLO RESULTS ({N_TRIALS} trials, seeds 0-{N_TRIALS-1})")
print("=" * 75)
print(f"{'Metric':<25} {'Raw 6G':>15} {'Std EKF':>15} {'AEKF':>15}")
print("-" * 75)
print(f"{'Overall RMSE (m)':<25} {ms(mc['raw_all']):>15} {ms(mc['sekf_all']):>15} {ms(mc['aekf_all']):>15}")
print(f"{'NLOS RMSE (m)':<25} {ms(mc['raw_nlos']):>15} {ms(mc['sekf_nlos']):>15} {ms(mc['aekf_nlos']):>15}")
print(f"{'LOS RMSE (m)':<25} {ms(mc['raw_los']):>15} {ms(mc['sekf_los']):>15} {ms(mc['aekf_los']):>15}")
print(f"{'Max Error (m)':<25} {ms(mc['raw_max']):>15} {ms(mc['sekf_max']):>15} {ms(mc['aekf_max']):>15}")
print("-" * 75)

ra = np.array(mc['raw_all']); sa = np.array(mc['sekf_all']); aa = np.array(mc['aekf_all'])
print(f"{'AEKF vs Raw 6G':<25} {100*(1-aa.mean()/ra.mean()):>+14.1f}%")
print(f"{'AEKF vs Std EKF':<25} {100*(1-aa.mean()/sa.mean()):>+14.1f}%")
print(f"{'StdEKF vs Raw 6G':<25} {100*(1-sa.mean()/ra.mean()):>+14.1f}%")

tpr = np.array(mc['nlos_tp']); fpr = np.array(mc['nlos_fp'])
print(f"\n{'NLOS Detection TPR':<25} {tpr.mean():.3f} +/- {tpr.std():.3f}")
print(f"{'NLOS Detection FPR':<25} {fpr.mean():.3f} +/- {fpr.std():.3f}")
print("=" * 75)

# ─────────────────────────────────────────────────────────────────────────────
# Save results_summary.json
# ─────────────────────────────────────────────────────────────────────────────
e6_42, es_42, ea_42, nf_42 = r42['err_6g'], r42['err_sekf'], r42['err_aekf'], r42['nlos']

summary = {
    "seed": SEED,
    "n_steps": N_STEPS,
    "dt": DT,
    "monte_carlo_trials": N_TRIALS,
    "single_run_seed42": {
        "raw_6g":  {"rmse_overall": rmse(e6_42), "rmse_los": rmse(e6_42[~nf_42]), "rmse_nlos": rmse(e6_42[nf_42]), "max_error": float(e6_42.max())},
        "std_ekf": {"rmse_overall": rmse(es_42), "rmse_los": rmse(es_42[~nf_42]), "rmse_nlos": rmse(es_42[nf_42]), "max_error": float(es_42.max())},
        "aekf":    {"rmse_overall": rmse(ea_42), "rmse_los": rmse(ea_42[~nf_42]), "rmse_nlos": rmse(ea_42[nf_42]), "max_error": float(ea_42.max())},
    },
    "monte_carlo": {
        "raw_6g":  {"rmse_mean": float(ra.mean()), "rmse_std": float(ra.std())},
        "std_ekf": {"rmse_mean": float(sa.mean()), "rmse_std": float(sa.std())},
        "aekf":    {"rmse_mean": float(aa.mean()), "rmse_std": float(aa.std())},
        "nlos": {
            "raw_6g":  {"rmse_mean": float(np.mean(mc['raw_nlos'])),  "rmse_std": float(np.std(mc['raw_nlos']))},
            "std_ekf": {"rmse_mean": float(np.mean(mc['sekf_nlos'])), "rmse_std": float(np.std(mc['sekf_nlos']))},
            "aekf":    {"rmse_mean": float(np.mean(mc['aekf_nlos'])), "rmse_std": float(np.std(mc['aekf_nlos']))},
        },
    },
    "improvement_pct": {
        "aekf_vs_raw_6g": round(100*(1-aa.mean()/ra.mean()), 1),
        "aekf_vs_std_ekf": round(100*(1-aa.mean()/sa.mean()), 1),
        "std_ekf_vs_raw_6g": round(100*(1-sa.mean()/ra.mean()), 1),
    },
    "nlos_detection": {
        "true_positive_rate_mean": round(float(tpr.mean()), 3),
        "true_positive_rate_std": round(float(tpr.std()), 3),
        "false_positive_rate_mean": round(float(fpr.mean()), 3),
        "false_positive_rate_std": round(float(fpr.std()), 3),
    },
    "parameters": {
        "sigma_los": 0.2, "sigma_nlos": 2.0, "mu_b": 8.0,
        "sigma_uwb": 0.1, "sigma_a": 1.0, "gamma_th": round(GAMMA_TH, 3),
        "nlos_zone": [40.0, 70.0],
        "vehicle_speed": 10.0, "turn_rate": 0.03, "turn_onset_step": 80,
    },
}

with open("results_summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print("\nSaved: results_summary.json")

# ─────────────────────────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle(f"Monte Carlo Validation ({N_TRIALS} trials)", fontsize=13, fontweight='bold')

# ── Plot 1: Box plot of RMSE distributions ──
ax = axes[0]
data = [mc['raw_all'], mc['sekf_all'], mc['aekf_all']]
bp = ax.boxplot(data, labels=['Raw 6G', 'Std EKF', 'AEKF'], patch_artist=True,
                medianprops=dict(color='black', lw=2))
colors = [COLOR_6G_NLOS, COLOR_SEKF, COLOR_AEKF]
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
ax.set_ylabel('Overall RMSE (m)')
ax.set_title('RMSE Distribution Across Trials')
ax.grid(axis='y')

# ── Plot 2: Box plot NLOS RMSE ──
ax = axes[1]
data_nlos = [mc['raw_nlos'], mc['sekf_nlos'], mc['aekf_nlos']]
bp2 = ax.boxplot(data_nlos, labels=['Raw 6G', 'Std EKF', 'AEKF'], patch_artist=True,
                 medianprops=dict(color='black', lw=2))
for patch, color in zip(bp2['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
ax.set_ylabel('NLOS RMSE (m)')
ax.set_title('NLOS-Only RMSE Distribution')
ax.grid(axis='y')

# ── Plot 3: CDF of position error (seed=42 representative trial) ──
ax = axes[2]
for err, color, label in [
    (r42['err_6g'],   COLOR_6G_NLOS, 'Raw 6G'),
    (r42['err_sekf'], COLOR_SEKF,    'Std EKF'),
    (r42['err_aekf'], COLOR_AEKF,    'AEKF'),
]:
    sorted_err = np.sort(err)
    cdf = np.arange(1, len(sorted_err)+1) / len(sorted_err)
    ax.plot(sorted_err, cdf, color=color, lw=2, label=label)
ax.set_xlabel(YLABEL_ERR)
ax.set_ylabel('CDF')
ax.set_title('Cumulative Position Error (seed=42)')
ax.legend(fontsize=LEGEND_FONTSIZE)
ax.grid(True)
ax.set_xlim(0, 15)

plt.tight_layout()
save_figure(fig, 'monte_carlo_results.png')
plt.show()
