"""
plot_config.py — Shared plot style constants for all simulation scripts
========================================================================
Ensures consistent colors, labels, and DPI across:
  main_simulator.py, baseline_ekf.py, monte_carlo.py
"""

import os
import matplotlib.pyplot as plt

# ── Random seed for reproducibility ──
SEED = 42

# ── Output directory (relative to Source Code/) ──
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'images')

# ── Figure dimensions ──
FIGSIZE_4PANEL = (14, 10)
FIGSIZE_2PANEL = (14, 6)
DPI = 300

# ── NLOS zone ──
NLOS_X_LO = 40.0
NLOS_X_HI = 70.0
NLOS_ZONE_COLOR = '#FFF9C4'
NLOS_ZONE_ALPHA = 0.5

# ── Line styles ──
COLOR_GT       = 'black'
COLOR_6G_LOS   = '#2ecc71'
COLOR_6G_NLOS  = '#e74c3c'
COLOR_AEKF     = '#2980b9'
COLOR_SEKF     = '#e67e22'

SCATTER_SIZE   = 8
SCATTER_ALPHA  = 0.4

# ── Axis labels ──
XLABEL_POS  = 'X Position (m)'
YLABEL_POS  = 'Y Position (m)'
XLABEL_TIME = 'Time (s)'
YLABEL_ERR  = 'Position Error (m)'

# ── Legend ──
LEGEND_FONTSIZE = 8


def add_nlos_zone(ax, mode='x'):
    """Highlight the NLOS zone on an axes."""
    if mode == 'x':
        ax.axvspan(NLOS_X_LO, NLOS_X_HI,
                   color=NLOS_ZONE_COLOR, alpha=NLOS_ZONE_ALPHA, label='NLOS Zone')
    elif mode == 'time':
        ax.axvspan(NLOS_X_LO / 10, NLOS_X_HI / 10,
                   color=NLOS_ZONE_COLOR, alpha=NLOS_ZONE_ALPHA, label='NLOS Zone')


def save_figure(fig, filename):
    """Save figure to the thesis images/ directory at publication DPI."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=DPI, bbox_inches='tight')
    print(f"Saved: {path}")
