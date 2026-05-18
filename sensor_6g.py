"""
sensor_6g.py — 6G mmWave Positioning Sensor Model
===================================================
Models the physical error characteristics of a 6G mmWave positioning system
under both Line-of-Sight (LOS) and Non-Line-of-Sight (NLOS) conditions,
as defined in thesis Chapter 3, Section 3.3.1.

LOS noise:   v ~ N(0, sigma_los^2 · I)               (Eq. 3.7)
NLOS bias:   ||b_NLOS|| ~ Exp(1/mu_b), direction = heading  (Eq. 3.8–3.9)
NLOS noise:  v_NLOS ~ N(0, sigma_nlos^2 · I)         (Eq. 3.10)
"""

import numpy as np


class SixGSensor:
    """6G mmWave positioning sensor with physically-motivated NLOS error model.

    Parameters match thesis Section 3.3.1:
        sigma_los   = 0.2 m   (LOS Gaussian noise std dev)
        sigma_nlos  = 2.0 m   (NLOS elevated scattering noise std dev)
        mu_b        = 8.0 m   (mean NLOS exponential bias magnitude)
        nlos_x_range           (x-coordinate interval defining the NLOS zone)

    The NLOS bias vector b_NLOS has:
        magnitude ~ Exp(rate = 1/mu_b)    [heavy-tailed, always positive]
        direction  = unit heading vector   [bias is along propagation axis]
    """

    def __init__(self):
        # LOS noise std dev (m)  — Eq. 3.7
        self.sigma_los = 0.2

        # NLOS elevated scattering noise std dev (m)  — Eq. 3.10
        self.sigma_nlos = 2.0

        # Mean NLOS bias magnitude (m)  — Eq. 3.8; calibrated to simulation
        self.mu_b = 8.0

        # x-coordinate range of the NLOS blockage zone (m)
        # Must be consistent with baseline.py NLOS zone definition.
        self.nlos_x_range = (40.0, 70.0)

    def read(self, true_pos: np.ndarray, heading: np.ndarray | None = None):
        """Generate a noisy 6G position measurement.

        Args:
            true_pos: Ground-truth 2D position [x, y] of the target (m).
            heading:  Unit heading vector [cos θ, sin θ] of the target vehicle.
                      Used to direct the NLOS bias along the propagation axis
                      (Eq. 3.9). If None, defaults to +x direction [1, 0].

        Returns:
            z_meas (ndarray, shape (2,)): Noisy 2D position measurement (m).
            is_nlos (bool): True if the measurement was generated under NLOS.
        """
        true_pos = np.asarray(true_pos, dtype=float)
        x = true_pos[0]

        is_nlos = self.nlos_x_range[0] < x < self.nlos_x_range[1]

        if is_nlos:
            # Bias magnitude drawn from Exponential distribution  (Eq. 3.8)
            bias_magnitude = np.random.exponential(scale=self.mu_b)

            # Bias direction = unit heading vector of the target  (Eq. 3.9)
            if heading is not None:
                heading = np.asarray(heading, dtype=float)
                norm = np.linalg.norm(heading)
                bias_dir = heading / norm if norm > 1e-9 else np.array([1.0, 0.0])
            else:
                bias_dir = np.array([1.0, 0.0])

            b_nlos = bias_magnitude * bias_dir

            # Elevated Gaussian scattering noise  (Eq. 3.10)
            noise = np.random.normal(0.0, self.sigma_nlos, 2)
            z_meas = true_pos + b_nlos + noise
        else:
            # LOS: small zero-mean Gaussian noise  (Eq. 3.7)
            noise = np.random.normal(0.0, self.sigma_los, 2)
            z_meas = true_pos + noise

        return z_meas, is_nlos


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    true_xs = np.linspace(0, 100, 200)
    true_ys = np.zeros_like(true_xs)
    true_path = np.column_stack((true_xs, true_ys))

    sensor_6g = SixGSensor()
    meas_6g = []
    nlos_flags = []

    for pos in true_path:
        z, flag = sensor_6g.read(pos)
        meas_6g.append(z)
        nlos_flags.append(flag)

    meas_6g = np.array(meas_6g)

    plt.figure(figsize=(10, 5))
    plt.plot(true_path[:, 0], true_path[:, 1], 'k-', linewidth=2, label="Ground Truth")

    los_idx  = [i for i, f in enumerate(nlos_flags) if not f]
    nlos_idx = [i for i, f in enumerate(nlos_flags) if f]

    plt.scatter(meas_6g[los_idx, 0],  meas_6g[los_idx, 1],
                c='g', s=10, alpha=0.6, label="6G (LOS)")
    plt.scatter(meas_6g[nlos_idx, 0], meas_6g[nlos_idx, 1],
                c='r', s=10, alpha=0.6, label="6G (NLOS — Exp bias)")

    nlos_lo, nlos_hi = sensor_6g.nlos_x_range
    plt.axvspan(nlos_lo, nlos_hi, color='red', alpha=0.08, label="NLOS Zone")

    plt.title("6G Positioning Simulation: LOS vs NLOS (Exponential Bias)")
    plt.xlabel("X Position (m)")
    plt.ylabel("Y Position (m)")
    plt.legend()
    plt.grid(True)
    plt.axis('equal')
    plt.tight_layout()
    plt.show()
