"""
aekf_fusion.py — Adaptive Extended Kalman Filter for 6G + UWB Sensor Fusion
=============================================================================
Strictly implements the mathematical model defined in Chapter 3 of the thesis:
  "Robust 6G Vehicular Positioning under NLOS Conditions via
   Adaptive EKF and UWB Fusion"

Notation mirrors the thesis exactly:
  x_k     = [p_x, p_y, v_x, v_y]^T          (Eq. 3.1)
  F       = state transition matrix           (Eq. 3.3)
  Q       = process noise covariance          (Eq. 3.4)
  H_6G    = 6G observation matrix             (Eq. 3.6)
  R_LOS   = LOS measurement noise covariance  (Eq. 3.7)
  H_UWB   = UWB Jacobian (per anchor)         (Eq. 3.13–3.14)
  eps_k   = Mahalanobis distance              (Eq. 3.16)
  gamma_th= chi-square threshold              (Eq. 3.17–3.18)
  alpha_k = inflation factor                  (Eq. 3.20)
  R_k     = adapted covariance               (Eq. 3.19)
"""

import numpy as np
from scipy.stats import chi2


# ─────────────────────────────────────────────────────────────────────────────
# Helper: build F matrix  (Eq. 3.3)
# ─────────────────────────────────────────────────────────────────────────────
def build_F(dt: float) -> np.ndarray:
    """State transition matrix for the Constant Velocity (CV) model.

    Args:
        dt: Sampling interval Δt (seconds).

    Returns:
        F (4×4 ndarray) as defined in Eq. 3.3.
    """
    return np.array([
        [1, 0, dt, 0],
        [0, 1, 0, dt],
        [0, 0, 1,  0],
        [0, 0, 0,  1],
    ], dtype=float)


# ─────────────────────────────────────────────────────────────────────────────
# Helper: build Q matrix  (Eq. 3.4)
# ─────────────────────────────────────────────────────────────────────────────
def build_Q(dt: float, sigma_a: float = 1.0) -> np.ndarray:
    """Process noise covariance for the CV model with white-noise acceleration.

    Derived from integrating a continuous white-noise acceleration model over Δt.
    State ordering: [p_x, p_y, v_x, v_y].

    Args:
        dt:      Sampling interval Δt (seconds).
        sigma_a: Acceleration noise std dev (m/s²). Default = 1.0 m/s².

    Returns:
        Q (4×4 ndarray) as defined in Eq. 3.4.
    """
    dt2 = dt ** 2
    dt3 = dt ** 3
    dt4 = dt ** 4
    Q = np.array([
        [dt4 / 4, 0,       dt3 / 2, 0      ],
        [0,       dt4 / 4, 0,       dt3 / 2],
        [dt3 / 2, 0,       dt2,     0      ],
        [0,       dt3 / 2, 0,       dt2    ],
    ]) * sigma_a ** 2
    return Q


# ─────────────────────────────────────────────────────────────────────────────
# Constants matching thesis Section 3.3
# ─────────────────────────────────────────────────────────────────────────────

# 6G observation matrix H_6G ∈ R^{2×4}  (Eq. 3.6)
H_6G = np.array([
    [1, 0, 0, 0],
    [0, 1, 0, 0],
], dtype=float)

# LOS measurement noise covariance R_LOS  (Eq. 3.7)
SIGMA_LOS = 0.2        # m  — LOS std dev (thesis Section 3.3.1)
R_LOS = (SIGMA_LOS ** 2) * np.eye(2)

# UWB noise std dev  (thesis Section 3.3.2)
SIGMA_UWB = 0.1        # m

# Chi-square threshold: m=2 DOF, alpha_sig=0.05 → γ_th ≈ 5.991  (Eq. 3.18)
DOF = 2                # dimension of z_6G
ALPHA_SIG = 0.05       # significance level
GAMMA_TH = chi2.ppf(1.0 - ALPHA_SIG, df=DOF)   # ≈ 5.991


# ─────────────────────────────────────────────────────────────────────────────
class AEKF_Fusion:
    """Adaptive Extended Kalman Filter for heterogeneous 6G + UWB fusion.

    Implements Algorithm 3.1 from the thesis sequentially:
      1. Prediction step              (Eqs 3.2–3.4)
      2. 6G NLOS detection            (Eqs 3.15–3.18)
      3. Adaptive R inflation         (Eqs 3.19–3.20)
      4. 6G measurement update
      5. Sequential UWB updates       (Eqs 3.11–3.14)

    State vector: x = [p_x, p_y, v_x, v_y]^T  (Eq. 3.1)

    Args:
        dt:          Sampling interval Δt (seconds).
        sigma_a:     Process noise acceleration std dev (m/s²).
        sigma_uwb:   UWB ranging noise std dev (m).
        sigma_los:   6G LOS positioning noise std dev (m).
        gamma_th:    Chi-square detection threshold. Default = χ²(2, 0.95) ≈ 5.991.
        x0:          Initial state estimate (4-vector). Default = zeros.
        P0:          Initial covariance (4×4). Default = 100·I.
    """

    def __init__(
        self,
        dt: float,
        sigma_a: float = 1.0,
        sigma_uwb: float = SIGMA_UWB,
        sigma_los: float = SIGMA_LOS,
        gamma_th: float = GAMMA_TH,
        x0: np.ndarray | None = None,
        P0: np.ndarray | None = None,
    ):
        self.dt = dt
        self.sigma_uwb = sigma_uwb
        self.gamma_th = gamma_th

        # Build fixed matrices
        self.F = build_F(dt)                          # Eq. 3.3
        self.Q = build_Q(dt, sigma_a)                 # Eq. 3.4
        self.H_6G = H_6G.copy()                       # Eq. 3.6
        self.R_LOS = (sigma_los ** 2) * np.eye(2)     # Eq. 3.7

        # State and covariance
        self.x = np.zeros(4) if x0 is None else np.asarray(x0, dtype=float)
        self.P = 100.0 * np.eye(4) if P0 is None else np.asarray(P0, dtype=float)

        # Diagnostics written every step for logging / plotting
        self.last_nlos_detected: bool = False
        self.last_alpha: float = 1.0
        self.last_eps: float = 0.0

    # ─────────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────────

    def predict(self) -> np.ndarray:
        """Prediction step: propagate state and covariance via CV model.

        x̂_{k|k-1} = F · x̂_{k-1}              (Eq. 3.2)
        P_{k|k-1}  = F · P_{k-1} · F^T + Q    (Eq. 3.4)

        Returns:
            x_prior (4-vector): prior state estimate x̂_{k|k-1}.
        """
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x.copy()

    def update_6g(self, z_6g: np.ndarray) -> np.ndarray:
        """6G measurement update with adaptive NLOS covariance inflation.

        Computes the innovation, evaluates the Mahalanobis distance against the
        chi-square gate (Eq. 3.18), inflates R proportionally (Eq. 3.19–3.20),
        then performs the standard linear Kalman update using the numerically
        stable Joseph form for the covariance.

        Args:
            z_6g: 6G position measurement [z_x, z_y]^T (metres).

        Returns:
            x_post (4-vector): posterior state after 6G update.
        """
        z_6g = np.asarray(z_6g, dtype=float)

        # Innovation ν_k = z_{6G,k} − H_6G · x̂_{k|k-1}   (Eq. 3.15)
        nu = z_6g - self.H_6G @ self.x

        # Innovation covariance using R_LOS for the detection gate  (Eq. 3.16)
        S_detect = self.H_6G @ self.P @ self.H_6G.T + self.R_LOS

        # Mahalanobis distance ε_k = ν^T · S^{-1} · ν  (Eq. 3.17)
        # Use solve for numerical stability instead of explicit inversion.
        eps = float(nu @ np.linalg.solve(S_detect, nu))
        self.last_eps = eps

        # Chi-square NLOS gate  (Eq. 3.18)
        if eps > self.gamma_th:
            alpha = eps / self.gamma_th               # Eq. 3.20
            R_k = alpha * self.R_LOS                  # Eq. 3.19
            self.last_nlos_detected = True
            self.last_alpha = alpha
        else:
            R_k = self.R_LOS
            self.last_nlos_detected = False
            self.last_alpha = 1.0

        # Kalman update with the adapted R_k
        S_k = self.H_6G @ self.P @ self.H_6G.T + R_k
        K = np.linalg.solve(S_k.T, (self.P @ self.H_6G.T).T).T
        self.x = self.x + K @ nu

        # Joseph form: P = (I - KH)P(I - KH)^T + K·R·K^T
        # Guarantees symmetry and positive-semi-definiteness.
        I_KH = np.eye(4) - K @ self.H_6G
        self.P = I_KH @ self.P @ I_KH.T + K @ R_k @ K.T

        return self.x.copy()

    def update_uwb(self, z_uwb: float, anchor_pos: np.ndarray) -> np.ndarray:
        """UWB single-anchor EKF update (sequential, one anchor at a time).

        Uses the linearised Jacobian h'_{UWB,i} (Eqs 3.13–3.14).
        Scalar measurement allows a direct gain computation without matrix
        inversion, and uses the Joseph form for numerical stability.

        Args:
            z_uwb:      Scalar distance measurement from one UWB anchor (m).
            anchor_pos: 2-vector [a_x, a_y] — global position of the anchor (m).

        Returns:
            x_post (4-vector): posterior state after this anchor's update.
        """
        anchor_pos = np.asarray(anchor_pos, dtype=float)
        px, py = self.x[0], self.x[1]
        ax, ay = anchor_pos[0], anchor_pos[1]

        # Predicted range d̂_i  (Eq. 3.11)
        d_hat = np.sqrt((px - ax) ** 2 + (py - ay) ** 2)
        if d_hat < 1e-6:
            # Degenerate: anchor coincides with estimated position; skip update.
            return self.x.copy()

        # UWB residual  ν_{UWB,i} = z_{UWB,i} − d̂_i
        nu_uwb = float(z_uwb) - d_hat

        # Jacobian row h'_{UWB,i} ∈ R^{1×4}  (Eq. 3.14)
        h = np.array([
            (px - ax) / d_hat,
            (py - ay) / d_hat,
            0.0,
            0.0,
        ])

        # Scalar innovation variance s_i = h · P · h^T + σ²_{UWB}
        s_i = float(h @ self.P @ h) + self.sigma_uwb ** 2

        # Kalman gain vector k_i ∈ R^4
        k_i = (self.P @ h) / s_i

        # State update
        self.x = self.x + k_i * nu_uwb

        # Covariance update — Joseph form for scalar measurement:
        # P = (I - k·h^T) P (I - k·h^T)^T + σ²·k·k^T
        I_kh = np.eye(4) - np.outer(k_i, h)
        self.P = I_kh @ self.P @ I_kh.T + (self.sigma_uwb ** 2) * np.outer(k_i, k_i)

        return self.x.copy()

    def step(
        self,
        z_6g: np.ndarray,
        uwb_measurements: list[tuple[float, np.ndarray]],
    ) -> np.ndarray:
        """Full AEKF step: predict → 6G update → sequential UWB updates.

        Implements Algorithm 3.1 end-to-end.

        Args:
            z_6g:             6G measurement [z_x, z_y]^T (m).
            uwb_measurements: List of (distance_m, anchor_pos_2d) tuples
                              for each active anchor in S_k.

        Returns:
            x_k (4-vector): final posterior state estimate at time k.
        """
        self.predict()
        self.update_6g(z_6g)
        for dist, anchor in uwb_measurements:
            self.update_uwb(dist, anchor)
        return self.x.copy()


# ─────────────────────────────────────────────────────────────────────────────
# Sector-Based Dynamic Anchor Selection  (Eq. 3.17 in thesis)
# ─────────────────────────────────────────────────────────────────────────────

def select_uwb_anchors(
    ego_pos: np.ndarray,
    ego_heading: float,
    target_pos: np.ndarray,
    anchors: dict,
) -> list[str]:
    """Return the subset of anchor labels with unobstructed LOS to target.

    Implements the sector-based selection rule (thesis Eq. 3.17).
    The relative bearing φ is computed in the ego-vehicle body frame and
    mapped to one of four 90-degree sectors.

    Convention for anchor labels:
        A = front-left,  B = front-right
        C = rear-right,  D = rear-left

    Sector → selected anchors:
        φ ∈ (-π/2, +π/2]  → {A, B}   (target ahead)
        φ ∈ (+π/2, +π]    → {B, C}   (target to the right)
        φ ∈ (-π,  -π/2]   → {A, D}   (target to the left)
        (remainder)        → {C, D}   (target behind)

    Args:
        ego_pos:     [x, y] of ego vehicle centre (m).
        ego_heading: Heading θ_{ego} of ego vehicle (radians, from +x axis).
        target_pos:  [x, y] of target vehicle (m).
        anchors:     Dict mapping label → array-like [a_x, a_y].

    Returns:
        List of 2 anchor labels (subset of {'A','B','C','D'}).
    """
    delta = np.asarray(target_pos, dtype=float) - np.asarray(ego_pos, dtype=float)
    # Bearing of target in global frame, then rotated into ego body frame
    phi = np.arctan2(delta[1], delta[0]) - ego_heading
    # Wrap to (-π, π]
    phi = (phi + np.pi) % (2.0 * np.pi) - np.pi

    if -np.pi / 2 < phi <= np.pi / 2:
        return ['A', 'B']   # target ahead
    elif np.pi / 2 < phi <= np.pi:
        return ['B', 'C']   # target to the right
    elif -np.pi <= phi <= -np.pi / 2:
        return ['A', 'D']   # target to the left
    else:
        return ['C', 'D']   # target behind
