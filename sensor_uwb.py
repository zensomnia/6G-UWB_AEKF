"""
sensor_uwb.py — Vehicle Kinematics and UWB Ranging Sensor Models
=================================================================
Provides:
  Vehicle — simulated ground-truth vehicle using a CTRA-like kinematic model
            (constant speed + optional turn rate). Also computes global
            positions of onboard UWB anchors via rigid-body rotation.
  UWB     — Ultra-Wideband ranging sensor with Gaussian noise
            (σ_UWB = 0.1 m, thesis Section 3.3.2).

State vector of Vehicle: [x, y, v, theta]
  x, y  — 2D position (m)
  v     — scalar speed (m/s)
  theta — heading angle (rad, from + x axis)
"""

import numpy as np


class Vehicle:
    """Ground-truth vehicle with constant-speed + optional turn-rate kinematics.

    State: [x, y, v, theta]
        x, y  : 2D position (m)
        v     : scalar speed (m/s)
        theta : heading angle (rad)

    Physical dimensions (used to place UWB anchors in body frame):
        length = 4.5 m  (longitudinal, along heading)
        width  = 1.8 m  (lateral)
    """

    def __init__(self, start_pos: list, velocity: float, name: str = "Car"):
        # State: [x, y, v, theta]
        self.state = np.array([start_pos[0], start_pos[1], float(velocity), 0.0])
        self.name = name
        self.length = 4.5   # m — vehicle length (longitudinal dimension)
        self.width  = 1.8   # m — vehicle width  (lateral dimension)
        self.history: list = []

    def move(self, dt: float, turn_rate: float = 0.0) -> np.ndarray:
        """Advance vehicle state by one time step dt.

        Args:
            dt:        Time step (s).
            turn_rate: Angular rate dθ/dt (rad/s). Zero = straight line.

        Returns:
            Updated state array [x, y, v, theta].
        """
        x, y, v, theta = self.state
        theta += turn_rate * dt
        x += v * np.cos(theta) * dt
        y += v * np.sin(theta) * dt
        self.state = np.array([x, y, v, theta])
        self.history.append(self.state.copy())
        return self.state

    def get_sensor_global_pos(self, local_offset: np.ndarray | list) -> np.ndarray:
        """Transform a point from vehicle body frame to global frame.

        Uses the standard 2D rotation matrix:
            [gx]   [cos θ  -sin θ] [dx]   [x_car]
            [gy] = [sin θ   cos θ] [dy] + [y_car]

        Args:
            local_offset: [dx, dy] offset in vehicle body frame (m).
                          dx > 0 is forward (along heading),
                          dy > 0 is left (perpendicular to heading).

        Returns:
            2-vector [gx, gy]: global position of the sensor (m).
        """
        x_car, y_car, _, theta = self.state
        dx, dy = float(local_offset[0]), float(local_offset[1])
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        gx = x_car + dx * cos_t - dy * sin_t
        gy = y_car + dx * sin_t + dy * cos_t   # corrected: +dy·cos(θ)
        return np.array([gx, gy])


class UWB:
    """Ultra-Wideband ranging sensor.

    Generates scalar distance measurements with zero-mean Gaussian noise.
    Noise std dev σ_UWB = 0.1 m (thesis Section 3.3.2).
    """

    def __init__(self, std_dev: float = 0.1):
        self.std_dev = std_dev   # σ_UWB (m)

    def range(self, pos_a: np.ndarray, pos_b: np.ndarray) -> float:
        """Return a noisy UWB distance measurement between two global positions.

        z_UWB = ||pos_a − pos_b|| + N(0, σ_UWB²)

        Args:
            pos_a: [x, y] of first point, e.g. anchor on ego vehicle (m).
            pos_b: [x, y] of second point, e.g. target vehicle centre (m).

        Returns:
            Scalar noisy distance measurement (m).
        """
        true_dist = np.linalg.norm(np.asarray(pos_a) - np.asarray(pos_b))
        return float(true_dist + np.random.normal(0.0, self.std_dev))
