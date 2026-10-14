from __future__ import annotations

import numpy as np


def _linear_polarizations(strain, angle_rad):
    angle = 2.0 * angle_rad
    return strain * np.cos(angle), strain * np.sin(angle)


def spectrum(
    f_hz: np.ndarray | float,
    *,
    kind: str,
    amplitude: float,
    arrival_time_s: float = 0.0,
    polarization_angle_rad: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    f = np.asarray(f_hz, dtype=float)
    if np.any(~np.isfinite(f)) or np.any(f <= 0.0):
        raise ValueError("frequencies must be finite and strictly positive")
    if not np.all(np.isfinite((amplitude, arrival_time_s, polarization_angle_rad))):
        raise ValueError("amplitude, arrival time and polarization angle must be finite")

    omega = 2.0 * np.pi * f
    phase = amplitude * np.exp(1j * omega * arrival_time_s)
    if kind == "displacement":
        strain = 1j * phase / omega
    elif kind == "velocity":
        strain = -phase / omega**2
    elif kind == "integrated_displacement":
        strain = phase
    else:
        raise ValueError("kind must be displacement, velocity or integrated_displacement")

    return _linear_polarizations(strain, polarization_angle_rad)


def displacement_step(
    time_s: np.ndarray | float,
    *,
    amplitude: float,
    arrival_time_s: float = 0.0,
    polarization_angle_rad: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(time_s, dtype=float)
    if (not np.all(np.isfinite(t))
            or not np.all(np.isfinite((amplitude, arrival_time_s, polarization_angle_rad)))):
        raise ValueError("times and template parameters must be finite")

    strain = amplitude * (np.heaviside(t - arrival_time_s, 0.5) - 0.5)
    return _linear_polarizations(strain, polarization_angle_rad)
