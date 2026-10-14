from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from gwdelta.analytic_orbits import detector_to_ssb
from gwdelta.fd_response import C_SI, StaticTaijiFDResponse
from gwdelta.noise import equal_arm_ae_noise_psd
from gwdelta.orbits import build_taiji_simple_orbit_arrays
from gwdelta.soft_template import spectrum
from plot_style import configure_latin_modern


TEMPLATES = (
    ("displacement", "displacement memory", "#0072B2"),
    ("velocity", "velocity memory", "#D55E00"),
    ("integrated_displacement", "integrated-displacement memory", "#009E73"),
)
DEFAULT_FIGURE = Path(__file__).resolve().parents[1] / "docs" / "figures" / "taiji_soft_template_snr.png"


def snr_density(f_hz: np.ndarray) -> dict[str, np.ndarray]:
    orbit = build_taiji_simple_orbit_arrays(duration=1.0, orbit_dt=1.0)
    positions = orbit.x[0]
    lam, beta, psi, arrival_time_s = detector_to_ssb(positions, theta=0.0, phi=0.0)
    response = StaticTaijiFDResponse(arm_m=orbit.armlength, positions_m=positions)
    psd = equal_arm_ae_noise_psd(f_hz, "taiji", tdi_generation="first")
    u = 2.0 * np.pi * f_hz * orbit.armlength / C_SI
    regular = np.abs(np.sin(u)) > np.sqrt(np.finfo(float).eps)
    density = {}
    for kind, _, _ in TEMPLATES:
        hp, hc = spectrum(
            f_hz, kind=kind, amplitude=1.0,
            arrival_time_s=arrival_time_s, polarization_angle_rad=psi,
        )
        ae = response.ae(f_hz, hp, hc, lam=lam, beta=beta, tdi="1st generation")
        power = np.abs(ae)**2
        weighted = np.divide(power, psd, out=np.zeros_like(power), where=regular)
        density[kind] = 4.0 * f_hz * weighted.sum(axis=0)
    return density


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_FIGURE)
    args = parser.parse_args()

    f_hz = np.geomspace(1.0e-5, 10.0, 40001)
    density = snr_density(f_hz)
    configure_latin_modern()
    fig, ax = plt.subplots(figsize=(6.6, 4.0), layout="constrained")
    for kind, label, color in TEMPLATES:
        values = density[kind]
        ax.semilogx(f_hz, values / values.max(), lw=1.8, color=color, label=label)
    ax.set(xlim=(f_hz[0], f_hz[-1]), ylim=(0.0, 1.05))
    ax.set_xlabel(r"$f\ [\mathrm{Hz}]$", fontsize=13)
    ax.set_ylabel(r"$\mathrm{d}\rho_{A+E}^{2}/\mathrm{d}\ln f$ (normalized)", fontsize=13)
    ax.tick_params(which="both", direction="in", top=True, right=True, labelsize=11)
    ax.grid(which="major", color="0.85", linewidth=0.6)
    ax.grid(which="minor", axis="x", color="0.93", linewidth=0.45)
    ax.legend(loc="upper right", fontsize=11, handlelength=0.8, handletextpad=0.35,
              borderpad=0.24, borderaxespad=0.35)
    fig.savefig(args.output, dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
