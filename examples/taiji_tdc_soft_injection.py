from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy import signal

from gwdelta.array_backend import infer_backend_from_array
from gwdelta.fastlisa import FastLISAResponseTDI
from gwdelta.fourier import irfft, rfft
from gwdelta.orbits import make_taiji_accurate_orbits
from gwdelta.soft_template import displacement_step
from gwdelta.tdc import TDCII23_CONVENTION, inject, read_tdcii23
from plot_style import configure_latin_modern


DT_S = 5.0
WINDOW_S = 31560.0
NOISE_START_S = 1280.0
NOISE_WINDOWS = 24
START_S = NOISE_START_S + NOISE_WINDOWS * WINDOW_S
EVENT_S = START_S + WINDOW_S / 2
BAND_HZ = (1e-4, 0.04)
REFERENCE_STRAIN = 1e-20
LAM, BETA, PSI = np.pi / 4, np.pi / 3, np.pi / 5


def soft_response(orbit_dir, *, fine_dt=0.03125, force_backend="cuda12x"):
    if not np.isfinite(fine_dt) or not 0 < fine_dt <= 0.125:
        raise ValueError("fine_dt must be positive and no larger than 0.125 s")
    if force_backend != "cpu" and fine_dt < 0.03125:
        raise ValueError("use the CPU backend below the validated CUDA sampling interval")
    ratio = round(DT_S / fine_dt)
    if not np.isclose(ratio * fine_dt, DT_S, rtol=0, atol=1e-12):
        raise ValueError("fine_dt must divide the TDC cadence")
    orbits = make_taiji_accurate_orbits(orbit_dir=orbit_dir, orbit_dt=86400., force_backend=force_backend)
    start = EVENT_S - 1565.0
    t = start + np.arange(round(3128.0 / fine_dt)) * fine_dt
    if t[0] - np.max(orbits.ltt_base) < orbits.t_base[0] or t[-1] > orbits.t_base[-1]:
        raise ValueError("the numerical Taiji orbit does not cover this TDC window")
    hp, hc = displacement_step(t, amplitude=REFERENCE_STRAIN, arrival_time_s=EVENT_S,
                               polarization_angle_rad=PSI)
    engine = FastLISAResponseTDI(orbits=orbits, order=25, tdi="2nd generation", tdi_chan="AE",
                                 force_backend=force_backend, t_buffer=800., trim_garbage=True)
    response = engine.compute(t, hp, hc, lam=LAM, beta=BETA)
    backend = infer_backend_from_array(response.channels["A"])
    ae = -np.stack([backend.asnumpy(response.channels[c]) for c in "AE"])
    coarse = signal.resample_poly(ae, 1, ratio, axis=-1)
    return response.t[0] + DT_S * np.arange(coarse.shape[-1]), coarse


def estimate_csd(path, freqs):
    noise = read_tdcii23(path, start_s=NOISE_START_S, duration_s=NOISE_WINDOWS * WINDOW_S,
                         component="noise").data.reshape(2, NOISE_WINDOWS, -1)
    options = dict(fs=1 / DT_S, window="hann", nperseg=4096, noverlap=2048, scaling="density")
    f_ref, psd = signal.welch(noise, **options)
    _, cross = signal.csd(noise[0], noise[1], **options)
    matrix = np.empty((freqs.size, 2, 2), dtype=complex)
    for i in range(2):
        matrix[:, i, i] = np.interp(freqs, f_ref, psd[i].mean(axis=0))
    mean_cross = cross.mean(axis=0)
    matrix[:, 0, 1] = np.interp(freqs, f_ref, mean_cross)
    matrix[:, 1, 0] = matrix[:, 0, 1].conj()
    if np.any(np.linalg.eigvalsh(matrix) <= 0):
        raise ValueError("the in-band A/E noise CSD is not positive definite")
    return matrix


def filter_window(path, target_snr, orbit_dir):
    window = read_tdcii23(path, start_s=START_S, duration_s=WINDOW_S)
    response_t, ae = soft_response(orbit_dir)
    template = inject(replace(window, data=np.zeros_like(window.data)),
                      response_t, dict(zip("AE", ae)), convention=TDCII23_CONVENTION)
    n = window.time_s.size
    f = np.fft.rfftfreq(n, DT_S)
    band = (f >= BAND_HZ[0]) & (f <= BAND_HZ[1])
    taper = signal.windows.tukey(n, alpha=0.1)
    h = DT_S * rfft(template * taper)
    weights = np.zeros_like(h)
    weights[:, band] = np.linalg.solve(estimate_csd(path, f[band]), h[:, band].T[..., None])[..., 0].T
    df = 1.0 / (n * DT_S)
    rho = np.sqrt(4 * df * np.vdot(h, weights).real)
    if not np.isfinite(rho) or rho <= 0.0:
        raise ValueError("the template has zero or invalid in-band SNR")
    scale = target_snr / rho
    injected = inject(window, response_t, dict(zip("AE", ae * scale)), convention=TDCII23_CONVENTION)

    def score(data):
        spectrum = DT_S * rfft(data * taper)
        product = np.einsum("cf,cf->f", weights.conj(), spectrum)
        return np.fft.fftshift(2 * df * n * irfft(product, n=n) / rho)

    before, after = score(window.data), score(injected)
    signal_score = score(template * scale)
    if not np.isclose(signal_score[n // 2], target_snr, rtol=1e-12, atol=0):
        raise ValueError("injection SNR normalization failed")
    if not np.allclose(after - before, signal_score, rtol=1e-10, atol=1e-10):
        raise ValueError("matched-filter linearity check failed")
    lags = DT_S * (np.arange(n) - n // 2)
    return response_t, ae * scale, lags, before, after, window, scale * REFERENCE_STRAIN


def make_figure(path, time_s, ae, lags, before, after, background):
    import matplotlib.pyplot as plt

    configure_latin_modern()
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7.0, 4.8), layout="constrained")
    for samples, channel, color in zip(ae, "AE", ("#0072B2", "#D55E00")):
        top.plot((time_s - EVENT_S) / 60, samples * 1e22, color=color, label=f"${channel}$", lw=1.5)
    xlim = (-6, 2)
    t_background = (background.time_s - EVENT_S) / 60
    visible = (t_background >= xlim[0]) & (t_background <= xlim[1])
    for channel, samples, style in zip(background.channels, background.data, ("-", "--")):
        top.plot(t_background[visible], samples[visible] * 1e22, color="0.35",
                 alpha=0.27, lw=0.9, ls=style, zorder=1, label=f"background (${channel}$)")
    top.set(xlim=xlim, xlabel=r"$t-t_*\ [\mathrm{min}]$",
            ylabel=r"$U(t)\ [10^{-22}]$")
    top.legend(loc="upper right", ncols=2)
    region = np.abs(lags) <= 120.0
    bottom.plot(lags[region], before[region], color="0.35", lw=1.15, label="background")
    bottom.plot(lags[region], after[region], color="#0072B2", lw=1.5, ls="--",
                label="background + injection")
    bottom.axvline(0, color="0.35", lw=0.9, ls=":", zorder=0)
    bottom.set(xlim=(-120, 120), xlabel=r"$\tau-t_*\ [\mathrm{s}]$", ylabel="matched-filter SNR")
    bottom.legend(loc="upper right")
    for ax in (top, bottom):
        ax.tick_params(direction="in", top=True, right=True)
        ax.grid(color="0.91", linewidth=0.6)
    with path.open("xb") as out:
        fig.savefig(out, format="png", dpi=240)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tdc_file", type=Path)
    parser.add_argument("orbit_dir", type=Path)
    parser.add_argument("--snr", type=float, default=8.0)
    parser.add_argument("--output", type=Path, default=Path("taiji_tdc_soft_injection.png"))
    args = parser.parse_args()
    if not np.isfinite(args.snr) or args.snr <= 0.0:
        parser.error("--snr must be finite and positive")
    if args.output.exists():
        parser.error("output file already exists")
    *figure, amplitude = filter_window(args.tdc_file, args.snr, args.orbit_dir)
    make_figure(args.output, *figure)
    print(f"Injected displacement memory: H={amplitude:.6g}, optimal SNR={args.snr:g}")


if __name__ == "__main__":
    main()
