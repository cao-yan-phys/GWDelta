from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from gwdelta.fourier import rfft
from gwdelta import (
    FastLISAResponseTDI,
    ensure_cuda_dll_directories,
    make_dynamic_equal_arm_orbits_from_reference,
    make_standard_convention_orbits,
    make_orbits_from_spec,
)


SIDEREAL_YEAR_S = 31558149.763545603
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "lisa_ak_tdi2_1yr_demo"


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--waveform-npz", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--response-backend", choices=["cpu", "cuda12x"], default="cuda12x")
    parser.add_argument("--skip-simple", action="store_true")
    parser.add_argument("--skip-static", action="store_true", dest="skip_simple", help=argparse.SUPPRESS)
    parser.add_argument("--skip-esa", action="store_true", dest="skip_realistic")
    parser.add_argument("--skip-pn", action="store_true")
    parser.add_argument("--reference-time-s", type=float, default=0.0)
    parser.add_argument("--orbit-dt", type=float, default=600.0)
    parser.add_argument("--orbit-margin-s", type=float, default=1200.0)
    parser.add_argument("--order", type=int, default=15)
    parser.add_argument("--t-buffer", type=float, default=8192.0)
    parser.add_argument("--lam", type=float, default=0.3)
    parser.add_argument("--beta", type=float, default=0.4)
    parser.add_argument("--spectrum-window-alpha", type=float, default=0.1)
    parser.add_argument("--zoom-time-days", type=float, default=0.01)
    parser.add_argument("--zoom-frequency-bins", type=int, default=6)
    parser.add_argument("--max-plot-points", type=int, default=20000)
    parser.add_argument("--save-npz", action="store_true")
    return parser.parse_args(argv)


def configure_cuda_if_needed(backend: str) -> None:
    if "cuda" not in backend.lower():
        return
    os.environ.setdefault("NUMBA_CUDA_USE_NVIDIA_BINDING", "1")
    ensure_cuda_dll_directories()


def load_waveforms(path, *, skip_pn=False):
    with np.load(path, allow_pickle=False) as data:
        required = {"t_seconds", "h_plus", "h_cross"}
        missing = required.difference(data.files)
        if missing:
            raise ValueError(f"Missing NPZ arrays: {', '.join(sorted(missing))}")
        raw_time = data["t_seconds"]
        if np.iscomplexobj(raw_time):
            raise ValueError("t_seconds must be real")
        t = np.asarray(raw_time, dtype=float)
        if t.ndim != 1 or t.size < 4 or not np.all(np.isfinite(t)) or t[0] != 0.0:
            raise ValueError("t_seconds must be a finite 1D grid starting at zero, with at least four samples")
        steps = np.diff(t)
        dt = float(np.median(steps))
        if np.any(steps <= 0) or not np.allclose(steps, dt, rtol=1e-10, atol=max(1e-12, abs(dt) * 1e-12)):
            raise ValueError("t_seconds must be uniformly sampled and strictly increasing")

        def strain(key):
            value = data[key]
            if np.iscomplexobj(value) or value.shape != t.shape:
                raise ValueError(f"{key} must be real and match t_seconds")
            value = np.asarray(value, dtype=float)
            if not np.all(np.isfinite(value)):
                raise ValueError(f"{key} must be finite")
            return value

        h_plus, h_cross = strain("h_plus"), strain("h_cross")
        pn_keys = {"pn_h_plus", "pn_h_cross"}.intersection(data.files)
        if not skip_pn and len(pn_keys) == 1:
            raise ValueError("PN reference requires both pn_h_plus and pn_h_cross")
        pn = (strain("pn_h_plus"), strain("pn_h_cross")) if pn_keys and not skip_pn else (None, None)
        markers = {}
        marker_keys = ("f22_start_hz", "f22_end_hz")
        legacy = {}
        if not all(key in data for key in marker_keys) and "summary_json" in data:
            legacy = (json.loads(data["summary_json"].item()).get("waveform") or {}).get("frequencies", {})
        for key in marker_keys:
            value = data[key].item() if key in data else legacy.get(key)
            if value is not None:
                value = float(value)
                if not np.isfinite(value) or not 0 < value < 0.5 / dt:
                    raise ValueError(f"{key} must be positive and below Nyquist")
                markers[key] = value
    return t, dt, (h_plus, h_cross), pn, markers


def interpolate_series(t_source: np.ndarray, values: np.ndarray, t_query: float) -> np.ndarray:
    flat = np.asarray(values, dtype=float).reshape(len(t_source), -1)
    out = np.empty(flat.shape[1], dtype=float)
    for i in range(flat.shape[1]):
        out[i] = np.interp(float(t_query), t_source, flat[:, i])
    return out.reshape(values.shape[1:])


def tukey_window(n: int, alpha: float) -> np.ndarray:
    if n <= 0:
        return np.asarray([], dtype=float)
    if alpha <= 0.0:
        return np.ones(n, dtype=float)
    if alpha >= 1.0:
        return np.hanning(n)
    x = np.linspace(0.0, 1.0, n)
    w = np.ones(n, dtype=float)
    left = x < alpha / 2.0
    right = x >= 1.0 - alpha / 2.0
    w[left] = 0.5 * (1.0 + np.cos(2.0 * np.pi / alpha * (x[left] - alpha / 2.0)))
    w[right] = 0.5 * (1.0 + np.cos(2.0 * np.pi / alpha * (x[right] - 1.0 + alpha / 2.0)))
    return w


def decimation_indices(n: int, max_points: int) -> np.ndarray:
    if n <= max_points:
        return np.arange(n, dtype=int)
    return np.unique(np.linspace(0, n - 1, max_points, dtype=int))


def to_numpy(values):
    try:
        import cupy as cp

        if isinstance(values, cp.ndarray):
            return cp.asnumpy(values)
    except Exception:
        pass
    return np.asarray(values)


def selected_orbit_labels(args: argparse.Namespace) -> list[str]:
    labels: list[str] = []
    if not args.skip_simple:
        labels.append("simple")
    if not args.skip_realistic:
        labels.append("realistic")
    if not labels:
        raise ValueError("at least one orbit must be enabled")
    return labels


def make_esa_lisa_orbits(args: argparse.Namespace, duration_s: float):
    return make_orbits_from_spec(
        {
            "base": "esa",
            "orbit_dt": float(args.orbit_dt),
        },
        duration=duration_s,
        force_backend=args.response_backend,
    )


def match_to_dict(match) -> dict[str, object]:
    raw = asdict(match)
    return {
        key: (np.asarray(value).tolist() if isinstance(value, np.ndarray) else value)
        for key, value in raw.items()
    }


def build_orbit_map(args: argparse.Namespace, duration_s: float) -> tuple[dict[str, object], dict[str, object]]:
    realistic_orbits = make_esa_lisa_orbits(args, duration_s)
    reference_time = float(args.reference_time_s)
    t_base = np.asarray(realistic_orbits.t_base, dtype=float)
    if reference_time < t_base[0] or reference_time > t_base[-1]:
        raise ValueError("reference_time_s must lie inside the sampled ESA LISA orbit")
    # ESAOrbits uses the opposite 1/2 spacecraft handedness from the analytic
    # cartwheel helper. Fit in the helper's standard convention, then restore
    # ESA's native labels before the TDI response calculation.
    realistic_standard = make_standard_convention_orbits(
        realistic_orbits,
        force_backend=args.response_backend,
    )
    reference_positions = interpolate_series(
        np.asarray(realistic_standard.t_base, dtype=float),
        realistic_standard.x_base,
        reference_time,
    )
    simple_standard, simple_match = make_dynamic_equal_arm_orbits_from_reference(
        reference_positions,
        duration_s=duration_s,
        reference_time_s=reference_time,
        orbit_dt=float(args.orbit_dt),
        force_backend=args.response_backend,
    )
    simple_orbits = make_standard_convention_orbits(
        simple_standard,
        force_backend=args.response_backend,
    )
    orbit_map: dict[str, object] = {}
    if not args.skip_simple:
        orbit_map["simple"] = simple_orbits
    if not args.skip_realistic:
        orbit_map["realistic"] = realistic_orbits
    alignment = {
        "rule": (
            "dynamic equal-arm cartwheel is fitted to the ESA LISA triangle at "
            "reference_time_s after native-to-standard label conversion, then "
            "converted back to ESA native labels for TDI"
        ),
        "native_to_standard_spacecraft_permutation": [1, 0, 2],
        "reference_time_s": reference_time,
        "simple_equal_arm_match": match_to_dict(simple_match),
    }
    return orbit_map, alignment


def compute_tdi_for_orbit(
    *,
    label: str,
    orbits,
    args: argparse.Namespace,
    t_seconds: np.ndarray,
    h_plus,
    h_cross,
) -> tuple[dict[str, object], float]:
    tic = time.perf_counter()
    response = FastLISAResponseTDI(
        orbits=orbits,
        order=args.order,
        tdi="2nd generation",
        tdi_chan="AE",
        force_backend=args.response_backend,
        t_buffer=args.t_buffer,
        trim_garbage=True,
        cache_response=True,
    )
    tdi_result = response.compute(t_seconds, h_plus, h_cross, lam=args.lam, beta=args.beta, t0=0.0)
    elapsed = time.perf_counter() - tic
    A_t = tdi_result.channels["A"]
    E_t = tdi_result.channels["E"]
    t_tdi = np.asarray(tdi_result.t, dtype=float)
    return {
        "t": t_tdi,
        "A": A_t,
        "E": E_t,
        "metadata": dict(tdi_result.metadata),
    }, elapsed


def compute_spectrum(values, dt: float, alpha: float):
    try:
        import cupy as cp

        if isinstance(values, cp.ndarray):
            window = cp.asarray(tukey_window(int(values.size), alpha), dtype=cp.float64)
            freqs = cp.asarray(np.fft.rfftfreq(int(values.size), d=dt))
            spectrum = dt * rfft(values * window)
            return cp.asnumpy(freqs), cp.asnumpy(cp.abs(spectrum))
    except Exception:
        pass
    arr = np.asarray(values, dtype=float)
    freqs = np.fft.rfftfreq(len(arr), d=dt)
    spectrum = dt * rfft(arr * tukey_window(len(arr), alpha))
    return freqs, np.abs(spectrum)


def response_plot_styles() -> dict[str, dict[str, object]]:
    return {
        "simple": {"label": "simple LISA orbit (AK)", "ls": "-", "lw": 0.9, "color": None},
        "realistic": {"label": "realistic LISA orbit (AK)", "ls": "--", "lw": 0.9, "color": None},
        "pn_realistic": {"label": "realistic LISA orbit (PN)", "ls": "--", "lw": 1.0, "color": "0.0"},
    }


def limited_indices(indices: np.ndarray, max_points: int) -> np.ndarray:
    if indices.size <= max_points:
        return indices
    pick = np.linspace(0, indices.size - 1, int(max_points), dtype=int)
    return indices[pick]


def plot_outputs(
    *,
    t_seconds: np.ndarray,
    h_plus,
    h_cross,
    responses: dict[str, dict[str, object]],
    f22_start_hz: float | None,
    f22_end_hz: float | None,
    figure_path: Path,
    max_plot_points: int,
) -> None:
    import matplotlib.pyplot as plt

    h_idx = decimation_indices(len(t_seconds), max_plot_points)
    h_plus_plot = to_numpy(h_plus[h_idx])
    h_cross_plot = to_numpy(h_cross[h_idx])
    styles = response_plot_styles()
    from plot_style import configure_latin_modern
    configure_latin_modern()

    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.labelsize": 13,
            "legend.fontsize": 10,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
        }
    )
    fig = plt.figure(figsize=(11.0, 9.0), constrained_layout=True)
    gs = fig.add_gridspec(3, 2)
    ax_wave = fig.add_subplot(gs[0, :])
    ax_a_time = fig.add_subplot(gs[1, 0])
    ax_e_time = fig.add_subplot(gs[1, 1])
    ax_a_freq = fig.add_subplot(gs[2, 0])
    ax_e_freq = fig.add_subplot(gs[2, 1])

    ax_wave.plot(t_seconds[h_idx] / SIDEREAL_YEAR_S, h_plus_plot, lw=0.8, label=r"$h_+$ (AK)")
    ax_wave.plot(t_seconds[h_idx] / SIDEREAL_YEAR_S, h_cross_plot, lw=0.8, label=r"$h_\times$ (AK)")
    ax_wave.set_xlabel(r"$t$ [yr]")
    ax_wave.set_ylabel(r"$h(t)$")
    ax_wave.grid(alpha=0.25)
    ax_wave.legend(loc="best")

    for label, data in responses.items():
        style = styles.get(label, {"label": label, "ls": "-", "lw": 0.9, "color": None})
        t_tdi = np.asarray(data["t"], dtype=float)
        tdi_idx = decimation_indices(len(t_tdi), max_plot_points)
        ax_a_time.plot(
            t_tdi[tdi_idx] / SIDEREAL_YEAR_S,
            to_numpy(data["A"][tdi_idx]),
            linestyle=style["ls"],
            lw=style["lw"],
            color=style["color"],
            label=style["label"],
        )
        ax_e_time.plot(
            t_tdi[tdi_idx] / SIDEREAL_YEAR_S,
            to_numpy(data["E"][tdi_idx]),
            linestyle=style["ls"],
            lw=style["lw"],
            color=style["color"],
            label=style["label"],
        )

        freqs = np.asarray(data["freqs"], dtype=float)
        positive = freqs > 0.0
        ax_a_freq.loglog(
            freqs[positive],
            np.asarray(data["A_abs"])[positive],
            linestyle=style["ls"],
            lw=style["lw"],
            color=style["color"],
            label=style["label"],
        )
        ax_e_freq.loglog(
            freqs[positive],
            np.asarray(data["E_abs"])[positive],
            linestyle=style["ls"],
            lw=style["lw"],
            color=style["color"],
            label=style["label"],
        )

    for ax, ylabel in ((ax_a_time, r"$A(t)$"), (ax_e_time, r"$E(t)$")):
        ax.set_xlabel(r"$t$ [yr]")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
        ax.legend(loc="best")

    for ax, ylabel in ((ax_a_freq, r"$|\tilde A(f)|$ [s]"), (ax_e_freq, r"$|\tilde E(f)|$ [s]")):
        if f22_start_hz is not None and f22_start_hz > 0.0:
            ax.axvline(f22_start_hz, color="0.25", ls="-.", lw=0.9, label="f22_start")
        if f22_end_hz is not None and f22_end_hz > 0.0:
            ax.axvline(f22_end_hz, color="0.45", ls=":", lw=1.0, label="f22_end")
        ax.set_xlabel(r"$f$ [Hz]")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25, which="both")
        ax.legend(loc="best")

    fig.savefig(figure_path, dpi=180)
    plt.close(fig)


def plot_a_zoom_outputs(
    *,
    responses: dict[str, dict[str, object]],
    f22_start_hz: float | None,
    f22_end_hz: float | None,
    figure_path: Path,
    zoom_time_days: float,
    zoom_frequency_bins: int,
    max_plot_points: int,
) -> None:
    import matplotlib.pyplot as plt

    styles = response_plot_styles()
    from plot_style import configure_latin_modern
    configure_latin_modern()
    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.labelsize": 13,
            "legend.fontsize": 9,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.4), constrained_layout=True)
    ax_start, ax_end, ax_freq = axes

    t_min = min(float(np.asarray(data["t"], dtype=float)[0]) for data in responses.values())
    t_max = max(float(np.asarray(data["t"], dtype=float)[-1]) for data in responses.values())
    zoom_s = max(float(zoom_time_days), 0.0) * 86400.0
    if zoom_s <= 0.0:
        zoom_s = min(0.25 * 86400.0, t_max - t_min)
    windows = ((t_min, min(t_min + zoom_s, t_max), ax_start), (max(t_min, t_max - zoom_s), t_max, ax_end))

    for lo, hi, ax in windows:
        for label, data in responses.items():
            style = styles.get(label, {"label": label, "ls": "-", "lw": 0.9, "color": None})
            t_tdi = np.asarray(data["t"], dtype=float)
            idx = np.flatnonzero((t_tdi >= lo) & (t_tdi <= hi))
            idx = limited_indices(idx, max_plot_points)
            if idx.size == 0:
                continue
            ax.plot(
                t_tdi[idx] / 86400.0,
                to_numpy(data["A"][idx]),
                linestyle=style["ls"],
                lw=style["lw"],
                color=style["color"],
                label=style["label"],
            )
        ax.set_xlabel(r"$t$ [d]")
        ax.set_ylabel(r"$A(t)$")
        ax.set_xlim(lo / 86400.0, hi / 86400.0)
        ax.ticklabel_format(axis="x", style="plain", useOffset=False)
        ax.grid(alpha=0.25)
        ax.legend(loc="best")

    f22_values = [
        float(value)
        for value in (f22_start_hz, f22_end_hz)
        if value is not None and float(value) > 0.0
    ]
    reference = responses.get("realistic", next(iter(responses.values())))
    first_freqs = np.asarray(reference["freqs"], dtype=float)
    positive_freqs = first_freqs[first_freqs > 0.0]
    df = float(np.median(np.diff(positive_freqs))) if positive_freqs.size > 1 else 0.0
    if not f22_values and positive_freqs.size:
        positive_amplitudes = np.asarray(reference["A_abs"])[first_freqs > 0.0]
        f22_values = [float(positive_freqs[np.argmax(positive_amplitudes)])]
    if f22_values and df > 0.0:
        pad = max(1, int(zoom_frequency_bins)) * df
        old_center = 0.5 * (min(f22_values) + max(f22_values))
        old_half_width = 0.5 * (max(f22_values) - min(f22_values)) + pad
        new_half_width = 2.0 * old_half_width
        fmin = max(float(positive_freqs[0]), old_center - new_half_width)
        fmax = old_center + new_half_width
    else:
        fmin, fmax = 1.0e-4, 1.0e-3
    freq_scale = 1.0e3
    for label, data in responses.items():
        style = styles.get(label, {"label": label, "ls": "-", "lw": 0.9, "color": None})
        freqs = np.asarray(data["freqs"], dtype=float)
        values = np.asarray(data["A_abs"], dtype=float)
        idx = np.flatnonzero((freqs >= fmin) & (freqs <= fmax) & (values > 0.0))
        idx = limited_indices(idx, max_plot_points)
        if idx.size == 0:
            continue
        ax_freq.plot(
            freq_scale * freqs[idx],
            values[idx],
            linestyle=style["ls"],
            lw=style["lw"],
            color=style["color"],
            label=style["label"],
        )
    if f22_start_hz is not None and f22_start_hz > 0.0:
        ax_freq.axvline(freq_scale * f22_start_hz, color="0.25", ls="-.", lw=0.9, label="f22_start")
    if f22_end_hz is not None and f22_end_hz > 0.0:
        ax_freq.axvline(freq_scale * f22_end_hz, color="0.45", ls=":", lw=1.0, label="f22_end")
    ax_freq.set_xlim(freq_scale * fmin, freq_scale * fmax)
    ax_freq.set_xlabel(r"$f$ [mHz]")
    ax_freq.set_ylabel(r"$|\tilde A(f)|$ [s]")
    ax_freq.grid(alpha=0.25)
    ax_freq.legend(loc="lower left")

    fig.savefig(figure_path, dpi=180)
    plt.close(fig)


def run(args: argparse.Namespace) -> dict[str, object]:
    def log(message: str) -> None:
        print(f"[lisa_ak_tdi2_1yr_demo] {message}", flush=True)

    tic_total = time.perf_counter()
    output_dir = args.output_dir
    figure_path = output_dir / "lisa_ak_tdi2_1yr_demo.png"
    a_zoom_figure_path = output_dir / "lisa_ak_tdi2_1yr_demo_A_zoom.png"
    summary_path = output_dir / "summary.json"
    npz_path = output_dir / "lisa_ak_tdi2_1yr_demo.npz"
    outputs = (figure_path, a_zoom_figure_path, summary_path) + ((npz_path,) if args.save_npz else ())
    if any(args.waveform_npz.resolve() == path.resolve() for path in outputs):
        raise ValueError("Input NPZ must not be used as an output file")

    tic = time.perf_counter()
    log("loading external waveform data")
    t_seconds, dt, (h_plus, h_cross), (pn_h_plus, pn_h_cross), markers = load_waveforms(
        args.waveform_npz, skip_pn=args.skip_pn,
    )
    waveform_s = time.perf_counter() - tic
    log(f"loaded waveform: samples={len(t_seconds)}, dt={dt:g} s")
    if len(t_seconds) - 2 * int(args.t_buffer / dt) < 4:
        raise ValueError("Waveform is too short for the requested TDI buffer")

    log("configuring CUDA/runtime")
    configure_cuda_if_needed(args.response_backend)
    output_dir.mkdir(parents=True, exist_ok=True)

    duration_s = float(t_seconds[-1] - t_seconds[0] + args.orbit_margin_s)
    responses: dict[str, dict[str, object]] = {}
    response_timings: dict[str, float] = {}
    log("building ESA LISA orbit and matched dynamic equal-arm LISA orbit")
    tic = time.perf_counter()
    orbit_map, orbit_alignment = build_orbit_map(args, duration_s)
    orbit_setup_s = time.perf_counter() - tic
    log(f"orbit setup done in {orbit_setup_s:.3g} s")
    orbit_labels = list(orbit_map)
    for label, orbits in orbit_map.items():
        log(f"computing {label} LISA A/E response")
        response_data, response_s = compute_tdi_for_orbit(
            label=label,
            orbits=orbits,
            args=args,
            t_seconds=t_seconds,
            h_plus=h_plus,
            h_cross=h_cross,
        )
        responses[label] = response_data
        response_timings[label] = response_s
        log(f"{label} response done in {response_s:.3g} s")
    if pn_h_plus is not None and pn_h_cross is not None and "realistic" in orbit_map:
        label = "pn_realistic"
        log("computing PN ESA LISA A/E response")
        response_data, response_s = compute_tdi_for_orbit(
            label=label,
            orbits=orbit_map["realistic"],
            args=args,
            t_seconds=t_seconds,
            h_plus=pn_h_plus,
            h_cross=pn_h_cross,
        )
        responses[label] = response_data
        response_timings[label] = response_s
        log(f"PN realistic response done in {response_s:.3g} s")

    tic = time.perf_counter()
    log("computing spectra")
    for label, data in responses.items():
        freqs, A_abs = compute_spectrum(data["A"], dt, args.spectrum_window_alpha)
        _, E_abs = compute_spectrum(data["E"], dt, args.spectrum_window_alpha)
        data["freqs"] = freqs
        data["A_abs"] = A_abs
        data["E_abs"] = E_abs
    spectrum_s = time.perf_counter() - tic

    log("plotting outputs")
    plot_outputs(
        t_seconds=t_seconds,
        h_plus=h_plus,
        h_cross=h_cross,
        responses=responses,
        f22_start_hz=markers.get("f22_start_hz"),
        f22_end_hz=markers.get("f22_end_hz"),
        figure_path=figure_path,
        max_plot_points=args.max_plot_points,
    )
    plot_a_zoom_outputs(
        responses=responses,
        f22_start_hz=markers.get("f22_start_hz"),
        f22_end_hz=markers.get("f22_end_hz"),
        figure_path=a_zoom_figure_path,
        zoom_time_days=args.zoom_time_days,
        zoom_frequency_bins=args.zoom_frequency_bins,
        max_plot_points=args.max_plot_points,
    )

    summary = {
        "waveform": {"frequencies": markers},
        "pn_waveform": pn_h_plus is not None,
        "time_grid": {
            "years": len(t_seconds) * dt / SIDEREAL_YEAR_S,
            "dt_s": float(dt),
            "samples": int(len(t_seconds)),
            "duration_s": float(t_seconds[-1] - t_seconds[0]),
        },
        "response": {
            "backend": args.response_backend,
            "tdi": "2nd generation",
            "tdi_chan": "AE",
            "orbit_labels": orbit_labels,
            "response_labels": list(responses),
            "numerical_orbit": "ESAOrbits from lisatools",
            "orbit_alignment": orbit_alignment,
            "metadata": {label: data["metadata"] for label, data in responses.items()},
        },
        "spectrum": {
            "window": "tukey",
            "window_alpha": float(args.spectrum_window_alpha),
            "frequency_bins": {label: int(len(data["freqs"])) for label, data in responses.items()},
            "df_hz": {
                label: float(data["freqs"][1] - data["freqs"][0]) if len(data["freqs"]) > 1 else None
                for label, data in responses.items()
            },
        },
        "zoom": {
            "time_days": float(args.zoom_time_days),
            "frequency_bins_each_side": int(args.zoom_frequency_bins),
            "a_zoom_figure": str(a_zoom_figure_path),
        },
        "timings_s": {
            "waveform": float(waveform_s),
            "orbit_setup": float(orbit_setup_s),
            "response": {label: float(value) for label, value in response_timings.items()},
            "spectrum": float(spectrum_s),
            "total": float(time.perf_counter() - tic_total),
        },
        "outputs": {
            "figure": str(figure_path),
            "a_zoom_figure": str(a_zoom_figure_path),
            "summary": str(summary_path),
            "npz": str(npz_path) if args.save_npz else None,
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")

    if args.save_npz:
        arrays: dict[str, object] = {
            "t_seconds": t_seconds,
            "h_plus": to_numpy(h_plus),
            "h_cross": to_numpy(h_cross),
            "summary_json": np.asarray(json.dumps(summary, separators=(",", ":"), default=str)),
            **markers,
        }
        if pn_h_plus is not None and pn_h_cross is not None:
            arrays["pn_h_plus"] = to_numpy(pn_h_plus)
            arrays["pn_h_cross"] = to_numpy(pn_h_cross)
        for label, data in responses.items():
            t_tdi = np.asarray(data["t"], dtype=float)
            arrays[f"{label}_t_tdi"] = t_tdi
            arrays[f"{label}_A"] = to_numpy(data["A"])
            arrays[f"{label}_E"] = to_numpy(data["E"])
            arrays[f"{label}_freqs"] = data["freqs"]
            arrays[f"{label}_A_abs"] = data["A_abs"]
            arrays[f"{label}_E_abs"] = data["E_abs"]
        np.savez(npz_path, **arrays)
    log("done")
    return summary


def main() -> None:
    print(json.dumps(run(parse_args()), indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
