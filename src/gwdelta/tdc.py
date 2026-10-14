from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .fd_response import aet_from_xyz


TDCII23_CONVENTION = "tdcii23-native-michelson-tdi2-tcb-fractional-frequency"
_DATASETS = {"total": "XYZ", "noise": "noise", "mbhb": "mbhb"}
_CADENCE_S = 5.0
_SAMPLES = 1_555_200
_EDGE_SAMPLES = 256


@dataclass(frozen=True)
class TDCWindow:
    time_s: np.ndarray
    channels: tuple[str, ...]
    data: np.ndarray
    component: str


def read_tdcii23(path, *, start_s: float, duration_s: float,
                component: str = "total", basis: str = "AE") -> TDCWindow:
    import h5py

    if component not in _DATASETS or basis not in {"XYZ", "AE", "AET"}:
        raise ValueError("component must be total, noise or mbhb; basis must be XYZ, AE or AET")
    if not np.isfinite(start_s) or not np.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("start and duration must be finite, with positive duration")
    start, count = start_s / _CADENCE_S, duration_s / _CADENCE_S
    if start != round(start) or count != round(count) or count < 2:
        raise ValueError("start and duration must be on the 5 s TDC grid")
    i, n = int(start), int(count)
    if i < _EDGE_SAMPLES or i + n > _SAMPLES - _EDGE_SAMPLES:
        raise ValueError("window exceeds usable TDCII2.3 support")

    shapes = {"time": (_SAMPLES,), **{key: (3, _SAMPLES) for key in _DATASETS.values()}}
    with h5py.File(path, "r") as source:
        group = source.get("data")
        if not isinstance(group, h5py.Group) or any(
            not isinstance(group.get(key), h5py.Dataset)
            or group[key].shape != shape
            or group[key].dtype.kind != "f"
            for key, shape in shapes.items()
        ):
            raise ValueError("expected official TDCII2.3 data/time and XYZ, noise, mbhb arrays")
        window = slice(i, i + n)
        t = group["time"][window]
        xyz = group[_DATASETS[component]][:, window]
    if not np.array_equal(t, np.arange(i, i + n) * _CADENCE_S):
        raise ValueError("TDCII2.3 times do not match the official TCB grid")
    if not np.isrealobj(xyz) or not np.all(np.isfinite(xyz)):
        raise ValueError("TDCII2.3 channels must be finite and real")
    values = xyz if basis == "XYZ" else np.stack(aet_from_xyz(*xyz)[:len(basis)])
    return TDCWindow(t, tuple(basis), values, component)


def inject(window: TDCWindow, time_s, channels, *, convention: str) -> np.ndarray:
    if convention != TDCII23_CONVENTION:
        raise ValueError("signal must use the native TDCII2.3 TDI2 fractional-frequency convention")
    t = np.asarray(time_s)
    if t.ndim != 1 or not t.size or set(channels) != set(window.channels):
        raise ValueError("expected signal times and channels matching the window basis")
    start = int(np.searchsorted(window.time_s, t[0]))
    stop = start + t.size
    if not np.array_equal(t, window.time_s[start:stop]):
        raise ValueError("signal must be on a contiguous subset of the window's TCB grid")
    values = np.asarray([channels[name] for name in window.channels])
    if values.shape != (len(window.channels), t.size) or not np.isrealobj(values) or not np.all(np.isfinite(values)):
        raise ValueError("signal channels must be finite real arrays on the supplied grid")
    result = window.data.copy()
    result[:, start:stop] += values
    return result
