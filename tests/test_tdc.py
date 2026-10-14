from __future__ import annotations

import io
import unittest

import numpy as np

from gwdelta.tdc import TDCII23_CONVENTION, inject, read_tdcii23

try:
    import h5py
except ImportError:
    h5py = None


@unittest.skipIf(h5py is None, "h5py is optional")
class TDCTests(unittest.TestCase):
    def setUp(self):
        self.file = io.BytesIO()
        self.addCleanup(self.file.close)
        self.xyz = np.array([[1., 2., 3.], [4., 5., 6.], [7., 9., 8.]])
        with h5py.File(self.file, "w") as f:
            group = f.create_group("data")
            n = 1_555_200
            time = group.create_dataset("time", (n,), dtype="f8", chunks=(256,))
            time[256:259] = [1280., 1285., 1290.]
            for name, scale in (("XYZ", 1.), ("noise", 0.75), ("mbhb", 0.25)):
                d = group.create_dataset(name, (3, n), dtype="f8", chunks=(3, 256))
                d[:, 256:259] = scale * self.xyz

    def test_slice_components_and_basis(self):
        kwargs = dict(start_s=1280, duration_s=15)
        total = read_tdcii23(self.file, **kwargs)
        noise = read_tdcii23(self.file, **kwargs, component="noise")
        mbhb = read_tdcii23(self.file, **kwargs, component="mbhb")
        xyz = read_tdcii23(self.file, **kwargs, basis="XYZ")
        np.testing.assert_array_equal(total.time_s, [1280., 1285., 1290.])
        np.testing.assert_array_equal(xyz.data, self.xyz)
        self.assertEqual(total.channels, ("A", "E"))
        np.testing.assert_allclose(total.data, noise.data + mbhb.data)
        x, y, z = self.xyz
        np.testing.assert_allclose(total.data, [(z-x)/np.sqrt(2), (x-2*y+z)/np.sqrt(6)])

    def test_rejects_invalid_windows(self):
        for start, duration in [(1275, 15), (1282, 15), (1280, 16), (1285, 15)]:
            with self.subTest(start=start, duration=duration), self.assertRaises(ValueError):
                read_tdcii23(self.file, start_s=start, duration_s=duration)

    def test_injects_subsegment_without_mutating_input(self):
        background = read_tdcii23(self.file, start_s=1280, duration_s=15)
        baseline = background.data.copy()
        delta = {"E": [5., 7.], "A": [2., 3.]}
        result = inject(background, [1285., 1290.], delta, convention=TDCII23_CONVENTION)
        np.testing.assert_array_equal(background.data, baseline)
        np.testing.assert_array_equal(result[:, :1], baseline[:, :1])
        np.testing.assert_allclose(result[:, 1:] - baseline[:, 1:], [delta["A"], delta["E"]])

    def test_rejects_mismatched_injections(self):
        background = read_tdcii23(self.file, start_s=1280, duration_s=15)
        for times, channels, convention in (
            ([1280.], {"A": [1.]}, TDCII23_CONVENTION),
            ([1280., 1290.], {"A": [1., 2.], "E": [3., 4.]}, TDCII23_CONVENTION),
            ([1280.], {"A": [1.], "E": [2.]}, "phase"),
        ):
            with self.assertRaises(ValueError):
                inject(background, times, channels, convention=convention)
