from __future__ import annotations

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from gwdelta.analytic_orbits import (
    analytic_ssb_rotation_matrix,
    detector_to_ssb,
    standard_detector_frame_positions,
)
from gwdelta.fd_response import C_SI, StaticTaijiFDResponse, polarization_tensors, sky_basis
from gwdelta.soft_template import displacement_step, spectrum


class SoftTemplateTests(unittest.TestCase):
    def test_spectra(self):
        f = np.asarray([2.0e-3, 3.0e-2, 0.1])
        omega = 2.0 * np.pi * f
        phase = np.exp(1j * omega * 72.0)
        for (kind, expected) in (
            ("displacement", 1j / omega),
            ("velocity", -1.0 / omega**2),
            ("integrated_displacement", np.ones_like(f)),
        ):
            with self.subTest(kind=kind):
                hp, hc = spectrum(f, kind=kind, amplitude=2.0, arrival_time_s=72.0,
                                  polarization_angle_rad=np.pi / 8.0)
                np.testing.assert_allclose(hp, np.sqrt(2.0) * phase * expected)
                np.testing.assert_allclose(hc, hp)

    def test_invalid_frequency(self):
        for bad in (0.0, -0.01, np.nan, np.inf):
            with self.assertRaises(ValueError):
                spectrum([0.01, bad], kind="displacement", amplitude=1.0)

    def test_displacement_step_is_sharp_at_arrival(self):
        t0 = 12.0
        times = [0.0, np.nextafter(t0, -np.inf), t0, np.nextafter(t0, np.inf), 30.0]
        psi = 0.33
        hp, hc = displacement_step(times, amplitude=2.0, arrival_time_s=t0,
                                   polarization_angle_rad=psi)
        step = np.array([-1.0, -1.0, 0.0, 1.0, 1.0])
        np.testing.assert_array_equal(hp, step * np.cos(2 * psi))
        np.testing.assert_array_equal(hc, step * np.sin(2 * psi))

    def test_rotated_translated_detector_preserves_complex_response(self):
        rotation = analytic_ssb_rotation_matrix(0.37, 0.93)
        center = np.asarray([1.2e11, -3.5e10, 0.0])
        positions = standard_detector_frame_positions()
        positions_ssb = positions @ rotation.T + center
        local = StaticTaijiFDResponse(positions_m=positions)
        ssb = StaticTaijiFDResponse(positions_m=positions_ssb)
        f = np.geomspace(1.0e-4, 0.4, 30)
        theta, phi, psi, t0 = 1.5, 0.4, 0.72, 78.0
        lam, beta, psi_ssb, t_ssb = detector_to_ssb(
            positions_ssb, theta=theta, phi=phi, psi=psi, arrival_time_s=t0,
        )
        for kind in ("displacement", "velocity", "integrated_displacement"):
            local_strain = spectrum(f, kind=kind, amplitude=2.0,
                                    arrival_time_s=t0, polarization_angle_rad=psi)
            ssb_strain = spectrum(f, kind=kind, amplitude=2.0,
                                  arrival_time_s=t_ssb, polarization_angle_rad=psi_ssb)
            expected = local.ae(f, *local_strain, lam=phi, beta=np.pi / 2.0 - theta)
            actual = ssb.ae(f, *ssb_strain, lam=lam, beta=beta)
            np.testing.assert_allclose(actual, expected, atol=5e-12, rtol=5e-10)

    def test_general_triangle_orientation_and_poles(self):
        triangle = np.asarray([[2.0, -1.0, 0.0], [-1.0, -1.0, 0.0], [0.3, 4.0, 0.0]]) * 1e8
        rotations = (np.eye(3), Rotation.from_rotvec([0.7, -0.3, 0.2]).as_matrix())
        for rotation in rotations:
            positions = triangle @ rotation.T
            for theta in (0.0, 1.1, np.pi):
                phi, psi, t0 = 0.62, 0.31, -17.0
                lam, beta, angle, t_ssb = detector_to_ssb(
                    positions, theta=theta, phi=phi, psi=psi, arrival_time_s=t0,
                )
                k, _, _ = sky_basis(phi, np.pi / 2.0 - theta)
                k_ssb, _, _ = sky_basis(lam, beta)
                np.testing.assert_allclose(k_ssb, rotation @ k, atol=8e-15)
                self.assertAlmostEqual(t_ssb + k_ssb @ positions.mean(axis=0) / C_SI, t0)
                local = polarization_tensors(phi, np.pi / 2.0 - theta)
                ssb = polarization_tensors(lam, beta)
                expected = np.cos(2.0 * psi) * local["plus"] + np.sin(2.0 * psi) * local["cross"]
                actual = np.cos(2.0 * angle) * ssb["plus"] + np.sin(2.0 * angle) * ssb["cross"]
                np.testing.assert_allclose(actual, rotation @ expected @ rotation.T, atol=8e-15)

    def test_degenerate_triangle(self):
        with self.assertRaises(ValueError):
            detector_to_ssb(np.diag([1.0, 0.0, 0.0]), theta=0.0, phi=0.0)
