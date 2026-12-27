"""Проверка результатов из results.md для исходной установки."""
import unittest

from model import model


class ClosingBookTest(unittest.TestCase):
    def test_closing_times(self):
        for rho, k, expected_ms in [
            (0, 0, 497),
            (1.2, 0, 523),
            (1.2, 0.06162, 701),
            (0, 0.06162, 667),
        ]:
            with self.subTest(rho=rho, k=k):
                time, angle, _, _ = model(rho=rho, k=k)
                self.assertAlmostEqual(angle[-1], 1.0)
                self.assertAlmostEqual(time[-1] * 1000, expected_ms, delta=0.5)

    def test_time_step_convergence(self):
        coarse = model(dt=1e-5)[0][-1]
        fine = model(dt=5e-6)[0][-1]
        self.assertAlmostEqual(coarse, fine, delta=0.0001)
