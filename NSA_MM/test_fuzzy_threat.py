import itertools
import math
import unittest

import numpy as np

from fuzzy_threat import assess_threat

NAMES = ("s", "A", "V", "I")
GRID = [round(0.05 * k, 2) for k in range(21)]
HOLD = (0.2, 0.5, 0.8)


class TestBoundaries(unittest.TestCase):
    def test_all_zeros(self):
        self.assertTrue(0.0 <= assess_threat(0, 0, 0, 0) <= 1.0)

    def test_all_ones(self):
        self.assertTrue(0.0 <= assess_threat(1, 1, 1, 1) <= 1.0)

    def test_all_halves(self):
        self.assertTrue(0.0 <= assess_threat(0.5, 0.5, 0.5, 0.5) <= 1.0)


class TestOutputRange(unittest.TestCase):
    def test_finite_and_in_unit_interval(self):
        values = itertools.product((0.0, 0.1, 0.35, 0.5, 0.65, 0.9, 1.0), repeat=4)
        for args in values:
            q = assess_threat(*args)
            self.assertTrue(math.isfinite(q), args)
            self.assertTrue(0.0 <= q <= 1.0, (args, q))


class TestInvalidInputs(unittest.TestCase):
    def test_out_of_range_raises_value_error(self):
        for i in range(4):
            for bad in (-0.01, 1.01):
                args = [0.5] * 4
                args[i] = bad
                with self.subTest(name=NAMES[i], value=bad):
                    with self.assertRaises(ValueError):
                        assess_threat(*args)

    def test_nan_and_inf_raise_value_error(self):
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=bad):
                with self.assertRaises(ValueError):
                    assess_threat(bad, 0.5, 0.5, 0.5)

    def test_non_numeric_raises_type_error(self):
        with self.assertRaises(TypeError):
            assess_threat("0.5", 0.5, 0.5, 0.5)
        with self.assertRaises(TypeError):
            assess_threat(None, 0.5, 0.5, 0.5)

    def test_bool_raises_type_error(self):
        with self.assertRaises(TypeError):
            assess_threat(True, 0.5, 0.5, 0.5)


class TestMonotonicity(unittest.TestCase):
    TOL = 1e-4

    def test_monotone_in_each_input(self):
        violations = []
        max_decrease = 0.0
        for var in range(4):
            others = [i for i in range(4) if i != var]
            for combo in itertools.product(HOLD, repeat=3):
                prev = None
                for x in GRID:
                    args = [0.0] * 4
                    for idx, val in zip(others, combo):
                        args[idx] = val
                    args[var] = x
                    q = assess_threat(*args)
                    if prev is not None:
                        drop = prev - q
                        if drop > self.TOL:
                            violations.append((NAMES[var], combo, x, drop))
                            max_decrease = max(max_decrease, drop)
                    prev = q
        self.monotonicity_violations = violations
        self.max_decrease = max_decrease
        self.assertEqual(
            len(violations), 0,
            f"{len(violations)} violations, max decrease {max_decrease:.6f}",
        )


class TestContextSensitivity(unittest.TestCase):
    def test_asset_criticality_raises_threat(self):
        low = assess_threat(0.75, 0.2, 0.5, 0.8)
        high = assess_threat(0.75, 0.9, 0.5, 0.8)
        self.context = (low, high, (high - low) / low * 100.0)
        self.assertGreater(high, low)


if __name__ == "__main__":
    unittest.main()
