"""Unit tests for the unified v22 scoring primitives (Stage 0)."""
import math
import unittest

from validation_v22.scoring.score import f1_trajectory, point_error, wilson_interval


class TestF1(unittest.TestCase):
    def test_zero_zero(self):
        v, s = f1_trajectory(0, 0)
        self.assertEqual(v, 0.0)
        self.assertEqual(s, "zero_denominator")

    def test_zero_one_coordinate(self):
        for tr, pr in [(0, 0.5), (0.5, 0), (0, 1), (1, 0)]:
            v, s = f1_trajectory(tr, pr)
            self.assertEqual(v, 0.0)
            self.assertEqual(s, "finite")  # denominator > 0, numerator 0

    def test_ones(self):
        v, s = f1_trajectory(1, 1)
        self.assertAlmostEqual(v, 1.0)
        self.assertEqual(s, "finite")

    def test_three_quarters(self):
        v, s = f1_trajectory(0.75, 0.75)
        self.assertAlmostEqual(v, 0.75)
        self.assertEqual(s, "finite")

    def test_na(self):
        for a, b in [(None, 0.5), (0.5, None), (float("nan"), 0.5), ("x", 0.5)]:
            v, s = f1_trajectory(a, b)
            self.assertTrue(math.isnan(v))
            self.assertEqual(s, "missing_input")

    def test_out_of_range(self):
        v, s = f1_trajectory(1.2, 0.5)
        self.assertTrue(math.isnan(v))
        self.assertEqual(s, "out_of_range")


class TestOther(unittest.TestCase):
    def test_point_error_na(self):
        for x in [None, "", float("nan"), "nan"]:
            v, s = point_error(x)
            self.assertTrue(math.isnan(v))
            self.assertIn(s, ("no_match_or_no_prediction",))

    def test_point_error_zero_is_valid(self):
        v, s = point_error(0.0)
        self.assertEqual(v, 0.0)
        self.assertEqual(s, "finite")

    def test_wilson(self):
        lo, hi = wilson_interval(128, 144)
        self.assertAlmostEqual(lo, 0.827, places=3)
        self.assertAlmostEqual(hi, 0.930, places=3)
        lo, hi = wilson_interval(0, 7)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.354, places=3)


if __name__ == "__main__":
    unittest.main()
