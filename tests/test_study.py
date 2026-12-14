"""Cross-check public results and pairing, without downloading image data."""

import unittest
from pathlib import Path

import pandas as pd

from experiments.calibration.report import summarize


class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = (
            Path(__file__).resolve().parents[1] / "experiments/calibration/results"
        )
        cls.data = pd.read_csv(cls.results / "splits.csv")
        cls.full = pd.read_csv(cls.results / "full_cv.csv")

    def test_published_tables_and_paired_decisions(self):
        summary, pairs = summarize(self.data, self.full)
        for name, frame in [("summary", summary), ("comparisons", pairs)]:
            pd.testing.assert_frame_equal(
                frame, pd.read_csv(self.results / f"{name}.csv"), rtol=1e-8, atol=1e-12
            )
        last = pairs[
            (pairs.n == 12288) & (pairs.comparison == "fixed_0.10_minus_0.05")
        ].iloc[0]
        self.assertEqual(
            (last.correct, last.cv_correct, last.full_cv_correct), (23, 0, 24)
        )
        self.assertEqual(summary.failures.sum(), 48)

    def test_missing_and_duplicate_rows_are_rejected(self):
        for data in [self.data.iloc[1:], pd.concat([self.data, self.data.iloc[:1]])]:
            with self.assertRaises(ValueError):
                summarize(data, self.full)
