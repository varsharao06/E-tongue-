"""Regression tests using the repository's actual mapping definitions."""

import unittest
from itertools import combinations
from math import comb

from rasa_audit import audit, extract, load, normalize


class RasaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.axes, cls.chart = load()
        cls.report = audit(cls.axes, cls.chart)

    def test_mapping_coverage(self):
        self.assertEqual((len(self.chart), len(self.axes)), (5, 6))
        self.assertEqual(self.report["distinct_profiles"], 4)

    def test_shared_profile(self):
        self.assertEqual(self.report["identical_pairs"], [("Tulsi", "Turmeric")])
        self.assertEqual(self.chart["Tulsi"], {"katu", "tikta"})

    def test_unused_axis(self):
        self.assertEqual(self.report["unused_axes"], ["lavana"])

    def test_all_sizes(self):
        counts = self.report["preserving_subsets_by_size"]
        self.assertEqual(counts, [0, 0, 1, 8, 12, 6, 1])
        self.assertEqual(sum(counts), 28)

    def test_minimum(self):
        self.assertEqual(
            self.report["smallest_preserving_subsets"], [("kashaya", "madhura")]
        )

    def test_pairwise_check(self):
        # Independently check whether any previously distinct pair becomes equal.
        pairs = list(combinations(self.chart.values(), 2))
        for k, count in enumerate(self.report["preserving_subsets_by_size"]):
            lost = sum(
                any(a != b and (a ^ b).isdisjoint(subset) for a, b in pairs)
                for subset in combinations(self.axes, k)
            )
            self.assertEqual(count + lost, comb(len(self.axes), k))

    def test_missing_axis_rejected(self):
        with self.assertRaises(ValueError):
            normalize({k: list(v) for k, v in self.chart.items()}, self.axes[1:])

    def test_missing_definition_rejected(self):
        with self.assertRaises(ValueError):
            extract([], "herb_to_rasa")


if __name__ == "__main__":
    unittest.main()
