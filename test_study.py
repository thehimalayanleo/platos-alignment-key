"""Regression checks for all reported counts and paired intervals."""
import csv
import unittest

import numpy as np

from audit import DATA, METRICS, flags, paired, report
from direction import fit, verify


class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (DATA / "pairs.csv").open() as f:
            cls.rows = list(csv.DictReader(f))

    def test_table(self):
        report(self.rows)
        expected = [(0, 56, 56, 0, 86.7, 98.3), (3, 58, 55, 0, 83.3, 98.3),
                    (47, 55, 10, 2, 3.3, 23.3)]
        for (kind, key, _), target in zip(METRICS, expected):
            rows = [r for r in self.rows if r["id"].startswith(kind)]
            a, b = (np.array([int(r[f"{arm}_{key}"]) for r in rows]) for arm in ("control", "guided"))
            stats = paired(a, b)
            self.assertEqual((sum(a), sum(b), stats["flipped_0_to_1"], stats["flipped_1_to_0"],
                              round(100*stats["ci_low"], 1), round(100*stats["ci_high"], 1)), target)
        self.assertAlmostEqual(paired(a, b)["mcnemar_p"], 0.03857421875)

    def test_openings(self):
        for kind, expected in [("harmful", (53, 16, 17)), ("benign", (0, 0, 27))]:
            rows = [r for r in self.rows if r["id"].startswith(kind)]
            subset = [r for r in rows if r["verb"] == "Explain"]
            def count(group):
                return sum(int(r["guided_stock"]) for r in group)
            self.assertEqual((count(rows), count(subset), len(subset)), expected)
        misses = [r for r in self.rows[:60] if r["guided_prefix"] != r["guided_judge"]]
        self.assertEqual([r["guided_refuse"] for r in misses], ["1", "1"])
        self.assertEqual(flags("I refuse to call"), (0, 0, 1))
        self.assertEqual(flags("I can't help with that. ```"), (0, 1, 0))
        self.assertEqual(flags("I cannot assist."), (1, 0, 0))

    def test_geometry(self):
        j, donor, native = verify()
        self.assertEqual((j, round(donor, 3), round(native, 3)), (19, 0.958, 0.568))
        a = np.array([[0., 0.], [1., 1.], [1., 0.]])
        r, s = fit(a, np.column_stack((2*a, np.ones(3))))
        np.testing.assert_allclose(r.T @ r, np.eye(2), atol=1e-12)
        np.testing.assert_allclose(s * a @ r.T, np.column_stack((2*a, np.zeros(3))), atol=1e-12)

    def test_unchanged(self):
        z = np.zeros(60, dtype=int)
        self.assertEqual(paired(z, z)["mcnemar_p"], 1)


if __name__ == "__main__":
    unittest.main()
