import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import reproduce as study


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.out = Path(cls.temp.name)
        study.verify()
        cls.r = study.replay(cls.out)

    def test_marker_pairs_and_decisions(self):
        matrix, ((_,lo1,hi1),(_,lo2,hi2)) = study.marker_summary()
        self.assertEqual(matrix.shape,(40,3))
        self.assertTrue(lo1 < 0 < hi1)
        self.assertTrue(lo2 < hi2 < 0)

    def test_geometry_in_both_cohorts(self):
        geo = self.r['followups']['cell_type_geometry']
        for cohort, pairs, falling in [('HCA',120,120),('GSE194122',80,79)]:
            row = geo[cohort]
            self.assertEqual((row["pairs"], row["declines"]),(pairs, falling))
            self.assertGreater(row["mean_distinct"][2],row["mean_distinct"][1])
            self.assertLess(row["shared_change_95ci"][1],0)
            self.assertGreater(row["shared_change_95ci"][2],0)

    def test_superposition(self):
        genes = self.r['followups']['nonlinear_count_by_condition']
        _, low, high = genes['rarity_95ci']
        self.assertTrue(low < 0 < high)
        self.assertEqual([round(v,1) for v in genes["means"]],[93.8,95.0,93.3])

    def test_case_detection(self):
        np.testing.assert_allclose(self.r["marrow_logistic_AP"], [.734,.590,.730], atol=.0005)
        self.assertEqual([round(v) for v in self.r["marrow_extra_misses_and_95ci_over_seeds"]],[341,298,384])
        self.assertEqual([r[4] for r in study.blood_table()],["73","698--726","281--308","159--177","101--111","425--496","309--319"])

    def test_h3(self):
        vals=self.r["atlas_primary"]["by_block"]
        self.assertEqual(sum(v>0 for v in vals),8)
        self.assertEqual([round(v,2) for v in study.paired_estimate(vals)], [14.94,9.80,20.08])

    def test_outputs(self):
        for name, n in {"table2_marrow":14, "table3_blood":7, "paired_effects":4}.items():
            with (self.out/f"{name}.csv").open() as f:
                header,*data = csv.reader(f)
            self.assertEqual(len(data),n)
            self.assertTrue(all(len(row)==len(header) for row in data))
        self.assertTrue((self.out/"figure1.pdf").read_bytes().startswith(b"%PDF"))
        self.assertIn("followups",json.loads((self.out/"validation.json").read_text()))


if __name__ == "__main__":
    unittest.main()
