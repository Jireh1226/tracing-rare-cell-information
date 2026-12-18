"""Fixtures and exact original-pipeline checks before fresh fitting."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path('/work/rare-cell-study')
sys.path.insert(0,str(ROOT/'scripts'))
sys.path.insert(0,str(ROOT/'primary_resolution_2026-11-15'))
import numpy as np
import pandas as pd
from scipy.stats import t
from study_core import paired_draws, restored_weights, dimensionality
from analyze_replication import ci, direction, seed_values, summarize
from run_replication import SEEDS


class ReplicationTests(unittest.TestCase):
    def test_fixed_count_and_disjoint_rng_streams(self):
        self.assertEqual(SEEDS,list(range(10000,10040)))
        streams = [s+1000*f for f in range(3) for s in SEEDS]
        self.assertEqual(len(set(streams)),120)
        self.assertTrue(set(SEEDS).isdisjoint(range(5)))

    def test_interval_fixture(self):
        a = ci([-2,-1,0,1,2])
        self.assertEqual(a['mean'],0)
        self.assertAlmostEqual(a['half_width'],t.ppf(.975,4)*np.sqrt(2.5/5))
        self.assertEqual(direction(a,1),'unresolved')
        self.assertEqual(direction(ci([-5,-4,-3,-4,-5]),1),'contradicted')
        self.assertEqual(direction(ci([-5,-4,-3,-4,-5]),-1),'supported')

    def test_joint_retention_cannot_rescue_geometry(self):
        table = pd.DataFrame(dict(seed=range(5),H1=[1,1.1,1,1.1,1],H2=[1]*5,
            high_expression=[1]*5,low_expression=[1]*5,high_identification=[1]*5,low_identification=[1]*5))
        self.assertEqual(summarize(table)['H1_joint_status'],'contradicted_component')
        table.H1 = -table.H1
        self.assertEqual(summarize(table)['H1_joint_status'],'supported')
        table.low_identification = [-1,0,1,0,0]
        self.assertEqual(summarize(table)['H1_joint_status'],'unresolved')

    def test_original_seed_aggregation(self):
        records = json.loads((ROOT/'results/analysis_v1/RESULTS.json').read_text())['records']
        records = [r for r in records if r['model']=='relu' and r['width_role']=='primary']
        values = seed_values(records,list(range(5)))
        self.assertAlmostEqual(values.H1.mean(),.00005340838858678664,places=14)
        self.assertAlmostEqual(values.H2.mean(),-.0003365564308808997,places=14)
        self.assertAlmostEqual(values.H1.std(ddof=1),.0005260671980513717,places=14)
        self.assertAlmostEqual(values.H2.std(ddof=1),.0005395288245365441,places=14)
        self.assertTrue((values.high_expression>0).all())
        self.assertTrue((values.low_identification>0).all())

    def test_original_sampling_reproduces_exactly(self):
        obs = pd.read_csv(ROOT/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
        donors,labels = obs.donor_id.to_numpy(),obs.AuthorCellType.to_numpy()
        for fold in range(3):
            data = ROOT/f'data/processed/fold_{fold}'
            parts = np.load(data/'partitions.npz')
            draws = paired_draws(parts['train'],donors,labels,20000,1000*fold)
            original = np.load(data/'samples_seed_0.npz')
            for name in ['high','low']:
                np.testing.assert_array_equal(draws[name],original[name])
            np.testing.assert_array_equal(restored_weights(labels[draws['low']]=='cDC2'),original['weights'])

    def test_dimensionality_fixture(self):
        D,_ = dimensionality(np.eye(3))
        np.testing.assert_allclose(D,[1,1,1])
        D,_ = dimensionality(np.ones((1,3)))
        np.testing.assert_allclose(D,[1/3]*3)


if __name__=='__main__':
    unittest.main(verbosity=2)
