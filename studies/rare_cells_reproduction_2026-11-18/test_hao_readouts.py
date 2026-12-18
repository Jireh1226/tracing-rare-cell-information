"""Small numerical and split checks, using no real test outcomes."""
import unittest
import numpy as np
from run_hao_readouts import draw_labels, sampling_weights, macro_loss, fit_logistic, fit_nn, predict_nn

class Checks(unittest.TestCase):
    def test_draw_and_weights(self):
        labels = np.tile(np.array(['MAIT']*60 + ['gdT']*60 + ['other']*180), 4)
        donors = np.repeat(['P1', 'P2', 'P3', 'P4'], 300)
        rows = np.arange(len(labels))
        p = draw_labels(rows, labels, donors, 0)
        self.assertEqual(len(p), 500)
        self.assertEqual(sum(labels[p] == 'MAIT'), 100)
        self.assertEqual(sum(labels[p] == 'gdT'), 100)
        self.assertTrue(np.array_equal(p, draw_labels(rows, labels, donors, 0)))
        w = sampling_weights(labels[p] == 'MAIT', .04)
        self.assertAlmostEqual(float(w[labels[p] == 'MAIT'].sum()/w.sum()), .04, places=6)
        self.assertAlmostEqual(float(w.mean()), 1., places=6)

    def test_logistic(self):
        rng = np.random.default_rng(83)
        x = rng.normal(size=(500, 8)).astype(np.float32)
        v = rng.normal(size=(200, 8)).astype(np.float32)
        y = (x[:, 0] + .5*rng.normal(size=500) > 0).astype(int)
        vy = (v[:, 0] + .5*rng.normal(size=200) > 0).astype(int)
        d = np.repeat(['A', 'B'], 100)
        model, info = fit_logistic(x, y, np.ones(500), v, vy, d)
        self.assertLess(macro_loss(vy, model.predict_proba(v)[:, 1], d), .5)
        self.assertTrue(all(r['converged'] for r in info['trials']))

    def test_neural(self):
        rng = np.random.default_rng(94)
        x = rng.normal(size=(500, 8)).astype(np.float32)
        v = rng.normal(size=(200, 8)).astype(np.float32)
        y, vy = (x[:, 0] > 0).astype(int), (v[:, 0] > 0).astype(int)
        d = np.repeat(['A', 'B'], 100)
        model, info = fit_nn(x, y, np.ones(500, dtype=np.float32), v, vy, d, 0)
        self.assertLess(macro_loss(vy, predict_nn(model, v), d), .3)
        self.assertGreaterEqual(len(info['trials']), 6)

if __name__ == '__main__':
    unittest.main()
