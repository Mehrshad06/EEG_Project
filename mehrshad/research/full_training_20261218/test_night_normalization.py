"""Regression checks for the only V2 intervention and unchanged V1 input path."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import eesm_loso_engine as engine
from night_normalization import describe, transform, MODE
from n1_validation_multiplier import select_multiplier, shifted_logits


class NightNormalizationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(433)
        self.x = rng.normal(size=(4, 3, 3000)).astype('float32')
        self.x[0, 0, 0] = 100000

    def test_exact_definition_and_bound(self):
        info = describe(self.x)
        result = transform(self.x, info)
        for ch in range(3):
            a = self.x[:, ch].reshape(-1)
            lo, med, hi = np.percentile(a, [25, 50, 75])
            scale = max((hi-lo)/1.3489795, 1e-6)
            expected = np.clip((a.astype(float)-med)/scale, -10, 10)
            np.testing.assert_array_equal(result[:, ch].reshape(-1), expected.astype('float32'))
            self.assertAlmostEqual(info['pct_clipped'][ch], 100*np.mean(np.abs((a.astype(float)-med)/scale)>10))
        self.assertLessEqual(np.abs(result).max(), 10)

    def test_no_other_night_or_channel_dependency(self):
        original = describe(self.x)
        other = self.x.copy(); other[:, 1:] *= 100
        changed = describe(other)
        self.assertEqual(original['med'][0], changed['med'][0])
        self.assertEqual(original['scale'][0], changed['scale'][0])
        self.assertEqual(original, describe(self.x))
        constant = describe(np.ones_like(self.x))
        self.assertEqual(constant['scale'], [1e-6]*3)
        np.testing.assert_array_equal(transform(np.ones_like(self.x), constant), 0)

    def test_label_independence_and_global_compatibility(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            np.save(folder/'x.npy', self.x)
            np.save(folder/'y.npy', np.arange(4))
            np.save(folder/'ids.npy', np.arange(4))
            row = dict(folder=str(folder), record='night')
            with patch.object(engine, 'ACTIVE_NORM', 'global_train'):
                np.testing.assert_array_equal(engine.read_record(row)[0], self.x)
            with patch.object(engine, 'ACTIVE_NORM', MODE), patch.object(engine, 'NIGHT_METADATA', {'night': describe(self.x)}):
                a = engine.read_record(row)[0]
                np.save(folder/'y.npy', np.zeros(4, dtype=int))
                b = engine.read_record(row)[0]
                np.testing.assert_array_equal(a, b)
                np.testing.assert_array_equal(a, transform(self.x, describe(self.x)))

    def test_supplement_fits_validation_only(self):
        rng = np.random.default_rng(433)
        y = np.tile(np.arange(5), 10)
        logits = rng.normal(size=(len(y), 5))
        logits[np.arange(len(y)), y] += 1
        validation = dict(truth=y, logits=logits, subjects=np.repeat(['v1', 'v2'], 25),
                          records=np.repeat(['night1', 'night2'], 25), epoch_ids=np.tile(np.arange(25), 2))
        a = select_multiplier(validation, 1.5)
        # There is no test-data argument in the fitting API.
        self.assertEqual(a, select_multiplier(validation, 1.5))
        self.assertEqual(a['fit_subjects'], ['v1', 'v2'])
        if not a['fallback_unchanged_argmax']:
            self.assertGreaterEqual(a['validation_precision']+1e-12, a['precision_floor'])
        np.testing.assert_allclose(shifted_logits(logits, 1.5, 1.), logits/1.5)


if __name__ == '__main__':
    unittest.main()
