import unittest

from train import learning_rate
from utils.config import load_config


class LearningRateTest(unittest.TestCase):
    def test_paper_schedule(self):
        cfg = load_config('config/train.yaml')['training']
        self.assertEqual(cfg['steps'], 10000)
        self.assertEqual(cfg['warmup_steps'], 100)
        for step, expected in [(0, 3e-7), (99, 3e-5), (100, 3e-5),
                               (3400, 2.01e-5), (9999, 3.03e-7), (10000, 3e-7)]:
            self.assertAlmostEqual(learning_rate(step, cfg), expected, places=12)

    def test_legacy_schedule(self):
        cfg = load_config('config/train.yaml')['training']
        cfg.pop('lr_schedule')
        cfg['warmup_steps'] = 100
        self.assertAlmostEqual(learning_rate(0, cfg), 3e-7)
        self.assertAlmostEqual(learning_rate(99, cfg), 3e-5)
        for step in (0, 100, 5000, 9999):
            self.assertEqual(learning_rate(step, cfg),
                             learning_rate(step, dict(cfg, lr_schedule='cosine')))
