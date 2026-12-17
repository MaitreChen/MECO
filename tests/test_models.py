"""CPU forward and gradient checks for benchmark model families."""

import unittest

import numpy as np
import torch

from meco.data import settings
from meco.joint.dataset import Dataset
from meco.joint.learning import Trainer
from meco.joint.learning import settings as strategies
from meco.multimodal.training import METHODS, TEMPORAL, build
from meco.unimodal.alignment import Model, adaptation_loss


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(7)

    def test_fusion(self):
        config = settings("multimodal/training")["categorical"]
        for method in METHODS:
            with self.subTest(method=method):
                net = build(method, [6, 8, 10], 3, config)
                shape = (6, 3) if method in TEMPORAL else (6,)
                pred = net([torch.randn(*shape, d) for d in [6, 8, 10]])
                self.assertEqual(tuple(pred.shape), (6, 3))
                pred.square().mean().backward()

    def test_video_private_fusion_with_two_streams(self):
        config = settings("multimodal/training")["categorical"]
        net = build("misa_video_private", [6, 8], 3, config)
        output = net([torch.randn(4, 6), torch.randn(4, 8)])
        self.assertEqual(output.shape, (4, 3))
        self.assertEqual(net.private_indices, (1,))

    def test_uda(self):
        for stream, shape in [("Video", (16, 43)), ("EEG", (4, 24)), ("ECG", (1000,))]:
            net = Model(stream, "DL", shape, 3)
            z, logits = net(torch.randn(12, *shape))
            for method in ("Source-only", "DANN", "JAN", "UDDA"):
                loss = adaptation_loss(
                    method,
                    net,
                    z[:6],
                    logits[:6],
                    torch.arange(6) % 3,
                    z[6:],
                    logits[6:],
                    0.2,
                    10,
                    50,
                )
                self.assertTrue(torch.isfinite(loss))
                loss.backward(retain_graph=True)

    def test_trial_cannot_cross_participants(self):
        cohort = dict(person=np.array([0, 1]), trial=np.array([0, 0]), stimulus=np.array([1]))
        x = np.ones((2, 1), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "span participants"):
            Dataset(cohort, np.array(["train", "test"]), x, x, 1, "cpu")

    def test_joint(self):
        idx = np.arange(42)
        roles = np.repeat(["train", "val", "test"], [26, 8, 8])
        cohort = dict(
            person=idx,
            trial=idx,
            stimulus=idx % 3,
            mmse=(22 + idx % 9).astype("float32"),
            y=np.column_stack([idx % n for n in (3, 5, 2, 2)]),
        )
        rng = np.random.default_rng(1)
        x = rng.normal(size=(42, 12)).astype("float32")
        ds = Dataset(cohort, roles, x, x, 1, "cpu")
        for name, tasks, mode in strategies():
            with self.subTest(name=name):
                fit = Trainer(ds, tasks, mode, 0)
                fit.step(1)
                self.assertTrue(np.isfinite(fit.val()))
