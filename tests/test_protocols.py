"""Synthetic protocol tests. No participant data or network access required."""

import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from meco.cli import aggregate
from meco.cognition.benchmark import recording
from meco.data import Data, align, settings, targets, validate_subjects
from meco.joint.transfer import arms
from meco.metrics import cognitive, emotion
from meco.multimodal.benchmark import run, selected
from meco.multimodal.training import temporal_rows
from meco.unimodal.probes import features
from meco.unimodal.domain import evaluate, validate


class ProtocolTests(unittest.TestCase):
    def test_emotion_metrics_follow_task_even_with_only_two_observed_classes(self):
        subjects = np.array(["A"] * 4)
        truth = np.array([0, 0, 0, 1])
        pred = np.zeros(4, dtype=int)
        for task, expected in enumerate(
            [{"uar": 0.5}, {"uar": 0.5}, {"acc": 0.75}, {"acc": 0.75}]
        ):
            with self.subTest(task=task):
                scores = emotion(subjects, truth, pred, task)
                self.assertEqual(scores["A"], dict(windows=4, **expected))

    def test_cognitive_metrics_only_for_requested_outputs(self):
        mmse = np.array([26, 27, 28, 29])
        probability = np.array([0.5, 0.6, 0.7, 0.8])
        estimate = np.array([24, 27, 29, 30])
        self.assertEqual(cognitive(mmse, probability, None), {"uar": 0.5})
        self.assertEqual(cognitive(mmse, None, estimate), {"mae": 1.0})
        self.assertEqual(cognitive(mmse, probability, estimate), {"uar": 0.5, "mae": 1.0})

    def test_binary_boundary(self):
        row = dict(sentiment_3="neutral", emotion_5="neutral", valence="5", arousal="6")
        self.assertEqual(targets(row), (1, 3, 0, 1))

    def test_join_reorders(self):
        np.testing.assert_array_equal(align(["b", "a"], ["a", "b"]), [1, 0])

    def test_invalid_rating(self):
        with self.assertRaises(ValueError):
            targets(dict(valence="0", arousal="6"))

    def test_join_rejects_invalid_keys(self):
        for keys in [["a", "a"], ["a", "c"], ["a"]]:
            with self.assertRaises(ValueError):
                align(keys, ["a", "b"])

    def test_zip_and_extracted(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            buf = io.BytesIO()
            np.savez(buf, x=np.arange(4))
            (root / "test.npz").write_bytes(buf.getvalue())
            raw = Data(root).arrays("demo", "test")
            (root / "packages").mkdir()
            with ZipFile(root / "packages/demo.zip", "w") as z:
                z.writestr("test.npz", buf.getvalue())
            np.testing.assert_array_equal(raw["x"], Data(root).arrays("demo", "test")["x"])

    def test_cannot_leak_test_subject(self):
        with self.assertRaises(ValueError):
            validate_subjects(["P", "P"], ["train", "test"])

    def test_uda_mask(self):
        ids = np.array(["A/0", "B/0", "C/0"])
        roles = np.array(["train", "val", "test"])
        labels = np.zeros((3, 4), dtype=int)
        labels[2] = -999
        validate(ids, roles, labels)
        labels[2, 0] = 0
        with self.assertRaises(ValueError):
            validate(ids, roles, labels)

    def test_video_private_fusion_requires_video(self):
        with self.assertRaisesRegex(ValueError, "requires video"):
            run(Data("."), "fold1", 0, "EC", "misa_video_private", 0, "cpu", Path("."))

    def test_invalid_target_probabilities(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "predictions.npz"
            np.savez(path, sample_id=["A/0"], probability=[[-0.1, 0.6, 0.5]])
            with self.assertRaisesRegex(ValueError, "probabilities"):
                evaluate(Data(folder), "fold1", "EEG", 0, path)

    def test_subjects_and_roles_must_align(self):
        with self.assertRaises(ValueError):
            validate_subjects(["A", "B"], ["train"])

    def test_hubert_p3(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "features/ecg/hubert_ecg_base/p3"
            path.mkdir(parents=True)
            data = Data(folder)
            with self.assertRaisesRegex(ValueError, "HuBERT-ECG"):
                features(data, "fold1", "ecg/hubert_ecg_base")
            np.savez(path / "fold1.npz", sample_id=["S1"], x=np.ones((1, 768)))
            ids, x = features(data, "fold1", "ecg/hubert_ecg_base")
            self.assertEqual(ids.tolist(), ["S1"])
            self.assertEqual(x.shape, (1, 768))
        for task in range(4):
            for combo in ("VC", "EC", "VEC"):
                self.assertIn("ecg_hubert_base", selected("fold1", task, combo)[0])
        self.assertEqual(len(selected("fold1", 0, "VE")[0]), 2)

    def test_older_fusion_package(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "benchmarks/fusion/p3"
            path.mkdir(parents=True)
            np.savez(path / "fold1.npz", sample_id=["S1"])
            with self.assertRaisesRegex(ValueError, "HuBERT-ECG projection"):
                run(Data(folder), "fold1", 0, "VC", "early_linear", 0, "cpu", path)

    def test_context_respects_gaps_trials_and_roles(self):
        ids = [f"a/window_{i}" for i in [0, 1, 2, 4, 5, 6]] + ["b/window_7"]
        rows = temporal_rows(ids, np.array(["train"] * 4 + ["val"] * 3))
        np.testing.assert_array_equal(rows, [[0, 1, 2]])

    def test_scaling_does_not_see_held_out_rows(self):
        x = np.random.default_rng(7).normal(size=(20, 8))
        tr = np.arange(12)
        before = recording(x, tr)
        x[12:] += 1000
        np.testing.assert_allclose(before[tr], recording(x, tr)[tr])

    def test_disjoint_evaluation(self):
        item = {"subjects": {"A": {"uar": 1.0}}}
        with self.assertRaises(ValueError):
            aggregate({"one": item, "two": item})

    def test_locked_transfer_presets(self):
        config = settings("joint/transfer")
        for fold in config["folds"].values():
            for _, key in arms():
                self.assertIn(fold[key], range(len(config["presets"])))
