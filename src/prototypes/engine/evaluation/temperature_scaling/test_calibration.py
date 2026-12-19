import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from . import calibration as cal
from . import run_project_calibration as legacy


def sample(k, split):
    return dict(task="exclusive_multiclass", score_type="raw_logits", split=split,
                model=f"test-{k}", model_version="v1", classes=[str(i) for i in range(k)],
                source="synthetic", recording_groups=[split + str(i) for i in range(4)],
                logits=[[2, 0] + [-2] * (k - 2)] * 4, labels=[0, 0, 0, 1])


class CalibrationTests(unittest.TestCase):
    def test_two_models(self):
        for k in (2, 5):
            artifact = cal.fit(sample(k, "fit"))
            result = cal.evaluate(sample(k, "eval"), artifact)
            self.assertLess(result["after"]["nll"], result["before"]["nll"])
            self.assertEqual(result["after"]["accuracy"], 0.75)
            if k == 2:
                self.assertAlmostEqual(artifact["temperature"], 2 / np.log(3))
                self.assertAlmostEqual(result["after"]["ece"], 0)
                self.assertAlmostEqual(result["after"]["brier"], 0.375)

    def test_no_finite_optimum_does_not_publish_temperature(self):
        # The fit loss is minimised at zero inverse temperature when the
        # decoder consistently puts its largest score on the wrong class.
        batch = dict(sample(2, "fit"), labels=[1, 1, 1, 1])
        with self.assertRaisesRegex(ValueError, "no unique finite positive optimum"):
            cal.fit(batch)

    def test_contracts(self):
        artifact = cal.fit(sample(2, "fit"))
        changes = dict(classes=["1", "0"], model="other", model_version="v2",
                       recording_groups=["fit0"] * 4, score_type="probabilities",
                       task="multilabel", split="fit")
        for key, value in changes.items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                cal.evaluate(dict(sample(2, "eval"), **{key: value}), artifact)

    def test_t_one(self):
        x = np.array([[3., 1.], [1., 3.]])
        values = legacy.metrics(x, np.array([0, 1]))
        self.assertAlmostEqual(values["mean_confidence"], 1 / (1 + np.exp(-2)))
        self.assertEqual(values["accuracy"], 1)
        self.assertEqual(values, legacy.metrics(x, np.array([0, 1]), 1.0))

    def test_historical_manifests(self):
        self.assertEqual([len(rows) for rows in legacy.load_splits()], [355, 355])

    def test_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            for split in ("fit", "eval"):
                (base / split).write_text(json.dumps(sample(3, split)))
            cli = [sys.executable, "-m", cal.__name__]
            subprocess.run(cli + ["fit", base/"fit", base/"artifact"], check=True)
            subprocess.run(cli + ["eval", base/"eval", base/"artifact", base/"report"], check=True)
            report = json.loads((base/"report").read_text())
            self.assertEqual(report["after"]["accuracy"], 0.75)
            self.assertEqual(report["calibration"], json.loads((base/"artifact").read_text()))
