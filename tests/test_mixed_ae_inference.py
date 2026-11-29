import json
import tempfile
import unittest

from io import BytesIO
from pathlib import Path

import numpy as np
import torch

from scipy.io import savemat

from vibration.model import Autoencoder

from vibration.mixed_ae_inference import (
    MixedAEInference,
    MixedAEInferenceError,
    METHOD,
)


class MixedAEInferenceTests(unittest.TestCase):

    def setUp(self):

        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

        self.root = Path(self.temp.name)
        self.date = "20260919"
        self.rpm = 1200

        self.cohort = (
            self.root / self.date / "1200rpm"
        )

        self.folder = self.cohort / METHOD
        self.folder.mkdir(parents=True)

        self.checkpoint_path = (
            self.folder / "autoencoder.pt"
        )

        self.norm_path = (
            self.folder / "normalization.npz"
        )

        self.metadata_path = (
            self.cohort / "experiment_metadata.json"
        )

        model = Autoencoder()

        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()

        self.checkpoint = {
            "model_state_dict": model.state_dict(),
            "best_epoch": 30,
            "validation_loss": 0.1,
            "threshold": 0.5,
            "normalization": "per_frequency",
            "input_shape": [1, 3201],
            "evaluation_status": "exploratory_only",
            "approved_for_production": False,
        }

        self.metadata = {
            "date": self.date,
            "rpm": self.rpm,
            "threshold_method": "Q95",
            "score_method": "normalized_mse",
            "thresholds": {METHOD: 0.5},
            "evaluation_status": "exploratory_only",
            "approved_for_production": False,
            "run_independence_verified": False,
            "test_previously_examined": True,
        }

        self.mean = np.zeros(
            (1, 1, 3201), dtype=np.float64
        )

        self.std = np.ones(
            (1, 1, 3201), dtype=np.float64
        )

        self.write_checkpoint()
        self.write_metadata()
        self.write_normalization()

        self.signals = np.zeros(
            (6, 65536), dtype=np.float64
        )

    def write_checkpoint(self):
        torch.save(
            self.checkpoint,
            self.checkpoint_path,
        )

    def write_metadata(self):
        self.metadata_path.write_text(
            json.dumps(self.metadata),
            encoding="utf-8",
        )

    def write_normalization(self):
        np.savez(
            self.norm_path,
            mean=self.mean,
            std=self.std,
        )

    def engine(self):
        return MixedAEInference(
            self.date,
            self.rpm,
            model_root=self.root,
        )

    def test_model_loading(self):

        engine = self.engine()

        self.assertEqual(engine.threshold, 0.5)
        self.assertFalse(engine.model.training)

        self.assertFalse(
            any(
                p.requires_grad
                for p in engine.model.parameters()
            )
        )

    def test_normal_decision(self):

        result = self.engine().predict_signals(
            self.signals, 25600
        )

        self.assertEqual(result["score"], 0.0)
        self.assertFalse(result["predicted_anomaly"])
        self.assertEqual(
            result["experimental_decision"], "Normal"
        )

    def test_abnormal_decision(self):

        self.mean.fill(2.0)
        self.write_normalization()

        result = self.engine().predict_signals(
            self.signals, 25600
        )

        self.assertAlmostEqual(result["score"], 4.0)
        self.assertTrue(result["predicted_anomaly"])
        self.assertEqual(
            result["experimental_decision"], "Abnormal"
        )

    def test_segment_score_aggregation(self):

        self.mean.fill(2.0)
        self.write_normalization()

        result = self.engine().predict_signals(
            self.signals, 25600
        )

        self.assertEqual(
            len(result["segment_scores"]), 8
        )

        self.assertAlmostEqual(
            result["score"],
            np.mean(result["segment_scores"]),
        )

    def test_threshold_boundary(self):

        self.mean.fill(1.0)
        self.write_normalization()

        self.checkpoint["threshold"] = 1.0
        self.metadata["thresholds"][METHOD] = 1.0

        self.write_checkpoint()
        self.write_metadata()

        result = self.engine().predict_signals(
            self.signals, 25600
        )

        self.assertEqual(result["score"], 1.0)
        self.assertFalse(result["predicted_anomaly"])

    def test_mat_signal_parity(self):

        engine = self.engine()

        raw = BytesIO()

        savemat(raw, {
            "signals": self.signals,
            "fs": 25600,
        })

        direct = engine.predict_signals(
            self.signals, 25600
        )

        uploaded = engine.predict_mat(
            raw.getvalue()
        )

        self.assertEqual(direct, uploaded)

    def test_experimental_policy(self):

        result = self.engine().predict_signals(
            self.signals, 25600
        )

        self.assertEqual(
            result["evaluation_status"],
            "exploratory_only",
        )

        for key in (
            "approved_for_production",
            "run_independence_verified",
            "measurement_metadata_verified",
        ):
            self.assertIs(result[key], False)

    def test_unsupported_date(self):

        with self.assertRaises(MixedAEInferenceError):
            MixedAEInference(
                "20261129", 1200, self.root
            )

    def test_unsupported_rpm(self):

        with self.assertRaises(MixedAEInferenceError):
            MixedAEInference(
                self.date, 1500, self.root
            )

    def test_invalid_signal_shape(self):

        with self.assertRaises(ValueError):
            self.engine().predict_signals(
                np.zeros((3, 65536)), 25600
            )

    def test_invalid_sampling_frequency(self):

        with self.assertRaises(ValueError):
            self.engine().predict_signals(
                self.signals, 16000
            )

    def test_nonfinite_signal(self):

        self.signals[0, 0] = np.nan

        with self.assertRaises(ValueError):
            self.engine().predict_signals(
                self.signals, 25600
            )

    def test_invalid_mat(self):

        with self.assertRaises(MixedAEInferenceError):
            self.engine().predict_mat(b"not a mat")

    def test_missing_mat_variables(self):

        raw = BytesIO()
        savemat(raw, {"fs": 25600})

        with self.assertRaises(MixedAEInferenceError):
            self.engine().predict_mat(raw.getvalue())

    def test_missing_checkpoint(self):

        self.checkpoint_path.unlink()

        with self.assertRaises(MixedAEInferenceError):
            self.engine()

    def test_invalid_normalization(self):

        self.std.fill(0.0)
        self.write_normalization()

        with self.assertRaises(MixedAEInferenceError):
            self.engine()

    def test_threshold_mismatch(self):

        self.metadata["thresholds"][METHOD] = 0.8
        self.write_metadata()

        with self.assertRaises(MixedAEInferenceError):
            self.engine()

    def test_nonfinite_weights(self):

        state = self.checkpoint["model_state_dict"]

        first = next(iter(state))
        state[first].fill_(float("nan"))

        self.write_checkpoint()

        with self.assertRaises(MixedAEInferenceError):
            self.engine()

    def test_metadata_condition_mismatch(self):

        self.metadata["rpm"] = 900
        self.write_metadata()

        with self.assertRaises(MixedAEInferenceError):
            self.engine()

    def test_production_policy_rejection(self):

        self.metadata["approved_for_production"] = True
        self.write_metadata()

        with self.assertRaises(MixedAEInferenceError):
            self.engine()


if __name__ == "__main__":
    torch.set_num_threads(4)
    unittest.main()
