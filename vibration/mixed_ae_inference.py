"""Normal1·2 혼합 AE의 실험용 저장 모델 추론."""

from pathlib import Path
from io import BytesIO
import json

import numpy as np
import torch
from scipy.io import loadmat

from vibration.model import Autoencoder
from vibration.preprocessing import (
    ch3_log_spectra,
    apply_normalization,
)

METHOD = "C_mixed_per_frequency"

SUPPORTED_DATES = (
    "20260912",
    "20260916",
    "20260919",
)

SUPPORTED_RPMS = (900, 1200, 1800)

DEFAULT_ROOT = (
    Path(__file__).resolve().parents[1]
    / "outputs"
    / "experimental_normal1_training"
)


class MixedAEInferenceError(ValueError):
    """혼합 AE 입력 또는 저장 모델 검증 오류."""


class MixedAEInference:

    def __init__(self, date, rpm, model_root=None):

        if date not in SUPPORTED_DATES:
            raise MixedAEInferenceError(
                "지원하지 않는 측정 날짜입니다."
            )

        if (
            isinstance(rpm, bool)
            or not isinstance(rpm, (int, np.integer))
            or rpm not in SUPPORTED_RPMS
        ):
            raise MixedAEInferenceError(
                "지원하지 않는 RPM입니다."
            )

        self.date = date
        self.rpm = int(rpm)

        root = (
            Path(model_root)
            if model_root is not None
            else DEFAULT_ROOT
        )

        cohort = root / date / f"{rpm}rpm"
        folder = cohort / METHOD

        checkpoint_path = folder / "autoencoder.pt"
        normalization_path = folder / "normalization.npz"
        metadata_path = cohort / "experiment_metadata.json"

        for path in (
            checkpoint_path,
            normalization_path,
            metadata_path,
        ):
            if not path.is_file():
                raise MixedAEInferenceError(
                    f"필수 저장 파일 없음: {path.name}"
                )

        # 실험 정책 및 측정 조건 확인
        metadata = json.loads(
            metadata_path.read_text(encoding="utf-8")
        )

        if (
            metadata.get("date") != date
            or metadata.get("rpm") != rpm
            or metadata.get("threshold_method") != "Q95"
            or metadata.get("score_method") != "normalized_mse"
            or metadata.get("evaluation_status")
            != "exploratory_only"
            or metadata.get("approved_for_production")
            is not False
            or metadata.get("run_independence_verified")
            is not False
            or metadata.get("test_previously_examined")
            is not True
        ):
            raise MixedAEInferenceError(
                "실험 메타데이터 또는 검증 정책 불일치"
            )

        # 신뢰하는 로컬 체크포인트만 사용
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        if (
            checkpoint.get("normalization")
            != "per_frequency"
            or checkpoint.get("input_shape")
            != [1, 3201]
            or checkpoint.get("evaluation_status")
            != "exploratory_only"
            or checkpoint.get("approved_for_production")
            is not False
        ):
            raise MixedAEInferenceError(
                "저장 AE 설정 불일치"
            )

        state = checkpoint["model_state_dict"]

        if not state or not all(
            isinstance(value, torch.Tensor)
            and torch.isfinite(value).all().item()
            for value in state.values()
        ):
            raise MixedAEInferenceError(
                "AE 가중치에 잘못된 값이 있습니다."
            )

        self.model = Autoencoder().cpu()

        self.model.load_state_dict(
            state,
            strict=True,
        )

        self.model.eval()
        self.model.requires_grad_(False)

        # Normal Train 정규화 통계
        with np.load(
            normalization_path,
            allow_pickle=False,
        ) as data:

            if set(data.files) != {"mean", "std"}:
                raise MixedAEInferenceError(
                    "정규화 파일 구성 불일치"
                )

            self.mean = data["mean"].copy()
            self.std = data["std"].copy()

        if (
            self.mean.shape != (1, 1, 3201)
            or self.std.shape != (1, 1, 3201)
            or self.mean.dtype != np.float64
            or self.std.dtype != np.float64
            or not np.isfinite(self.mean).all()
            or not np.isfinite(self.std).all()
            or (self.std < 1e-6).any()
        ):
            raise MixedAEInferenceError(
                "정규화 통계 오류"
            )

        self.mean.setflags(write=False)
        self.std.setflags(write=False)

        self.threshold = float(
            checkpoint["threshold"]
        )

        recorded = float(
            metadata["thresholds"][METHOD]
        )

        if (
            not np.isfinite(self.threshold)
            or self.threshold <= 0
            or not np.isclose(
                self.threshold,
                recorded,
                rtol=1e-8,
                atol=1e-10,
            )
        ):
            raise MixedAEInferenceError(
                "저장 Q95 임계값 불일치"
            )

    def predict_signals(self, signals, fs, *, include_reconstruction=False):

        spectra = ch3_log_spectra(
            signals,
            fs,
        )

        normalized = apply_normalization(
            spectra,
            self.mean,
            self.std,
        )

        batch = torch.from_numpy(
            normalized
        ).float()

        with torch.inference_mode():

            reconstructed = self.model(batch)

            if reconstructed.shape != batch.shape:
                raise MixedAEInferenceError(
                    "AE 복원 배열 크기 불일치"
                )

            # 기존 오프라인 ae_scores 계산 방식 유지
            errors = (
                reconstructed.double()
                - batch.double()
            ).square().mean(dim=(1, 2))

        segment_scores = errors.cpu().numpy()

        if (
            segment_scores.shape != (8,)
            or not np.isfinite(segment_scores).all()
            or (segment_scores < 0).any()
        ):
            raise MixedAEInferenceError(
                "복원 이상 점수 오류"
            )

        score = float(
            np.mean(
                segment_scores,
                dtype=np.float64,
            )
        )

        abnormal = bool(
            score > self.threshold
        )

        result = {
            "method": METHOD,
            "date": self.date,
            "rpm": self.rpm,
            "normalization": "per_frequency",
            "score_method": "normalized_mse",
            "score": score,
            "threshold": self.threshold,
            "threshold_method": "Q95",
            "threshold_source": "normal_validation",
            "score_ratio": score / self.threshold,
            "predicted_anomaly": abnormal,
            "experimental_decision": (
                "Abnormal" if abnormal else "Normal"
            ),
            "segment_scores": segment_scores.tolist(),
            "segments": 8,
            "evaluation_status": "exploratory_only",
            "approved_for_production": False,
            "run_independence_verified": False,
            "measurement_metadata_verified": False,
            "test_previously_examined": True,
        }

        if include_reconstruction:
            from vibration.preprocessing import frequency_bins

            result["reconstruction"] = {
                "frequency": frequency_bins(),
                "input": batch.cpu().numpy()[:, 0, :].copy(),
                "reconstruction": (
                    reconstructed.cpu().numpy()[:, 0, :].copy()
                ),
                "scores": segment_scores.copy(),
            }

        return result

    def predict_mat(self, source, *, include_reconstruction=False):

        try:
            if isinstance(source, bytes):
                source = BytesIO(source)

            data = loadmat(
                source,
                variable_names=["signals", "fs"],
            )

            if "signals" not in data or "fs" not in data:
                raise MixedAEInferenceError(
                    "MAT 파일에 signals 또는 fs가 없습니다."
                )

        except MixedAEInferenceError:
            raise

        except Exception as error:
            raise MixedAEInferenceError(
                "MAT 파일을 읽을 수 없습니다."
            ) from error

        return self.predict_signals(
            data["signals"],
            data["fs"],
            include_reconstruction=include_reconstruction,
        )
