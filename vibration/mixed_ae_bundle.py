"""혼합 AE 배포 패키지 검증 및 실험용 추론."""

from pathlib import Path
import hashlib
import hmac
import json
import tempfile

import numpy as np

from vibration.mixed_ae_inference import (
    MixedAEInference,
    MixedAEInferenceError,
    METHOD,
    SUPPORTED_DATES,
    SUPPORTED_RPMS,
)


DEFAULT_BUNDLE_ROOT = (
    Path(__file__).resolve().parents[1]
    / "artifacts"
    / "mixed_ae"
)

MANIFEST_SHA256 = (
    "7a8168369d7ba7a11c2b193d449127719"
    "a0877e9df31f4d8d013a1b3b7f03d6e"
)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def required_files(date, rpm):

    prefix = f"{date}/{rpm}rpm"

    return (
        f"{prefix}/{METHOD}/autoencoder.pt",
        f"{prefix}/{METHOD}/normalization.npz",
        f"{prefix}/experiment_metadata.json",
    )


def verified_manifest(bundle_root=None):

    root = (
        Path(bundle_root)
        if bundle_root is not None
        else DEFAULT_BUNDLE_ROOT
    )

    path = root / "manifest.json"

    if not path.is_file():
        raise MixedAEInferenceError(
            "혼합 AE 배포 manifest가 없습니다."
        )

    raw = path.read_bytes()

    if not hmac.compare_digest(
        sha256(raw), MANIFEST_SHA256
    ):
        raise MixedAEInferenceError(
            "혼합 AE manifest 무결성 불일치"
        )

    manifest = json.loads(raw)

    expected = {
        "schema_version": 1,
        "method": METHOD,
        "normalization": "per_frequency",
        "score_method": "normalized_mse",
        "threshold_method": "Q95",
        "evaluation_status": "exploratory_only",
        "approved_for_production": False,
        "run_independence_verified": False,
        "test_previously_examined": True,
    }

    for key, value in expected.items():

        if (
            type(manifest.get(key)) is not type(value)
            or manifest.get(key) != value
        ):
            raise MixedAEInferenceError(
                f"배포 정책 불일치: {key}"
            )

    expected_conditions = {
        (date, rpm)
        for date in SUPPORTED_DATES
        for rpm in SUPPORTED_RPMS
    }

    datasets = manifest["datasets"]

    actual_conditions = {
        (item["date"], item["rpm"])
        for item in datasets
    }

    if (
        len(datasets) != 9
        or actual_conditions != expected_conditions
    ):
        raise MixedAEInferenceError(
            "배포 모델 구성 불일치"
        )

    for item in datasets:

        threshold = item["threshold"]

        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not np.isfinite(threshold)
            or threshold <= 0
        ):
            raise MixedAEInferenceError(
                "배포 임계값 오류"
            )

    expected_files = {
        relative
        for date, rpm in expected_conditions
        for relative in required_files(date, rpm)
    }

    if set(manifest["files"]) != expected_files:
        raise MixedAEInferenceError(
            "배포 파일 목록 불일치"
        )

    return root, manifest


def verified_file(root, manifest, relative):

    path = root / relative

    if not path.is_file():
        raise MixedAEInferenceError(
            f"배포 파일 없음: {relative}"
        )

    raw = path.read_bytes()

    if not hmac.compare_digest(
        sha256(raw),
        manifest["files"][relative],
    ):
        raise MixedAEInferenceError(
            f"배포 파일 무결성 불일치: {relative}"
        )

    return raw


def verify_bundle(bundle_root=None):

    root, manifest = verified_manifest(
        bundle_root
    )

    for relative in manifest["files"]:

        verified_file(
            root,
            manifest,
            relative,
        )

    return {
        "model_sets": 9,
        "verified_files": 27,
        "manifest_sha256": MANIFEST_SHA256,
        "bundle_integrity_verified": True,
        "approved_for_production": False,
    }


def predict_bundled_mixed_ae(
    source, date, rpm, bundle_root=None,
    *, include_reconstruction=False
):

    if date not in SUPPORTED_DATES:
        raise MixedAEInferenceError(
            "지원하지 않는 측정 날짜"
        )

    if (
        isinstance(rpm, bool)
        or not isinstance(rpm, (int, np.integer))
        or rpm not in SUPPORTED_RPMS
    ):
        raise MixedAEInferenceError(
            "지원하지 않는 RPM"
        )

    rpm = int(rpm)

    root, manifest = verified_manifest(
        bundle_root
    )

    # 검증한 바이트만 사용하여 추론
    with tempfile.TemporaryDirectory() as temporary:

        temporary = Path(temporary)

        for relative in required_files(date, rpm):

            raw = verified_file(
                root, manifest, relative
            )

            destination = temporary / relative

            destination.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            destination.write_bytes(raw)

        engine = MixedAEInference(
            date,
            rpm,
            model_root=temporary,
        )

        entry = next(
            item for item in manifest["datasets"]
            if item["date"] == date
            and item["rpm"] == rpm
        )

        if engine.threshold != entry["threshold"]:
            raise MixedAEInferenceError(
                "배포 임계값 일치 검증 실패"
            )

        result = engine.predict_mat(
            source,
            include_reconstruction=include_reconstruction,
        )

    result.update({
        "bundle_integrity_verified": True,
        "manifest_sha256": MANIFEST_SHA256,
        "reference_source": "verified_mixed_ae_bundle",
    })

    return result
