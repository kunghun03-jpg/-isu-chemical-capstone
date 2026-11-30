"""최종 발표용 웹 통합 분석 엔진.

기존 모델, 임계값 및 RF 적용 정책을 변경하지 않는다.
"""

import hashlib

import numpy as np

from vibration.web_inference import (
    preview_mat,
    upload_name,
    MAX_UPLOAD_BYTES,
)

from vibration.mixed_ae_inference import (
    SUPPORTED_DATES,
    SUPPORTED_RPMS,
)

from vibration.mixed_ae_bundle import (
    verify_bundle,
    predict_bundled_mixed_ae,
)

from vibration.dashboard_v3 import analyze_selected
from vibration.candidate_analysis import analyze_with_engine
from vibration.fault_evidence import analyze_fault_evidence


def validate_reconstruction(result, data):
    """화면의 복원 데이터와 실제 AE 점수가 일치하는지 검증."""

    frequency = np.asarray(data["frequency"])
    inputs = np.asarray(data["input"], dtype=np.float64)
    restored = np.asarray(
        data["reconstruction"], dtype=np.float64
    )
    scores = np.asarray(data["scores"], dtype=np.float64)

    if (
        frequency.shape != (3201,)
        or inputs.shape != (8, 3201)
        or restored.shape != inputs.shape
        or scores.shape != (8,)
    ):
        raise ValueError("혼합 AE 복원 데이터 크기 오류")

    if not all(
        np.isfinite(value).all()
        for value in (
            frequency, inputs, restored, scores
        )
    ):
        raise ValueError("혼합 AE 복원 데이터 수치 오류")

    calculated = np.mean(
        (inputs - restored) ** 2,
        axis=1,
        dtype=np.float64,
    )

    if not np.allclose(
        calculated,
        scores,
        rtol=1e-9,
        atol=1e-12,
    ):
        raise ValueError("복원 데이터와 구간별 MSE 불일치")

    if not np.allclose(
        scores,
        result["segment_scores"],
        rtol=1e-9,
        atol=1e-12,
    ):
        raise ValueError("혼합 AE 구간 점수 불일치")

    if not np.isclose(
        calculated.mean(),
        result["score"],
        rtol=1e-9,
        atol=1e-12,
    ):
        raise ValueError("혼합 AE 파일 점수 불일치")

    return True


def analyze_final(
    raw,
    date,
    rpm,
    filename,
    config,
    *,
    measurement_confirmed=False,
):
    """동일 입력에 대한 통합 분석을 한 번 실행한다."""

    if (
        not isinstance(raw, bytes)
        or not raw
        or len(raw) > MAX_UPLOAD_BYTES
    ):
        raise ValueError("유효한 MAT 파일이 필요합니다.")

    if date not in SUPPORTED_DATES:
        raise ValueError("지원하지 않는 측정 날짜입니다.")

    if (
        isinstance(rpm, bool)
        or not isinstance(rpm, (int, np.integer))
        or rpm not in SUPPORTED_RPMS
    ):
        raise ValueError("지원하지 않는 RPM입니다.")

    if measurement_confirmed is not True:
        raise ValueError("실제 측정 조건을 확인해 주세요.")

    rpm = int(rpm)

    preview = preview_mat(raw)

    result = {
        "input": {
            "filename": upload_name(filename),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "date": date,
            "rpm": rpm,
            "channel": 3,
            "fs": int(preview["fs"]),
            "samples": int(preview["samples"]),
            "duration": float(preview["duration"]),
        },
        "waveform": {
            "time": np.asarray(preview["time"]).copy(),
            "signal": np.asarray(preview["signal"]).copy(),
        },
        "mixed_ae": None,
        "reconstruction": None,
        "baseline_ae": None,
        "rf": None,
        "physical": None,
        "errors": {},
        "policy": {
            "exploratory_only": True,
            "approved_for_production": False,
            "run_independence_verified": False,
            "measurement_metadata_verified": False,
            "measurement_user_confirmed": True,
            "rf_gate": "baseline_ae",
            "physical_changes_ae_decision": False,
        },
    }

    # 1. 혼합 AE 이상 탐지 및 복원 데이터
    try:
        status = verify_bundle()

        if status["bundle_integrity_verified"] is not True:
            raise ValueError("혼합 AE 번들 검증 실패")

        mixed = predict_bundled_mixed_ae(
            raw,
            date,
            rpm,
            include_reconstruction=True,
        )

        reconstruction = mixed.pop("reconstruction")

        validate_reconstruction(
            mixed,
            reconstruction,
        )

        result["mixed_ae"] = mixed
        result["reconstruction"] = reconstruction

    except Exception as error:
        result["errors"]["mixed_ae"] = str(error)

    # 2. 기존 AE 및 기존 RF 적용 정책 유지
    try:
        baseline, _ = analyze_selected(
            raw,
            rpm,
            upload_name(filename),
            config,
        )

        if (
            baseline["input"]["sha256"]
            != result["input"]["sha256"]
            or baseline["input"]["rpm"] != rpm
        ):
            raise ValueError("기존 AE 분석 입력 불일치")

        result["baseline_ae"] = baseline

    except Exception as error:
        result["errors"]["baseline_ae"] = str(error)

    if result["baseline_ae"] is not None:
        try:
            candidate, _ = analyze_with_engine(
                raw,
                rpm,
                result["baseline_ae"],
            )

            result["rf"] = candidate

        except Exception as error:
            result["errors"]["rf"] = str(error)

    else:
        result["errors"]["rf"] = (
            "기존 AE 분석 실패로 RF 실행을 생략했습니다."
        )

    # 3. 물리적 결함 분석
    try:
        result["physical"] = analyze_fault_evidence(
            raw,
            date,
            rpm,
        )

    except Exception as error:
        result["errors"]["physical"] = str(error)

    # 분석별 실패 여부를 구분하여 표시
    if not result["errors"]:
        result["status"] = "complete"

    elif any(
        result[key] is not None
        for key in (
            "mixed_ae",
            "baseline_ae",
            "physical",
        )
    ):
        result["status"] = "partial"

    else:
        result["status"] = "failed"

    return result
