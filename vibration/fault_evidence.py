"""Exploratory physical evidence for uploaded vibration signals.

This module does not modify AE decisions or diagnose faults.
"""

from pathlib import Path
import json

import numpy as np

from scripts.analyze_fault_signatures import (
    analyze_signal,
    peak_component,
)
from vibration.web_inference import preview_mat


DEFAULT_ROOT = Path.home() / "fault-reference-v1"

DATES = ("20260912", "20260916", "20260919")
RPMS = (900, 1200, 1800)
BAND = (1800., 2800.)

FEATURE_KEYS = (
    "rotation_1x",
    "rotation_2x",
    "rotation_3x",
    "or_h1",
    "or_h2",
    "or_h3",
    "or_h4",
    "or_h5",
    "ir_h1",
    "ir_h2",
    "rms_ac",
    "peak_ac",
    "envelope_rms_ac",
    "energy_low",
    "energy_mid",
    "energy_high",
)

ARRAY_KEYS = (
    "frequency",
    "fft_mean",
    "fft_p10",
    "fft_p90",
    "envelope_frequency",
    "envelope_mean",
    "envelope_p10",
    "envelope_p90",
)


def load_reference(date, rpm, root=DEFAULT_ROOT):

    date = str(date)

    if date not in DATES or rpm not in RPMS:
        raise ValueError("지원하지 않는 날짜 또는 RPM입니다.")

    root = Path(root)

    manifest = json.loads(
        (root / "manifest.json").read_text(
            encoding="utf-8"
        )
    )

    expected = {
        "method": "C_mixed_per_frequency",
        "reference_source": "normal_train_only",
        "exploratory_only": True,
        "diagnosis_approved": False,
        "run_independence_verified": False,
        "channel": "CH3",
        "fs": 25600,
        "samples": 65536,
        "envelope_band_hz": [1800., 2800.],
        "trim_seconds": .1,
        "completed": True,
    }

    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(
                f"정상 기준 설정 불일치: {key}"
            )

    conditions = manifest.get("conditions", [])

    expected_conditions = {
        (d, r, 20) for d in DATES for r in RPMS
    }

    actual_conditions = {
        (v["date"], v["rpm"], v["normal_count"])
        for v in conditions
    }

    if (
        len(conditions) != 9
        or actual_conditions != expected_conditions
    ):
        raise ValueError("정상 기준 조합 불일치")

    folder = root / date / f"{rpm}rpm"

    metadata = json.loads(
        (folder / "reference.json").read_text(
            encoding="utf-8"
        )
    )

    if (
        metadata.get("date") != date
        or metadata.get("rpm") != rpm
        or metadata.get("normal_count") != 20
        or metadata.get("normal1_n") != 10
        or metadata.get("normal2_n") != 10
    ):
        raise ValueError("정상 기준 메타데이터 불일치")

    if set(metadata["features"]) != set(FEATURE_KEYS):
        raise ValueError("정상 기준 특징 구성 불일치")

    for key, stats in metadata["features"].items():

        values = [
            stats["mean"],
            stats["median"],
            stats["p10"],
            stats["p90"],
        ]

        if (
            not np.isfinite(values).all()
            or min(values) < 0
            or not (
                stats["p10"]
                <= stats["median"]
                <= stats["p90"]
            )
        ):
            raise ValueError(
                f"잘못된 정상 기준 통계: {key}"
            )

    with np.load(
        folder / "reference.npz",
        allow_pickle=False,
    ) as data:

        if set(data.files) != set(ARRAY_KEYS):
            raise ValueError("정상 기준 배열 구성 불일치")

        arrays = {
            key: data[key].copy()
            for key in ARRAY_KEYS
        }

    for key, array in arrays.items():
        if (
            array.ndim != 1
            or not np.isfinite(array).all()
            or np.any(array < 0)
        ):
            raise ValueError(
                f"잘못된 정상 기준 배열: {key}"
            )

    for axis, prefix in (
        ("frequency", "fft"),
        ("envelope_frequency", "envelope"),
    ):
        frequency = arrays[axis]

        if (
            frequency.size < 2
            or frequency[0] != 0
            or np.any(np.diff(frequency) <= 0)
        ):
            raise ValueError("정상 기준 주파수 오류")

        for suffix in ("mean", "p10", "p90"):
            if arrays[f"{prefix}_{suffix}"].shape != frequency.shape:
                raise ValueError("정상 스펙트럼 크기 불일치")

        if np.any(
            arrays[f"{prefix}_p10"]
            > arrays[f"{prefix}_p90"]
        ):
            raise ValueError("정상 스펙트럼 분포 오류")

    return metadata, arrays


def compare_value(key, value, stats, target=None,
                  actual_frequency=None):

    median = float(stats["median"])
    p90 = float(stats["p90"])
    value = float(value)

    if not np.isfinite(value) or value < 0:
        raise ValueError(f"잘못된 분석값: {key}")

    return {
        "feature": key,
        "target_hz": target,
        "actual_peak_hz": actual_frequency,
        "value": value,
        "normal_median": median,
        "normal_p90": p90,
        "ratio_to_median": (
            value / median
            if median > 1e-12 else None
        ),
        "above_reference_p90": bool(value > p90),
    }


def analyze_fault_evidence(
    raw, date, rpm, root=DEFAULT_ROOT
):

    metadata, reference = load_reference(
        date, rpm, root
    )

    preview = preview_mat(raw)

    result = analyze_signal(
        preview["signal"],
        preview["fs"],
        rpm,
        envelope_band=BAND,
        order_tolerance=1.,
        trim_seconds=.1,
    )

    if not np.array_equal(
        result["frequency"],
        reference["frequency"],
    ):
        raise ValueError("FFT 주파수 기준 불일치")

    if not np.array_equal(
        result["envelope_frequency"],
        reference["envelope_frequency"],
    ):
        raise ValueError("포락 주파수 기준 불일치")

    fr = rpm / 60
    rows = []

    def add_peak(key, frequency, amplitude,
                 target, tolerance):

        actual, value = peak_component(
            frequency,
            amplitude,
            target,
            tolerance,
        )

        rows.append(compare_value(
            key,
            value,
            metadata["features"][key],
            float(target),
            actual,
        ))

    # 1X, 2X, 3X 회전 성분
    for h in (1, 2, 3):

        add_peak(
            f"rotation_{h}x",
            result["frequency"],
            result["amplitude"],
            fr * h,
            1.,
        )

    # 외륜 후보 주파수와 고조파
    for h in range(1, 6):

        add_peak(
            f"or_h{h}",
            result["envelope_frequency"],
            result["envelope_amplitude"],
            5.25 * fr * h,
            .125 * fr,
        )

    # 내륜 후보 주파수
    for h in (1, 2):

        add_peak(
            f"ir_h{h}",
            result["envelope_frequency"],
            result["envelope_amplitude"],
            7.8178 * fr * h,
            2.,
        )

    # 공통 물리적 특징
    for key in (
        "rms_ac",
        "peak_ac",
        "envelope_rms_ac",
        "energy_low",
        "energy_mid",
        "energy_high",
    ):

        rows.append(compare_value(
            key,
            result["features"][key],
            metadata["features"][key],
        ))

    return {
        "date": str(date),
        "rpm": rpm,
        "rotation_hz": fr,
        "normal_reference_count": 20,
        "reference_source": "normal_train_only",

        "comparisons": rows,

        "fft": {
            "frequency": result["frequency"],
            "input": result["amplitude"],
            "normal_mean": reference["fft_mean"],
            "normal_p10": reference["fft_p10"],
            "normal_p90": reference["fft_p90"],
        },

        "envelope": {
            "frequency": result["envelope_frequency"],
            "input": result["envelope_amplitude"],
            "normal_mean": reference["envelope_mean"],
            "normal_p10": reference["envelope_p10"],
            "normal_p90": reference["envelope_p90"],
        },

        "envelope_peaks": result["envelope_peaks"],
        "fft_peaks": result["peaks"],
        "carrier_power_fraction":
            result["features"]["carrier_power_fraction"],

        "exploratory_only": True,
        "diagnosis_approved": False,
        "bearing_geometry_verified": False,
        "run_independence_verified": False,
        "ae_decision_modified": False,
    }
