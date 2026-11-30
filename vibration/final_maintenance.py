"""진동 분석 결과 기반 설비 점검 안내."""

import pandas as pd
import streamlit as st

from vibration.final_explanation import group_frequency_rows


CHECK_ITEMS = {
    "rotation_1x": (
        "회전 기본 성분 증가",
        [
            "회전체의 균형 및 편심 상태 확인",
            "밸런스 웨이트의 체결 상태 확인",
        ],
    ),
    "rotation_harmonics": (
        "회전 고조파 성분 증가",
        [
            "설비 고정 볼트 및 체결부 상태 확인",
            "설치 상태와 축 정렬 상태 확인",
        ],
    ),
    "outer": (
        "베어링 외륜 후보 성분 증가",
        [
            "베어링 외륜 및 하우징 상태 확인",
            "외륜 주변의 손상 및 결합 상태 점검",
        ],
    ),
    "inner": (
        "베어링 내륜 후보 성분 증가",
        [
            "베어링 내륜 및 축 결합부 상태 확인",
            "축과 베어링의 결합 상태 점검",
        ],
    ),
    "envelope": (
        "포락 신호 변동 증가",
        [
            "베어링 윤활 상태 확인",
            "반복 충격 및 접촉 상태 추가 점검",
        ],
    ),
}


def above_p90(row):

    return bool(
        row.get("above_reference_p90", False)
    )


def build_maintenance_advice(result):

    mixed = result.get("mixed_ae")
    physical = result.get("physical")

    advice = {
        "status": "unavailable",
        "observations": [],
        "checks": [],
        "physical_available": physical is not None,
    }

    if mixed is None:

        advice["checks"].append(
            "입력 데이터와 모델 실행 상태 확인"
        )

        return advice

    decision = mixed["experimental_decision"]

    advice["decision"] = decision

    triggered = []

    if physical is not None:

        groups = group_frequency_rows(physical)

        rotation = groups.get("rotation", [])
        outer = groups.get("outer", [])
        inner = groups.get("inner", [])

        rotation_hz = float(physical["rotation_hz"])

        for row in rotation:

            if not above_p90(row):
                continue

            target = row.get("target_hz")

            if target is None:
                continue

            if abs(float(target) - rotation_hz) < 0.01:

                triggered.append(
                    ("rotation_1x", row)
                )

            else:

                triggered.append(
                    ("rotation_harmonics", row)
                )

        for row in outer:

            if above_p90(row):
                triggered.append(("outer", row))

        for row in inner:

            if above_p90(row):
                triggered.append(("inner", row))

        comparisons = physical["comparisons"]

        rows = (
            comparisons.values()
            if isinstance(comparisons, dict)
            else comparisons
        )

        for row in rows:

            if (
                row.get("feature") == "envelope_rms_ac"
                and above_p90(row)
            ):
                triggered.append(("envelope", row))

    used_groups = set()

    for group, row in triggered:

        title, checks = CHECK_ITEMS[group]

        advice["observations"].append({
            "관측 특징": title,
            "후보 주파수 (Hz)": row.get("target_hz"),
            "실제 최대점 (Hz)": row.get("actual_peak_hz"),
            "정상 중앙값 대비": row.get(
                "ratio_to_median"
            ),
        })

        if group not in used_groups:

            advice["checks"].extend(checks)
            used_groups.add(group)

    if decision == "Abnormal":

        advice["status"] = "inspection"

        if not triggered:

            advice["checks"].append(
                "특정 결함을 단정하지 않고 "
                "전반적인 진동 발생 원인 점검"
            )

        advice["checks"].append(
            "동일 RPM 및 측정 조건에서 진동 재측정"
        )

        advice["checks"].append(
            "설비 담당자의 추가 점검 실시"
        )

    elif decision == "Normal" and triggered:

        advice["status"] = "review"

        advice["checks"].append(
            "정상 판정과 별개로 관측된 "
            "진동 특징을 확인하고 동일 조건 재측정"
        )

    elif decision == "Normal" and physical is None:

        advice["status"] = "limited"

        advice["checks"].append(
            "물리적 분석 기준 및 실행 상태 확인"
        )

        advice["checks"].append(
            "필요 시 동일 조건에서 추가 측정"
        )

    elif decision == "Normal":

        advice["status"] = "routine"

        advice["checks"].append(
            "정기적인 진동 데이터 측정 유지"
        )

        advice["checks"].append(
            "동일 운전 조건에서 이전 측정 기록과 비교"
        )

    advice["overlapping_peaks"] = False

    outer_peaks = [
        row.get("actual_peak_hz")
        for group, row in triggered
        if group == "outer"
    ]

    inner_peaks = [
        row.get("actual_peak_hz")
        for group, row in triggered
        if group == "inner"
    ]

    for outer_peak in outer_peaks:

        for inner_peak in inner_peaks:

            if (
                outer_peak is not None
                and inner_peak is not None
                and abs(outer_peak - inner_peak) < 1e-6
            ):
                advice["overlapping_peaks"] = True

    advice["checks"] = list(
        dict.fromkeys(advice["checks"])
    )

    return advice


def render_maintenance_advice(result):

    if result is None:
        return

    advice = build_maintenance_advice(result)

    with st.container(border=True):

        st.markdown("### 설비 점검 안내")

        status = advice["status"]

        if status == "inspection":

            st.warning(
                "추가 점검 권장 · 혼합 AE 이상 판정"
            )

        elif status == "review":

            st.info(
                "혼합 AE 정상 판정 · "
                "일부 진동 특징 증가 관측"
            )

        elif status == "routine":

            st.success(
                "혼합 AE 정상 범위 · 정기 측정 유지"
            )

        elif status == "limited":

            st.info(
                "혼합 AE 정상 판정 · "
                "물리적 분석 결과 확인 필요"
            )

        else:

            st.warning(
                "점검 안내에 필요한 분석 결과 부족"
            )

        if not advice["physical_available"]:

            st.caption(
                "물리적 분석 결과가 없어 "
                "구체적인 결함 관련 안내가 제한됩니다."
            )

        if advice["observations"]:

            st.markdown("**관측된 주요 특징**")

            st.dataframe(
                pd.DataFrame(
                    advice["observations"]
                ).round(4),
                hide_index=True,
                width="stretch",
            )

        if advice.get("overlapping_peaks"):

            st.info(
                "외륜과 내륜 후보 대역에서 "
                "동일한 최대 주파수 성분이 관측되었습니다. "
                "서로 독립적인 두 결함으로 해석하지 않습니다."
            )

        st.markdown("**권장 점검 항목**")

        for i, item in enumerate(
            advice["checks"], 1
        ):

            st.markdown(f"{i}. {item}")

        st.caption(
            "정상 P90 초과 특징에 따른 참고 점검 안내입니다. "
            "결함 확정 진단, 고장 위험도 평가, "
            "설비 정지 명령이 아닙니다."
        )

        st.caption(
            "실제 기계 점검은 설비 담당자가 "
            "안전 절차와 정비 지침에 따라 수행해야 합니다."
        )
