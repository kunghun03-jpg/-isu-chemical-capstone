"""Automatic graph-based interpretation of vibration changes."""

import math

import streamlit as st

from vibration.final_charts import render_ae_chart
from vibration.final_waveform_flow import render_waveform_flow
from vibration.final_distribution_flow import render_distribution_flow

from vibration.final_change_charts import change_spectrum_chart

from vibration.final_fault_charts import (
    feature_map,
    raised,
    FEATURE_LABELS,
    build_chart_frame,
    render_ratio_chart,
)


PATTERNS = {
    "rotation": (
        "rotation_1x",
        "rotation_2x",
        "rotation_3x",
    ),

    "outer": (
        "or_h1",
        "or_h2",
        "or_h3",
        "or_h4",
        "or_h5",
    ),

    "inner": (
        "ir_h1",
        "ir_h2",
    ),

    "impact": (
        "rms_ac",
        "peak_ac",
        "envelope_rms_ac",
        "energy_mid",
        "energy_high",
    ),

    "low_energy": (
        "energy_low",
    ),
}


def build_pattern_flow(physical):

    mapping = feature_map(physical)

    groups = {}

    for name, keys in PATTERNS.items():

        rows = [mapping[key] for key in keys]

        increased = [
            row for row in rows
            if raised(row)
        ]

        groups[name] = {
            "rows": rows,
            "raised": increased,
            "active": bool(increased),
        }

    fft_active = (
        groups["rotation"]["active"]
        or groups["low_energy"]["active"]
    )

    envelope_active = (
        groups["outer"]["active"]
        or groups["inner"]["active"]
        or groups["impact"]["active"]
    )

    return {
        "mapping": mapping,
        "groups": groups,
        "fft_active": fft_active,
        "envelope_active": envelope_active,
    }


def describe_row(row):

    label = FEATURE_LABELS[row["feature"]]

    ratio = row.get("ratio_to_median")

    ratio_text = (
        f"{float(ratio):.2f}배"
        if ratio is not None
        else "계산 불가"
    )

    status = (
        "정상 P90 초과"
        if raised(row)
        else "정상 P90 이하"
    )

    target = row.get("target_hz")
    actual = row.get("actual_peak_hz")

    frequency = ""

    if target is not None and actual is not None:

        frequency = (
            f"목표 {target:.2f}Hz / "
            f"실제 최대점 {actual:.2f}Hz · "
        )

    return (
        f"**{label}** — "
        f"{frequency}"
        f"입력값 {row['value']:.6g}, "
        f"정상 중앙값 {row['normal_median']:.6g}, "
        f"정상 P90 {row['normal_p90']:.6g}, "
        f"정상 중앙값 대비 {ratio_text} "
        f"({status})"
    )


def render_spectrum(physical, rows, kind):

    peaks = [
        row for row in rows
        if row.get("target_hz") is not None
        and row.get("actual_peak_hz") is not None
    ]

    markers = [
        (
            float(row["target_hz"]),
            FEATURE_LABELS[row["feature"]],
        )
        for row in peaks
    ]

    rotation = float(physical["rotation_hz"])

    if kind == "fft":

        limit = max(100, rotation * 5)

    elif markers:

        limit = max(
            hz for hz, _ in markers
        ) * 1.15

    else:

        limit = 1000

    limit = int(math.ceil(limit / 50) * 50)

    st.altair_chart(
        change_spectrum_chart(
            physical[kind],
            limit,
            peaks,
            rotation,
        ),
        width="stretch",
    )

    st.caption(
        "파란색: 정상 평균 · "
        "회색 영역: 정상 P10~P90 · "
        "빨간 선: 입력 신호 · "
        "주황 점선: 후보 주파수 · "
        "빨간 점: 정상 P90 초과 최대점 · "
        "회색 점: 정상 P90 이하 최대점"
    )


    st.caption(
        "빨간 음영은 해당 특징의 정상 P90을 "
        "초과한 최대점이 발견된 탐색 구간입니다. "
        "배율은 정상 중앙값 기준이며, "
        "모든 주파수의 초과를 의미하지 않습니다. "
        "대표 최대점 3개의 배율을 표시하며 "
        "나머지 수치는 마우스 오버로 확인할 수 있습니다."
    )


def render_rotation_flow(physical, flow):

    mapping = flow["mapping"]

    st.markdown("### 회전 관련 그래프 변화")

    keys = (
        "rotation_1x",
        "rotation_2x",
        "rotation_3x",
        "energy_low",
    )

    rows = [
        mapping[key] for key in keys
    ]

    render_spectrum(
        physical,
        rows,
        "fft",
    )

    render_ratio_chart(
        build_chart_frame(mapping, keys)
    )

    for row in rows:

        st.write(describe_row(row))

    one_x = raised(mapping["rotation_1x"])
    two_x = raised(mapping["rotation_2x"])
    three_x = raised(mapping["rotation_3x"])
    low = raised(mapping["energy_low"])

    st.markdown("**그래프 변화 해석**")

    if one_x and not two_x and not three_x:

        st.write(
            "회전 기본 성분 1X가 정상 P90을 "
            "초과했지만 2X와 3X는 초과하지 않았습니다. "
            "회전 기본 성분 중심의 변화이며 "
            "불평형 관련 점검 근거로 활용할 수 있습니다."
        )

    elif one_x and (two_x or three_x):

        st.write(
            "회전 기본 성분과 일부 고조파가 "
            "함께 증가했습니다. "
            "불평형뿐 아니라 체결부 느슨함 등 "
            "회전 관련 이상 가능성을 함께 확인해야 합니다."
        )

    elif two_x or three_x:

        st.write(
            "회전 고조파에서 정상 P90 초과가 "
            "관측되었습니다. "
            "체결 상태 및 회전 관련 진동을 "
            "점검할 필요가 있습니다."
        )

    if low:

        st.write(
            "저주파 에너지가 정상 P90을 초과했습니다. "
            "회전 및 설비 체결 상태와 관련된 "
            "진동 변화인지 확인할 필요가 있습니다."
        )


def render_bearing_flow(physical, flow):

    mapping = flow["mapping"]
    groups = flow["groups"]

    outer = groups["outer"]["active"]
    inner = groups["inner"]["active"]

    keys = []

    if outer:

        keys.extend(PATTERNS["outer"])

    if inner:

        keys.extend(PATTERNS["inner"])

    st.markdown("### 베어링 후보 주파수 변화")

    rows = [mapping[key] for key in keys]

    render_spectrum(
        physical,
        rows,
        "envelope",
    )

    render_ratio_chart(
        build_chart_frame(mapping, keys)
    )

    for row in rows:

        if raised(row):

            st.write(describe_row(row))

    st.markdown("**그래프 변화 해석**")

    if outer:

        count = len(groups["outer"]["raised"])

        st.write(
            f"외륜 후보 주파수에서 "
            f"{count}/5개 성분이 정상 P90을 "
            "초과했습니다. 외륜 관련 반복 충격 "
            "특성과 비교할 수 있습니다."
        )

    if inner:

        count = len(groups["inner"]["raised"])

        st.write(
            f"내륜 후보 주파수에서 "
            f"{count}/2개 성분이 정상 P90을 "
            "초과했습니다. 내륜 관련 반복 충격 "
            "특성과 비교할 수 있습니다."
        )

    if outer and inner:

        st.warning(
            "외륜과 내륜 관련 성분이 함께 증가했습니다. "
            "주파수 중복 및 다른 결함의 영향을 "
            "배제할 수 없으므로 특정 결함으로 "
            "확정하지 않습니다."
        )

    st.caption(
        "외륜 5.25X와 내륜 7.8178X는 "
        "실측 기반 후보값이며 이론적 결함 "
        "주파수는 미검증 상태입니다."
    )


def render_impact_flow(physical, flow):

    mapping = flow["mapping"]

    keys = PATTERNS["impact"]

    st.markdown("### 충격 및 에너지 변화")

    render_ratio_chart(
        build_chart_frame(mapping, keys)
    )

    for key in keys:

        st.write(
            describe_row(mapping[key])
        )

    st.markdown("**그래프 변화 해석**")

    if raised(mapping["peak_ac"]):

        st.write(
            "시간파형의 최대 진폭이 "
            "정상 P90을 초과했습니다."
        )

    if raised(mapping["envelope_rms_ac"]):

        st.write(
            "포락 RMS가 증가하여 "
            "충격 관련 진동의 크기 변화가 "
            "관측되었습니다."
        )

    if (
        raised(mapping["energy_mid"])
        or raised(mapping["energy_high"])
    ):

        st.write(
            "중·고주파 에너지 증가가 관측되었습니다. "
            "베어링 접촉면 및 전동체 등의 "
            "충격성 이상 여부를 점검할 수 있습니다."
        )

    st.caption(
        "충격 및 에너지 증가는 전동체에만 "
        "고유한 특징이 아닙니다."
    )


def render_pattern_flow(result):

    if result is None:
        return

    physical = result.get("physical")
    mixed = result.get("mixed_ae")

    with st.container(border=True):

        st.subheader(
            "정상 대비 그래프 변화 기반 이상 분석"
        )

        st.markdown("### 01. AI 판정 근거")

        if mixed is not None:

            score = float(mixed["score"])
            threshold = float(mixed["threshold"])
            abnormal = bool(
                mixed["predicted_anomaly"]
            )

            a, b, c = st.columns(3)

            a.metric(
                "AI 판정",
                "Abnormal" if abnormal else "Normal",
            )

            b.metric(
                "평균 복원오차",
                f"{score:.6f}",
            )

            c.metric(
                "정상 Q95 임계값",
                f"{threshold:.6f}",
            )

            st.write(
                f"복원오차는 임계값의 "
                f"{score / threshold:.2f}배입니다."
            )

        else:

            st.warning(
                "AE 판정 근거를 사용할 수 없습니다."
            )

        if (
            mixed is not None
            and result.get("reconstruction") is not None
        ):

            st.markdown(
                "### AE 입력·복원 스펙트럼 비교"
            )

            render_ae_chart(result)

            st.caption(
                "입력과 복원 스펙트럼의 차이를 "
                "제곱하여 복원오차를 계산합니다. "
                "최종 판정에는 8개 구간의 "
                "평균 복원오차를 사용합니다. "
                "아래 물리적 스펙트럼 분석과는 "
                "서로 다른 분석 기준입니다."
            )

        if physical is None:

            st.warning(
                "물리적 분석 결과가 없습니다."
            )

            return

        flow = build_pattern_flow(physical)
        groups = flow["groups"]

        st.divider()

        st.markdown(
            "### 02. 정상 대비 주요 그래프 변화"
        )

        st.caption(
            f"{physical['date']} · "
            f"{physical['rpm']} RPM · "
            f"정상 학습 파일 "
            f"{physical['normal_reference_count']}개 기준"
        )

        if flow["fft_active"]:

            render_rotation_flow(
                physical,
                flow,
            )

        bearing_active = (
            groups["outer"]["active"]
            or groups["inner"]["active"]
        )

        if bearing_active:

            st.divider()

            render_bearing_flow(
                physical,
                flow,
            )

        if groups["impact"]["active"]:

            st.divider()

            if not bearing_active:

                render_spectrum(
                    physical,
                    [],
                    "envelope",
                )

            render_waveform_flow(result)

            render_impact_flow(
                physical,
                flow,
            )

        if not (
            flow["fft_active"]
            or flow["envelope_active"]
        ):

            st.info(
                "비교한 물리적 특징에서 정상 P90 "
                "초과가 관측되지 않았습니다."
            )

        st.divider()

        st.markdown(
            "### 03. 기존 결함 데이터와의 특징 비교"
        )

        render_distribution_flow(result)

        st.divider()

        st.markdown("### 04. 종합 분석")

        mapping = flow["mapping"]

        changed = [
            row for row in mapping.values()
            if raised(row)
        ]

        st.write(
            f"전체 {len(mapping)}개 물리적 특징 중 "
            f"{len(changed)}개가 정상 P90을 "
            "초과했습니다."
        )

        if mixed is not None:

            abnormal = bool(
                mixed["predicted_anomaly"]
            )

            if abnormal and changed:

                st.warning(
                    "AE 이상 판정과 정상 기준 대비 "
                    "물리적 특징 증가가 함께 "
                    "관측되었습니다."
                )

            elif abnormal:

                st.warning(
                    "AE는 이상으로 판정했지만 "
                    "현재 비교한 물리적 특징에서 "
                    "P90 초과는 관측되지 않았습니다."
                )

            elif changed:

                st.info(
                    "AE는 정상으로 판정했지만 "
                    "일부 물리적 특징에서 정상 P90 "
                    "초과가 관측되었습니다."
                )

            else:

                st.success(
                    "AE 정상 판정 및 물리적 특징의 "
                    "P90 초과 미관측."
                )

        st.caption(
            "AE 복원오차와 물리적 특징 비교는 "
            "별도의 분석 결과입니다. "
            "그래프 변화는 이상 해석을 위한 "
            "참고 근거이며 특정 결함의 확정 진단이나 "
            "AE 판정의 직접적인 원인을 의미하지 않습니다."
        )
