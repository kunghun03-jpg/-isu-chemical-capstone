"""Physical evidence charts for the final vibration dashboard."""

import math

import altair as alt
import pandas as pd
import streamlit as st

from vibration.final_charts import spectrum_chart


FEATURE_LABELS = {
    "rotation_1x": "1X 회전 성분",
    "rotation_2x": "2X 회전 성분",
    "rotation_3x": "3X 회전 성분",
    "or_h1": "외륜 H1",
    "or_h2": "외륜 H2",
    "or_h3": "외륜 H3",
    "or_h4": "외륜 H4",
    "or_h5": "외륜 H5",
    "ir_h1": "내륜 H1",
    "ir_h2": "내륜 H2",
    "rms_ac": "AC RMS",
    "peak_ac": "AC Peak",
    "envelope_rms_ac": "포락 RMS",
    "energy_low": "저주파 에너지",
    "energy_mid": "중주파 에너지",
    "energy_high": "고주파 에너지",
}


GROUPS = {
    "불평형": (
        "rotation_1x",
        "rotation_2x",
        "rotation_3x",
    ),

    "느슨함": (
        "rotation_1x",
        "rotation_2x",
        "rotation_3x",
        "energy_low",
        "energy_mid",
    ),

    "베어링 외륜": (
        "or_h1",
        "or_h2",
        "or_h3",
        "or_h4",
        "or_h5",
    ),

    "베어링 내륜": (
        "ir_h1",
        "ir_h2",
    ),

    "베어링 전동체": (
        "envelope_rms_ac",
        "peak_ac",
        "rms_ac",
        "energy_mid",
        "energy_high",
    ),
}


PRIMARY = {
    "불평형": ("rotation_1x",),

    "느슨함": (
        "rotation_2x",
        "rotation_3x",
        "energy_low",
    ),

    "베어링 외륜": ("or_h1",),

    "베어링 내륜": ("ir_h1",),

    "베어링 전동체": (
        "envelope_rms_ac",
        "energy_high",
    ),
}


def valid_ratio(value):

    if value is None:
        return None

    value = float(value)

    if not math.isfinite(value) or value < 0:
        return None

    return value


def ratio_text(value):

    value = valid_ratio(value)

    return (
        f"{value:.2f}배"
        if value is not None else "계산 불가"
    )


def feature_map(physical):

    comparisons = physical["comparisons"]

    rows = (
        comparisons.values()
        if isinstance(comparisons, dict)
        else comparisons
    )

    mapping = {}

    for row in rows:

        key = row["feature"]

        if key in mapping:
            raise ValueError("중복 물리적 특징")

        mapping[key] = row

    if set(mapping) != set(FEATURE_LABELS):
        raise ValueError("물리적 특징 구성 불일치")

    return mapping


def raised(row):

    return bool(row.get("above_reference_p90"))


def build_chart_frame(mapping, keys):

    records = []

    for order, key in enumerate(keys):

        row = mapping[key]

        median = float(row["normal_median"])
        p90 = float(row["normal_p90"])
        value = float(row["value"])

        ratio = valid_ratio(
            row["ratio_to_median"]
        )

        p90_ratio = (
            p90 / median
            if median > 1e-12 else None
        )

        target = row.get("target_hz")
        actual = row.get("actual_peak_hz")

        label = FEATURE_LABELS[key]

        if target is not None:
            label += f" · {target:.2f}Hz"

        records.append({
            "order": order,
            "feature": key,
            "성분": label,
            "목표 주파수": target,
            "실제 최대점": actual,
            "입력값": value,
            "정상 중앙값": median,
            "정상 P90": p90,
            "정상 대비": ratio,
            "P90 배율": p90_ratio,
            "비교 결과": (
                "P90 초과"
                if raised(row) else "P90 이하"
            ),
        })

    return pd.DataFrame(records)


def render_ratio_chart(frame):

    chart_data = frame.dropna(
        subset=["정상 대비", "P90 배율"]
    ).copy()

    if chart_data.empty:

        st.info("정상 대비 배율을 계산할 수 없습니다.")
        return

    base = alt.Chart(chart_data)

    y = alt.Y(
        "성분:N",
        sort=chart_data["성분"].tolist(),
        title=None,
        axis=alt.Axis(
            labelOverlap=False,
            labelLimit=250,
            labelPadding=12,
        ),
        scale=alt.Scale(
            paddingInner=0.4,
            paddingOuter=0.25,
        ),
    )

    # symlog also supports zero-valued features.
    scale = alt.Scale(
        type="symlog",
        constant=1,
    )

    x = alt.X(
        "정상 대비:Q",
        title="정상 중앙값 대비 배율",
        scale=scale,
        axis=alt.Axis(
            values=[0, 0.1, 1, 10, 100, 1000],
            format="~g",
            labelOverlap=False,
        ),
    )

    bars = base.mark_bar(
        size=20,
        cornerRadiusEnd=3,
    ).encode(
        x=x,
        y=y,
        color=alt.Color(
            "비교 결과:N",
            scale=alt.Scale(
                domain=[
                    "P90 초과",
                    "P90 이하",
                ],
                range=[
                    "#dc2626",
                    "#94a3b8",
                ],
            ),
            legend=alt.Legend(
                title=None,
                orient="bottom",
                direction="horizontal",
            ),
        ),
        tooltip=[
            "성분:N",
            alt.Tooltip(
                "목표 주파수:Q",
                format=".2f",
            ),
            alt.Tooltip(
                "실제 최대점:Q",
                format=".2f",
            ),
            alt.Tooltip(
                "입력값:Q",
                format=".6g",
            ),
            alt.Tooltip(
                "정상 중앙값:Q",
                format=".6g",
            ),
            alt.Tooltip(
                "정상 P90:Q",
                format=".6g",
            ),
            alt.Tooltip(
                "정상 대비:Q",
                format=".2f",
            ),
            "비교 결과:N",
        ],
    )

    # Feature-specific normal P90 marker.
    p90 = base.mark_tick(
        color="#d97706",
        thickness=3,
        size=24,
    ).encode(
        x=alt.X(
            "P90 배율:Q",
            scale=scale,
        ),
        y=y,
        tooltip=[
            "성분:N",
            alt.Tooltip(
                "P90 배율:Q",
                format=".2f",
            ),
        ],
    )

    # All normal medians correspond to 1.
    normal = alt.Chart(
        pd.DataFrame({"baseline": [1.0]})
    ).mark_rule(
        color="#2563eb",
        strokeDash=[5, 4],
        strokeWidth=2,
    ).encode(
        x=alt.X(
            "baseline:Q",
            scale=scale,
        )
    )

    labels = base.mark_text(
        align="left",
        dx=5,
        fontSize=11,
    ).encode(
        x=x,
        y=y,
        text=alt.Text(
            "정상 대비:Q",
            format=".2f",
        ),
    )

    chart = (
        bars + p90 + normal + labels
    ).properties(
        height=alt.Step(48)
    ).configure_view(
        stroke=None
    ).configure_axis(
        labelFontSize=12,
        titleFontSize=12,
    )

    st.altair_chart(
        chart,
        width="stretch",
    )

    st.caption(
        "파란 점선: 정상 중앙값(1배) · "
        "주황 표시: 특징별 정상 P90 · "
        "빨간 막대: P90 초과. "
        "큰 배율과 작은 배율을 함께 보기 위해 "
        "대칭 로그 척도를 사용합니다."
    )

    omitted = len(frame) - len(chart_data)

    if omitted:

        st.caption(
            f"정상 중앙값이 너무 작은 {omitted}개 "
            "특징은 배율 그래프에서 제외했습니다. "
            "원시 측정값은 상세 표에서 확인할 수 있습니다."
        )


def render_summary_cards(mapping):

    columns = [
        *st.columns(3),
        *st.columns(2),
    ]

    for column, (name, keys) in zip(
        columns, GROUPS.items()
    ):

        primary = PRIMARY[name]

        count = sum(
            raised(mapping[key])
            for key in keys
        )

        primary_count = sum(
            raised(mapping[key])
            for key in primary
        )

        first = mapping[primary[0]]

        with column:

            with st.container(border=True):

                st.markdown(f"**{name}**")

                st.caption(
                    FEATURE_LABELS[primary[0]]
                )

                st.markdown(
                    "### "
                    + ratio_text(
                        first["ratio_to_median"]
                    )
                )

                st.caption(
                    f"P90 초과: {count}/{len(keys)}"
                )

                if primary_count:

                    st.markdown(
                        ":orange[주요 관련 특징 증가]"
                    )

                elif count:

                    st.caption(
                        "일부 관련 특징 증가"
                    )

                else:

                    st.caption(
                        "P90 초과 미관측"
                    )


def render_observation(name, mapping):

    keys = GROUPS[name]

    exceeded = [
        mapping[key]
        for key in keys
        if raised(mapping[key])
    ]

    st.markdown("**물리적 관측 근거**")

    if not exceeded:

        st.write(
            "선택한 관련 특징에서 정상 P90 "
            "초과가 관측되지 않았습니다."
        )

    for row in exceeded:

        label = FEATURE_LABELS[row["feature"]]

        ratio = ratio_text(
            row["ratio_to_median"]
        )

        target = row.get("target_hz")
        peak = row.get("actual_peak_hz")

        if target is not None and peak is not None:

            st.write(
                f"• {label}: 목표 {target:.2f}Hz, "
                f"실제 최대점 {peak:.2f}Hz, "
                f"정상 중앙값 대비 {ratio}."
            )

        else:

            st.write(
                f"• {label}: 정상 중앙값 대비 "
                f"{ratio}, 정상 P90 초과."
            )

    if name == "불평형":

        if raised(mapping["rotation_1x"]):

            st.info(
                "회전 기본 성분 증가가 관측되어 "
                "불평형 관련 점검 근거로 활용할 수 있습니다."
            )

    elif name == "느슨함":

        st.info(
            "회전 고조파 및 저주파 진동 변화를 "
            "체결부·설치 상태 점검 근거로 활용합니다. "
            "느슨함에서도 모든 고조파가 "
            "반드시 증가하는 것은 아닙니다."
        )

    elif name == "베어링 외륜":

        st.info(
            "5.25X 및 정수배 후보 성분을 비교합니다. "
            "실측 기반 외륜 관련 특징이며 "
            "이론적 BPFO는 미검증 상태입니다."
        )

    elif name == "베어링 내륜":

        st.info(
            "7.8178X 및 2차 후보 성분을 비교합니다. "
            "실측 기반 내륜 관련 특징이며 "
            "이론적 BPFI는 미검증 상태입니다."
        )

    elif name == "베어링 전동체":

        st.info(
            "포락 RMS, 충격 크기 및 대역별 "
            "에너지를 비교합니다. "
            "전동체에만 고유한 특징은 아니며 "
            "이론적 전동체 결함 주파수는 미확인입니다."
        )


def render_overlap_warning(mapping):

    outer = [
        mapping[f"or_h{h}"]
        for h in range(1, 6)
    ]

    inner = [
        mapping[f"ir_h{h}"]
        for h in range(1, 3)
    ]

    overlaps = []

    for a in outer:

        for b in inner:

            pa = a.get("actual_peak_hz")
            pb = b.get("actual_peak_hz")

            if pa is None or pb is None:
                continue

            if not (raised(a) and raised(b)):
                continue

            if math.isclose(
                pa, pb,
                rel_tol=0,
                abs_tol=1e-6,
            ):

                overlaps.append(
                    f"{FEATURE_LABELS[a['feature']]} / "
                    f"{FEATURE_LABELS[b['feature']]} "
                    f"({pa:.2f}Hz)"
                )

    if overlaps:

        st.warning(
            "동일 최대점 중복 관측: "
            + " · ".join(overlaps)
            + ". 독립적인 두 결함의 증거가 아닙니다."
        )

    elif (
        any(raised(row) for row in outer)
        and any(raised(row) for row in inner)
    ):

        st.warning(
            "외륜과 내륜 관련 특징이 모두 증가했습니다. "
            "특정 결함 유형을 확정할 수 없습니다."
        )


def select_observation_group(mapping):

    candidates = []

    for name, keys in PRIMARY.items():

        for key in keys:

            row = mapping[key]

            if not raised(row):
                continue

            p90 = float(row["normal_p90"])
            value = float(row["value"])

            if p90 <= 1e-12:
                continue

            candidates.append({
                "group": name,
                "feature": key,
                "p90_ratio": value / p90,
                "row": row,
            })

    if not candidates:
        return None

    return max(
        candidates,
        key=lambda item: item["p90_ratio"],
    )


def render_main_observation(mapping):

    observation = select_observation_group(mapping)

    st.markdown("### 주요 물리적 관측 결과")

    if observation is None:

        st.info(
            "주요 비교 특징에서 정상 P90 초과가 "
            "확인되지 않았습니다. "
            "결함이 없음을 의미하지는 않습니다."
        )

        return "불평형"

    name = observation["group"]
    row = observation["row"]
    feature = FEATURE_LABELS[row["feature"]]

    with st.container(border=True):

        st.markdown(f"**{name} 관련 분석 항목**")

        left, right = st.columns(2)

        left.metric(
            feature + " · 정상 중앙값 대비",
            ratio_text(row["ratio_to_median"]),
        )

        right.metric(
            "해당 특징의 정상 P90 대비",
            f"{observation['p90_ratio']:.2f}배",
        )

        target = row.get("target_hz")
        peak = row.get("actual_peak_hz")

        if target is not None and peak is not None:

            st.write(
                f"목표 주파수 {target:.2f}Hz 부근에서 "
                f"실제 최대점 {peak:.2f}Hz가 "
                "관측되었습니다."
            )

        count = sum(
            raised(mapping[key])
            for key in GROUPS[name]
        )

        st.write(
            f"관련 비교 항목 중 "
            f"{count}/{len(GROUPS[name])}개가 "
            "정상 P90을 초과했습니다."
        )

        st.caption(
            "주요 비교 특징 중 P90 대비 배율이 "
            "가장 큰 항목을 자동 강조한 결과입니다. "
            "결함 분류 점수 또는 확정 진단이 아닙니다."
        )

    return name


def render_fault_evidence_charts(result):

    if result is None:
        return

    physical = result.get("physical")

    with st.container(border=True):

        st.subheader("결함 유형별 물리적 판단 근거")

        if physical is None:

            st.warning(
                "물리적 분석 결과를 사용할 수 없습니다."
            )

            return

        mapping = feature_map(physical)

        st.caption(
            f"{physical['date']} · "
            f"{physical['rpm']} RPM · "
            f"정상 학습 파일 "
            f"{physical['normal_reference_count']}개 기준"
        )

        st.caption(
            "아래 결과는 관측된 결함 관련 특징입니다. "
            "확정적인 결함 분류 결과는 아닙니다."
        )

        recommended = render_main_observation(
            mapping
        )

        render_summary_cards(mapping)

        input_info = result.get("input") or {}

        identity = (
            input_info.get("sha256"),
            physical["date"],
            physical["rpm"],
        )

        if (
            st.session_state.get(
                "final_fault_view_identity"
            ) != identity
        ):

            st.session_state[
                "final_fault_view_identity"
            ] = identity

            st.session_state[
                "final_fault_evidence_group"
            ] = recommended

        selected = st.radio(
            "결함 관련 분석 항목",
            list(GROUPS),
            horizontal=True,
            key="final_fault_evidence_group",
        )

        keys = GROUPS[selected]

        frame = build_chart_frame(
            mapping,
            keys,
        )

        left = st.container()
        right = st.container()

        with left:

            st.markdown(
                "**정상 대비 주파수 및 특징 변화**"
            )

            render_ratio_chart(frame)

        with right:

            st.markdown(
                "**정상 대비 실제 진동 스펙트럼**"
            )

            markers = []

            for key in keys:

                row = mapping[key]

                target = row.get("target_hz")

                if target is not None:

                    markers.append((
                        float(target),
                        FEATURE_LABELS[key]
                        .replace("외륜 ", "")
                        .replace("내륜 ", "")
                        .replace(" 회전 성분", ""),
                    ))

            rotation = float(
                physical["rotation_hz"]
            )

            if selected == "불평형":

                data = physical["fft"]
                limit = max(100, rotation * 4)

            elif selected == "느슨함":

                data = physical["fft"]
                limit = max(200, rotation * 5)

            elif selected == "베어링 외륜":

                data = physical["envelope"]
                limit = rotation * 5.25 * 5 * 1.15

            elif selected == "베어링 내륜":

                data = physical["envelope"]
                limit = rotation * 7.8178 * 2 * 1.25

            else:

                data = physical["envelope"]
                limit = 1000

            limit = int(
                math.ceil(limit / 50) * 50
            )

            chart = spectrum_chart(
                data,
                limit,
                markers,
                peak_rows=[
                    mapping[key]
                    for key in keys
                    if mapping[key].get(
                        "actual_peak_hz"
                    ) is not None
                ],
            )

            st.altair_chart(
                chart,
                width="stretch",
            )

            st.caption(
                "파란색: 정상 평균 · "
                "회색: 정상 P10~P90 · "
                "빨간색: 입력 데이터 · "
                "주황 점선: 후보 주파수"
            )

        render_observation(
            selected,
            mapping,
        )

        render_overlap_warning(mapping)

        with st.expander(
            "실제 주파수 및 정상 기준 상세 비교"
        ):

            st.dataframe(
                frame.drop(
                    columns=["order", "feature"]
                ),
                hide_index=True,
                width="stretch",
            )

        st.caption(
            "정상 P90 초과는 물리적 비교 근거이며 "
            "혼합 AE 이상 판정이나 결함 종류의 "
            "확정 기준이 아닙니다."
        )
