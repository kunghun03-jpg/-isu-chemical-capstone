"""최종 발표용 대시보드의 분석 그래프."""

import numpy as np
import pandas as pd
import altair as alt
import streamlit as st


BLUE = "#2563eb"
RED = "#dc2626"
GRAY = "#94a3b8"
ORANGE = "#d97706"


def chart_style(chart, height=280):

    return (
        chart.properties(height=height)
        .configure_view(stroke=None)
        .configure_axis(
            gridColor="#e2e8f0",
            labelFontSize=11,
            titleFontSize=12,
            labelColor="#475569",
            titleColor="#334155",
            domainColor="#cbd5e1",
        )
        .configure_legend(
            orient="top",
            labelFontSize=11,
            title=None,
        )
    )


def render_ae_chart(result):

    data = result.get("reconstruction")
    mixed = result.get("mixed_ae")

    if data is None or mixed is None:
        st.info("혼합 AE 복원 데이터를 사용할 수 없습니다.")
        return

    frequency = np.asarray(data["frequency"])
    inputs = np.asarray(data["input"])
    restored = np.asarray(data["reconstruction"])
    scores = np.asarray(data["scores"])

    a, b = st.columns(2)

    with a:
        segment = st.selectbox(
            "분석 구간",
            list(range(8)),
            index=int(np.argmax(scores)),
            format_func=lambda x: f"구간 {x + 1}",
            key="final_ae_segment",
        )

    with b:
        limit = st.selectbox(
            "주파수 범위",
            [1000, 500, 5000, 10000],
            format_func=lambda x: f"0–{x:,} Hz",
            key="final_ae_range",
        )

    mask = frequency <= limit

    frame = pd.DataFrame({
        "Frequency": frequency[mask],
        "입력 스펙트럼": inputs[segment][mask],
        "복원 스펙트럼": restored[segment][mask],
    })

    long_frame = frame.melt(
        id_vars="Frequency",
        var_name="구분",
        value_name="Spectrum",
    )

    chart = alt.Chart(long_frame).mark_line(
        strokeWidth=1.5
    ).encode(
        x=alt.X(
            "Frequency:Q",
            title="주파수 (Hz)",
        ),
        y=alt.Y(
            "Spectrum:Q",
            title="정규화 스펙트럼",
            scale=alt.Scale(zero=False),
        ),
        color=alt.Color(
            "구분:N",
            scale=alt.Scale(
                domain=[
                    "입력 스펙트럼",
                    "복원 스펙트럼",
                ],
                range=[RED, BLUE],
            ),
        ),
        tooltip=[
            alt.Tooltip(
                "Frequency:Q",
                title="주파수",
                format=".2f",
            ),
            "구분:N",
            alt.Tooltip(
                "Spectrum:Q",
                format=".5f",
            ),
        ],
    )

    st.altair_chart(
        chart_style(chart),
        width="stretch",
    )

    a, b = st.columns(2)

    a.metric(
        "선택 구간 MSE",
        f"{scores[segment]:.6f}",
    )

    b.metric(
        "파일 평균 MSE",
        f"{mixed['score']:.6f}",
    )

    with st.expander("주파수별 복원오차"):

        error = (
            inputs[segment].astype(np.float64)
            - restored[segment].astype(np.float64)
        ) ** 2

        error_frame = pd.DataFrame({
            "Frequency": frequency[mask],
            "Error": error[mask],
        })

        error_chart = alt.Chart(
            error_frame
        ).mark_line(
            color=ORANGE,
            strokeWidth=1.5,
        ).encode(
            x=alt.X(
                "Frequency:Q",
                title="주파수 (Hz)",
            ),
            y=alt.Y(
                "Error:Q",
                title="제곱 복원오차",
            ),
            tooltip=[
                "Frequency:Q",
                "Error:Q",
            ],
        )

        st.altair_chart(
            chart_style(error_chart, 220),
            width="stretch",
        )

    st.caption(
        "동일 혼합 AE 추론에서 생성된 "
        "Train 기준 정규화 스펙트럼입니다. "
        "파일 판정은 8개 구간 평균 MSE로 결정됩니다."
    )


def spectrum_chart(data, limit, markers=(), peak_rows=()):

    frequency = np.asarray(data["frequency"])
    mask = frequency <= limit

    frame = pd.DataFrame({
        "Frequency": frequency[mask],
        "Input": np.asarray(data["input"])[mask],
        "Normal": np.asarray(data["normal_mean"])[mask],
        "P10": np.asarray(data["normal_p10"])[mask],
        "P90": np.asarray(data["normal_p90"])[mask],
    })

    x = alt.X(
        "Frequency:Q",
        title="주파수 (Hz)",
        scale=alt.Scale(domain=[0, limit]),
    )

    area = alt.Chart(frame).mark_area(
        color=GRAY,
        opacity=0.22,
    ).encode(
        x=x,
        y=alt.Y("P10:Q", title="진폭 (raw units)"),
        y2="P90:Q",
    )

    lines = frame.melt(
        id_vars="Frequency",
        value_vars=["Input", "Normal"],
        var_name="구분",
        value_name="Amplitude",
    )

    lines["구분"] = lines["구분"].map({
        "Input": "입력 데이터",
        "Normal": "정상 평균",
    })

    line = alt.Chart(lines).mark_line(
        strokeWidth=1.5,
    ).encode(
        x=x,
        y=alt.Y(
            "Amplitude:Q",
            title="진폭 (raw units)",
        ),
        color=alt.Color(
            "구분:N",
            scale=alt.Scale(
                domain=["입력 데이터", "정상 평균"],
                range=[RED, BLUE],
            ),
        ),
        tooltip=[
            alt.Tooltip(
                "Frequency:Q",
                format=".2f",
            ),
            "구분:N",
            alt.Tooltip(
                "Amplitude:Q",
                format=".6f",
            ),
        ],
    )

    chart = area + line

    visible = [
        {"Frequency": hz, "Label": label}
        for hz, label in markers
        if 0 <= hz <= limit
    ]

    if visible:

        marker_data = pd.DataFrame(visible)

        rules = alt.Chart(marker_data).mark_rule(
            color=ORANGE,
            strokeDash=[5, 4],
        ).encode(
            x="Frequency:Q",
            tooltip=["Label:N", "Frequency:Q"],
        )

        labels = alt.Chart(marker_data).mark_text(
            color=ORANGE,
            align="left",
            dx=3,
            fontSize=10,
        ).encode(
            x="Frequency:Q",
            y=alt.value(12),
            text="Label:N",
        )

        chart = chart + rules + labels

    # 실제 측정된 최대 진폭 위치 표시
    peak_data = []

    for row in peak_rows:

        frequency = row.get("actual_peak_hz")

        if frequency is None:
            continue

        frequency = float(frequency)

        if not 0 <= frequency <= limit:
            continue

        peak_data.append({
            "Frequency": frequency,
            "Amplitude": float(row["value"]),
            "Feature": row["feature"],
            "Target": float(row["target_hz"]),
            "Median": float(row["normal_median"]),
            "P90": float(row["normal_p90"]),
            "Ratio": row["ratio_to_median"],
        })

    if peak_data:

        peak_frame = pd.DataFrame(peak_data)

        peak_base = alt.Chart(peak_frame)

        points = peak_base.mark_point(
            color=RED,
            filled=True,
            size=85,
            stroke="white",
            strokeWidth=1.5,
        ).encode(
            x=x,
            y=alt.Y(
                "Amplitude:Q",
                title="진폭 (raw units)",
            ),
            tooltip=[
                alt.Tooltip(
                    "Feature:N",
                    title="분석 성분",
                ),
                alt.Tooltip(
                    "Target:Q",
                    title="후보 주파수",
                    format=".2f",
                ),
                alt.Tooltip(
                    "Frequency:Q",
                    title="실제 최대점",
                    format=".2f",
                ),
                alt.Tooltip(
                    "Amplitude:Q",
                    title="입력 진폭",
                    format=".6g",
                ),
                alt.Tooltip(
                    "Median:Q",
                    title="정상 중앙값",
                    format=".6g",
                ),
                alt.Tooltip(
                    "P90:Q",
                    title="정상 P90",
                    format=".6g",
                ),
                alt.Tooltip(
                    "Ratio:Q",
                    title="정상 대비 배율",
                    format=".2f",
                ),
            ],
        )

        peak_labels = peak_base.mark_text(
            color=RED,
            dy=-12,
            fontSize=11,
            fontWeight="bold",
        ).encode(
            x=x,
            y="Amplitude:Q",
            text=alt.Text(
                "Amplitude:Q",
                format=".4g",
            ),
        )

        chart = chart + points + peak_labels

    return chart_style(chart)


def render_physical_chart(result):

    physical = result.get("physical")

    if physical is None:
        st.info("물리적 분석 데이터를 사용할 수 없습니다.")
        return

    rotation = float(physical["rotation_hz"])

    option = st.radio(
        "분석 유형",
        [
            "회전 성분 FFT",
            "외륜 후보",
            "내륜 후보",
            "전동체 관련",
        ],
        horizontal=True,
        key="final_physical_chart_type",
    )

    if option == "회전 성분 FFT":

        markers = [
            (rotation * h, f"{h}X")
            for h in range(1, 4)
        ]

        chart = spectrum_chart(
            physical["fft"],
            200,
            markers,
        )

    elif option == "외륜 후보":

        markers = [
            (
                rotation * 5.25 * h,
                f"H{h} {rotation * 5.25 * h:.1f}Hz",
            )
            for h in range(1, 6)
        ]

        chart = spectrum_chart(
            physical["envelope"],
            1000,
            markers,
        )

    elif option == "내륜 후보":

        markers = [
            (
                rotation * 7.8178 * h,
                f"H{h} {rotation * 7.8178 * h:.1f}Hz",
            )
            for h in range(1, 3)
        ]

        chart = spectrum_chart(
            physical["envelope"],
            1000,
            markers,
        )

    else:

        chart = spectrum_chart(
            physical["envelope"],
            1000,
        )

    st.altair_chart(
        chart,
        width="stretch",
    )

    st.caption(
        f"동일 날짜·RPM의 정상 학습 파일 "
        f"{physical['normal_reference_count']}개와 비교 · "
        "회색 영역: 정상 P10–P90"
    )

    st.caption(
        "외륜·내륜 표시는 실측 기반 후보 주파수이며 "
        "베어링 형상에 기반한 확정 결함 주파수가 아닙니다."
    )
