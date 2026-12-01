"""Time-domain vibration evidence against normal references."""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from vibration.final_fault_charts import (
    feature_map,
    ratio_text,
    build_chart_frame,
    render_ratio_chart,
)


def prepare_waveform(waveform, normal_peak):

    time = np.asarray(
        waveform["time"],
        dtype=float,
    )

    signal = np.asarray(
        waveform["signal"],
        dtype=float,
    )

    if time.ndim != 1 or signal.ndim != 1:
        raise ValueError("시간파형 차원 불일치")

    if len(time) != len(signal) or len(signal) == 0:
        raise ValueError("시간파형 길이 불일치")

    if not (
        np.isfinite(time).all()
        and np.isfinite(signal).all()
    ):
        raise ValueError("유효하지 않은 시간파형")

    if not np.isfinite(normal_peak) or normal_peak < 0:
        raise ValueError("잘못된 정상 기준값")

    # 직류 성분 제거
    ac = signal - np.mean(signal)

    peak_index = int(
        np.argmax(np.abs(ac))
    )

    exceeded = np.abs(ac) > normal_peak

    return {
        "time": time,
        "signal": ac,
        "peak_index": peak_index,
        "peak": float(
            np.abs(ac[peak_index])
        ),
        "exceeded": exceeded,
        "exceeded_count": int(
            exceeded.sum()
        ),
        "exceeded_percent": float(
            exceeded.mean() * 100
        ),
    }


def compress_preserving_peaks(
    time,
    signal,
    max_points=2400,
):

    if len(signal) <= max_points:

        return pd.DataFrame({
            "Time": time,
            "Amplitude": signal,
        })

    block_size = int(
        np.ceil(
            len(signal) / (max_points / 2)
        )
    )

    indices = []

    for start in range(
        0,
        len(signal),
        block_size,
    ):

        end = min(
            start + block_size,
            len(signal),
        )

        block = signal[start:end]

        low = start + int(
            np.argmin(block)
        )

        high = start + int(
            np.argmax(block)
        )

        indices.extend(
            sorted({low, high})
        )

    indices = np.asarray(
        indices,
        dtype=int,
    )

    return pd.DataFrame({
        "Time": time[indices],
        "Amplitude": signal[indices],
    })


def waveform_chart(
    time,
    signal,
    normal_peak,
    highlight=True,
):

    frame = compress_preserving_peaks(
        time,
        signal,
    )

    base = alt.Chart(frame)

    x = alt.X(
        "Time:Q",
        title="시간 (s)",
        scale=alt.Scale(
            domain=[
                float(time[0]),
                float(time[-1]),
            ]
        ),
    )

    line = base.mark_line(
        color="#2563eb",
        strokeWidth=1.2,
    ).encode(
        x=x,
        y=alt.Y(
            "Amplitude:Q",
            title="AC 진폭 (raw units)",
        ),
        tooltip=[
            alt.Tooltip(
                "Time:Q",
                format=".5f",
            ),
            alt.Tooltip(
                "Amplitude:Q",
                format=".6g",
            ),
        ],
    )

    reference = pd.DataFrame({
        "Reference": [
            normal_peak,
            -normal_peak,
        ]
    })

    rules = alt.Chart(
        reference
    ).mark_rule(
        color="#d97706",
        strokeDash=[5, 4],
        strokeWidth=1.5,
    ).encode(
        y="Reference:Q",
        tooltip=[
            alt.Tooltip(
                "Reference:Q",
                title="정상 Peak P90 기준",
                format=".6g",
            ),
        ],
    )

    chart = line + rules

    if highlight:

        changed = frame[
            frame["Amplitude"].abs()
            > normal_peak
        ]

        points = alt.Chart(
            changed
        ).mark_point(
            color="#dc2626",
            filled=True,
            size=18,
            opacity=0.65,
        ).encode(
            x=x,
            y="Amplitude:Q",
            tooltip=[
                alt.Tooltip(
                    "Time:Q",
                    format=".5f",
                ),
                alt.Tooltip(
                    "Amplitude:Q",
                    format=".6g",
                ),
            ],
        )

        chart = chart + points

    return chart.properties(
        height=260
    ).configure_view(
        stroke=None
    ).configure_axis(
        labelFontSize=11,
        titleFontSize=12,
    )


def render_waveform_flow(result):

    waveform = result.get("waveform")
    physical = result.get("physical")

    if waveform is None or physical is None:

        st.info(
            "시간파형 비교 데이터를 사용할 수 없습니다."
        )

        return

    mapping = feature_map(physical)

    peak_row = mapping["peak_ac"]

    normal_peak = float(
        peak_row["normal_p90"]
    )

    prepared = prepare_waveform(
        waveform,
        normal_peak,
    )

    time = prepared["time"]
    signal = prepared["signal"]

    st.markdown(
        "### 시간파형 및 충격 크기 변화"
    )

    # 기존 특징 계산과 파형 계산의
    # 최대 진폭이 동일한지 확인
    comparable = np.isclose(
        prepared["peak"],
        float(peak_row["value"]),
        rtol=1e-5,
        atol=1e-9,
    )

    if not comparable:

        st.info(
            "전체 시간파형과 기존 특징 추출의 "
            "계산 범위 또는 전처리가 다를 수 있습니다. "
            "시간파형은 참고용으로 표시합니다."
        )

    st.markdown("**전체 측정 시간파형**")

    st.altair_chart(
        waveform_chart(
            time,
            signal,
            normal_peak,
            highlight=bool(comparable),
        ),
        width="stretch",
    )

    if comparable:

        st.caption(
            "주황 점선: 정상 파일별 AC Peak의 P90. "
            "빨간 점: 해당 크기를 초과한 표시 표본."
        )

    else:

        st.caption(
            "주황 점선은 기존 특징 추출 기준의 "
            "참고값이며, 전체 파형에 대한 "
            "직접적인 초과 판정은 수행하지 않습니다."
        )

    # 최대 진폭이 관측된 시간 주변 확대
    peak_index = prepared["peak_index"]
    center = float(time[peak_index])

    zoom_mask = (
        (time >= center - 0.1)
        & (time <= center + 0.1)
    )

    if zoom_mask.sum() >= 2:

        st.markdown(
            "**최대 진폭 발생 구간 확대**"
        )

        st.altair_chart(
            waveform_chart(
                time[zoom_mask],
                signal[zoom_mask],
                normal_peak,
                highlight=bool(comparable),
            ),
            width="stretch",
        )

        st.caption(
            f"전체 파형의 최대 진폭 관측 시점: "
            f"{center:.4f}초"
        )

    keys = (
        "rms_ac",
        "peak_ac",
        "envelope_rms_ac",
    )

    st.markdown(
        "**정상 대비 진동 크기 및 충격 관련 특징**"
    )

    render_ratio_chart(
        build_chart_frame(
            mapping,
            keys,
        )
    )

    columns = st.columns(3)

    for col, key, label in zip(
        columns,
        keys,
        (
            "AC RMS",
            "AC Peak",
            "포락 RMS",
        ),
    ):

        with col:

            st.caption(label)

            st.markdown(
                "### "
                + ratio_text(
                    mapping[key]["ratio_to_median"]
                )
            )

    if comparable:

        st.write(
            f"전체 {len(signal):,}개 표본 중 "
            f"{prepared['exceeded_count']:,}개 "
            f"({prepared['exceeded_percent']:.3f}%)가 "
            "정상 파일별 AC Peak P90의 크기를 "
            "초과했습니다."
        )

    st.markdown("**시간파형 변화 해석**")

    if peak_row["above_reference_p90"]:

        st.write(
            "입력 데이터의 최대 진폭이 "
            "정상 AC Peak P90을 초과했습니다. "
            "큰 진동 또는 충격성 이상과 "
            "관련된 특징으로 볼 수 있습니다."
        )

    else:

        st.write(
            "AC Peak에서는 정상 P90 "
            "초과가 관측되지 않았습니다."
        )

    if mapping[
        "envelope_rms_ac"
    ]["above_reference_p90"]:

        st.write(
            "포락 RMS에서도 정상 P90 초과가 "
            "관측되어 충격 관련 진동 크기가 "
            "증가한 것으로 해석할 수 있습니다."
        )

    st.caption(
        "정상 기준선은 정상 파일별 Peak의 "
        "분포에서 계산한 P90입니다. "
        "정상 시간파형 자체나 표본별 P90은 아닙니다. "
        "진폭 증가는 특정 결함의 확정 근거가 아닙니다."
    )
