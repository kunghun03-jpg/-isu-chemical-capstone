"""최종 웹의 시간파형 및 혼합 AE 복원오차 상세 분석."""

import numpy as np
import pandas as pd
import altair as alt
import streamlit as st

from vibration.class_comparison_ui import compress_wave


BANDS = (
    ("저주파 · 0–100 Hz", 0, 100),
    ("중주파 · 100–1,000 Hz", 100, 1000),
    ("고주파 · 1,000–10,000 Hz", 1000, 10000),
)


def calculate_band_contributions(data):

    frequency = np.asarray(
        data["frequency"], dtype=np.float64
    )

    original = np.asarray(
        data["input"], dtype=np.float64
    )

    restored = np.asarray(
        data["reconstruction"], dtype=np.float64
    )

    if (
        frequency.shape != (3201,)
        or original.shape != (8, 3201)
        or restored.shape != original.shape
    ):
        raise ValueError("복원 데이터 크기 불일치")

    errors = (original - restored) ** 2

    if not np.isfinite(errors).all():
        raise ValueError("복원오차 수치 오류")

    total = float(errors.sum())

    rows = []

    for i, (label, lower, upper) in enumerate(BANDS):

        if i == len(BANDS) - 1:
            mask = (
                (frequency >= lower)
                & (frequency <= upper)
            )
        else:
            mask = (
                (frequency >= lower)
                & (frequency < upper)
            )

        band_errors = errors[:, mask]
        error_sum = float(band_errors.sum())

        rows.append({
            "주파수 대역": label,
            "대역 평균 MSE": float(
                band_errors.mean()
            ),
            "파일 MSE 기여값": (
                error_sum / errors.size
            ),
            "전체 복원오차 기여율 (%)": (
                error_sum / total * 100
                if total > 0 else 0.0
            ),
        })

    frame = pd.DataFrame(rows)

    if not np.isclose(
        frame["파일 MSE 기여값"].sum(),
        errors.mean(),
        rtol=1e-9,
        atol=1e-12,
    ):
        raise ValueError("대역별 복원오차 합산 불일치")

    return frame


def render_waveform(result):

    waveform = result.get("waveform")

    if waveform is None:
        st.info("원본 진동 파형을 사용할 수 없습니다.")
        return

    time = np.asarray(waveform["time"])
    signal = np.asarray(waveform["signal"])

    time, signal = compress_wave(
        time,
        signal,
        limit=2400,
    )

    frame = pd.DataFrame({
        "시간": time,
        "진폭": signal,
    })

    chart = alt.Chart(frame).mark_line(
        color="#2563eb",
        strokeWidth=1,
    ).encode(
        x=alt.X("시간:Q", title="시간 (초)"),
        y=alt.Y("진폭:Q", title="CH3 진폭 (raw)"),
        tooltip=[
            alt.Tooltip("시간:Q", format=".4f"),
            alt.Tooltip("진폭:Q", format=".5f"),
        ],
    ).properties(height=240).interactive()

    st.altair_chart(chart, width="stretch")

    st.caption(
        "실제 업로드한 CH3 진동 파형입니다. "
        "최소·최대값을 보존하는 표시용 다운샘플링을 적용했습니다."
    )


def render_band_errors(result):

    data = result.get("reconstruction")
    mixed = result.get("mixed_ae")

    if data is None or mixed is None:
        st.info("혼합 AE 복원 데이터가 없습니다.")
        return

    frame = calculate_band_contributions(data)

    if not np.isclose(
        frame["파일 MSE 기여값"].sum(),
        mixed["score"],
        rtol=1e-9,
        atol=1e-12,
    ):
        st.error("실제 AE 점수와 대역별 기여값이 다릅니다.")
        return

    chart = alt.Chart(frame).mark_bar(
        color="#2563eb",
        cornerRadiusEnd=4,
    ).encode(
        y=alt.Y(
            "주파수 대역:N",
            sort=list(frame["주파수 대역"]),
            title=None,
        ),
        x=alt.X(
            "전체 복원오차 기여율 (%):Q",
            scale=alt.Scale(domain=[0, 100]),
            title="전체 복원오차 기여율 (%)",
        ),
        tooltip=[
            "주파수 대역:N",
            alt.Tooltip(
                "전체 복원오차 기여율 (%):Q",
                format=".2f",
            ),
            alt.Tooltip(
                "파일 MSE 기여값:Q",
                format=".6f",
            ),
        ],
    ).properties(height=170)

    st.altair_chart(chart, width="stretch")

    if frame["파일 MSE 기여값"].sum() > 0:

        largest = frame.loc[
            frame["전체 복원오차 기여율 (%)"].idxmax()
        ]

        st.write(
            f"**{largest['주파수 대역']}** 대역이 "
            f"전체 복원오차의 "
            f"{largest['전체 복원오차 기여율 (%)']:.2f}%"
            "를 차지합니다."
        )

    with st.expander("대역별 복원오차 상세 수치"):

        st.dataframe(
            frame.round(6),
            hide_index=True,
            width="stretch",
        )

    st.caption(
        "혼합 AE의 정규화 스펙트럼 복원오차 기준입니다. "
        "대역별 기여값의 합은 실제 파일 MSE와 일치합니다. "
        "기여율만으로 물리적 결함 원인을 확정할 수 없습니다."
    )


def render_segment_scores(result):

    mixed = result.get("mixed_ae")

    if mixed is None:
        st.info("구간별 복원오차 데이터가 없습니다.")
        return

    scores = np.asarray(
        mixed["segment_scores"], dtype=np.float64
    )

    if (
        scores.shape != (8,)
        or not np.isfinite(scores).all()
    ):
        st.error("구간별 이상 점수 오류")
        return

    duration = float(result["input"]["duration"])
    window = duration / len(scores)

    frame = pd.DataFrame({
        "구간": list(range(1, 9)),
        "시작 시간": np.arange(8) * window,
        "종료 시간": np.arange(1, 9) * window,
        "복원오차": scores,
    })

    chart = alt.Chart(frame).mark_bar(
        cornerRadiusEnd=4,
    ).encode(
        x=alt.X("구간:O", title="분석 구간"),
        y=alt.Y("복원오차:Q", title="구간별 MSE"),
        color=alt.condition(
            alt.datum.구간 == int(np.argmax(scores)) + 1,
            alt.value("#ea580c"),
            alt.value("#2563eb"),
        ),
        tooltip=[
            "구간:O",
            alt.Tooltip("시작 시간:Q", format=".2f"),
            alt.Tooltip("종료 시간:Q", format=".2f"),
            alt.Tooltip("복원오차:Q", format=".6f"),
        ],
    ).properties(height=220)

    st.altair_chart(chart, width="stretch")

    index = int(np.argmax(scores))

    st.write(
        f"최대 복원오차 구간: **{index + 1}번** "
        f"({index * window:.2f}~"
        f"{(index + 1) * window:.2f}초)"
    )

    st.caption(
        "각 구간은 0.32초이며, 8개 구간 MSE의 평균이 "
        "파일 이상 점수입니다. 파일 Q95 임계값을 "
        "개별 구간의 이상 판정 기준으로 사용하지 않습니다."
    )


def render_signal_details(result):

    if result is None:
        return

    with st.expander("원본 진동 파형 및 AE 상세 분석"):

        st.markdown("### 원본 CH3 진동 파형")
        render_waveform(result)

        left, right = st.columns(2)

        with left:

            st.markdown("### 주파수 대역별 복원오차")
            render_band_errors(result)

        with right:

            st.markdown("### 8개 구간별 이상 점수")
            render_segment_scores(result)
