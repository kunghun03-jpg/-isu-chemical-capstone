"""저장된 분석 이력의 측정 조건별 시각화."""

import numpy as np
import pandas as pd
import altair as alt
import streamlit as st


DECISIONS = ["Normal", "Abnormal"]
COLORS = ["#16a34a", "#dc2626"]


def prepare_history(records):

    columns = [
        "filename",
        "date",
        "rpm",
        "decision",
        "score",
        "threshold",
        "score_ratio",
        "created_at",
    ]

    if not records:
        return pd.DataFrame(columns=columns)

    frame = pd.DataFrame(records)

    if not set(columns).issubset(frame.columns):
        raise ValueError("분석 이력 필수 항목 누락")

    frame = frame[columns].copy()

    for col in (
        "rpm",
        "score",
        "threshold",
        "score_ratio",
    ):

        frame[col] = pd.to_numeric(
            frame[col], errors="coerce"
        )

    valid = (
        frame["decision"].isin(DECISIONS)
        & frame["rpm"].isin([900, 1200, 1800])
        & np.isfinite(frame["score"])
        & np.isfinite(frame["threshold"])
        & np.isfinite(frame["score_ratio"])
        & (frame["threshold"] > 0)
        & (frame["score"] >= 0)
    )

    if not valid.all():
        raise ValueError("유효하지 않은 분석 이력 발견")

    if not np.allclose(
        frame["score_ratio"],
        frame["score"] / frame["threshold"],
        rtol=1e-8,
        atol=1e-10,
    ):
        raise ValueError("임계값 대비 점수 불일치")

    expected = np.where(
        frame["score"] > frame["threshold"],
        "Abnormal",
        "Normal",
    )

    if not np.array_equal(
        frame["decision"].to_numpy(),
        expected,
    ):
        raise ValueError("저장된 판정 결과 불일치")

    frame["date"] = frame["date"].astype(str)

    frame["record_time"] = pd.to_datetime(
        frame["created_at"],
        utc=True,
        errors="raise",
    )

    frame = frame.sort_values(
        ["record_time", "filename"],
        kind="stable",
    ).reset_index(drop=True)

    return frame


def render_score_history(frame):

    recent = frame.tail(100).copy()

    recent["record"] = np.arange(
        1, len(recent) + 1
    )

    chart = alt.Chart(recent).mark_bar(
        cornerRadiusTopLeft=3,
        cornerRadiusTopRight=3,
    ).encode(
        x=alt.X(
            "record:O",
            title="분석 기록 순서",
        ),
        y=alt.Y(
            "score_ratio:Q",
            title="임계값 대비 이상 점수",
            scale=alt.Scale(zero=True),
        ),
        color=alt.Color(
            "decision:N",
            title="판정",
            scale=alt.Scale(
                domain=DECISIONS,
                range=COLORS,
            ),
        ),
        tooltip=[
            alt.Tooltip(
                "filename:N", title="파일명"
            ),
            alt.Tooltip(
                "date:N", title="측정 날짜"
            ),
            alt.Tooltip(
                "rpm:O", title="RPM"
            ),
            alt.Tooltip(
                "decision:N", title="판정"
            ),
            alt.Tooltip(
                "score:Q",
                title="이상 점수",
                format=".6f",
            ),
            alt.Tooltip(
                "threshold:Q",
                title="임계값",
                format=".6f",
            ),
            alt.Tooltip(
                "score_ratio:Q",
                title="임계값 대비",
                format=".3f",
            ),
        ],
    )

    rule = alt.Chart(
        pd.DataFrame({"threshold": [1.0]})
    ).mark_rule(
        color="#dc2626",
        strokeDash=[6, 4],
        strokeWidth=2,
    ).encode(
        y="threshold:Q"
    )

    st.altair_chart(
        (chart + rule).properties(height=300),
        width="stretch",
    )

    st.caption(
        "점선 1.0은 혼합 AE의 파일 판정 기준입니다. "
        "선택된 기록 중 최근 저장된 최대 100건을 "
        "표시합니다. 기록 순서는 실제 설비의 "
        "연속 운전이나 열화 순서를 의미하지 않습니다."
    )


def render_date_summary(frame):

    grouped = (
        frame.groupby(
            ["date", "decision"]
        ).size()
        .reset_index(name="count")
    )

    chart = alt.Chart(grouped).mark_bar(
        cornerRadiusEnd=3,
    ).encode(
        y=alt.Y(
            "date:N",
            title="측정 날짜",
            sort="ascending",
        ),
        x=alt.X(
            "count:Q",
            title="분석 기록 수",
            axis=alt.Axis(tickMinStep=1),
        ),
        color=alt.Color(
            "decision:N",
            title="판정",
            scale=alt.Scale(
                domain=DECISIONS,
                range=COLORS,
            ),
        ),
        tooltip=[
            "date:N",
            "decision:N",
            "count:Q",
        ],
    ).properties(height=220)

    st.altair_chart(
        chart,
        width="stretch",
    )


def render_history_visualization(records):

    if not records:
        return

    with st.container(border=True):

        st.markdown("### 분석 이력 시각화")

        try:

            frame = prepare_history(records)

        except Exception as error:

            st.warning(
                f"이력 시각화 데이터 확인 필요: {error}"
            )

            return

        a, b = st.columns(2)

        with a:

            date = st.selectbox(
                "시각화 측정 날짜",
                ["전체"] + sorted(
                    frame["date"].unique().tolist()
                ),
                key="history_chart_date",
            )

        with b:

            rpm = st.selectbox(
                "시각화 RPM",
                ["전체", 900, 1200, 1800],
                key="history_chart_rpm",
            )

        selected = frame.copy()

        if date != "전체":

            selected = selected[
                selected["date"] == date
            ]

        if rpm != "전체":

            selected = selected[
                selected["rpm"] == rpm
            ]

        if selected.empty:

            st.info(
                "선택 조건에 해당하는 기록이 없습니다."
            )

            return

        normal = int(
            (selected["decision"] == "Normal").sum()
        )

        abnormal = int(
            (selected["decision"] == "Abnormal").sum()
        )

        a, b, c = st.columns(3)

        a.metric("선택 기록", f"{len(selected)}건")
        b.metric("정상 판정", f"{normal}건")
        c.metric("이상 판정", f"{abnormal}건")

        st.markdown("#### 기록별 이상 점수 비교")

        render_score_history(selected)

        st.markdown("#### 측정 날짜별 판정 현황")

        render_date_summary(selected)

        st.caption(
            "저장된 실험 분석 결과의 비교입니다. "
            "설비 고장률, 열화 속도, 잔여 수명 또는 "
            "독립 성능 평가 결과가 아닙니다."
        )
