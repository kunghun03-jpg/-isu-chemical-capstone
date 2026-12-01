"""Exploratory fault feature distribution comparison."""

from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from vibration.final_fault_charts import (
    FEATURE_LABELS,
    feature_map,
)


DEFAULT_CSV = (
    Path.home()
    / "fault-classification-v1"
    / "features"
    / "approved_features.csv"
)


CLASS_LABELS = {
    "Normal": "정상",
    "Unbalance": "불평형",
    "Looseness": "느슨함",
    "OR": "외륜",
    "IR": "내륜",
    "Roller": "전동체",
}


CLASS_ORDER = list(CLASS_LABELS.values())


@st.cache_data(show_spinner=False)
def load_features(path, modified_ns):

    df = pd.read_csv(
        path,
        dtype={
            "sha256": str,
            "date": str,
            "label": str,
        },
    )

    required = {
        "date",
        "rpm",
        "label",
        "sha256",
        *FEATURE_LABELS,
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"특징 데이터 열 누락: {missing}"
        )

    if not set(df["label"]).issubset(
        CLASS_LABELS
    ):
        raise ValueError(
            "지원하지 않는 결함 분류가 포함되어 있습니다."
        )

    if not df["sha256"].str.fullmatch(
        r"[0-9a-fA-F]{64}"
    ).fillna(False).all():

        raise ValueError(
            "유효하지 않은 파일 해시"
        )

    df["sha256"] = (
        df["sha256"].str.lower()
    )

    if df["sha256"].duplicated().any():

        raise ValueError(
            "비교 데이터에 중복 파일이 있습니다."
        )

    values = df[
        list(FEATURE_LABELS)
    ].to_numpy(dtype=float)

    if not np.isfinite(values).all():

        raise ValueError(
            "유효하지 않은 물리적 특징값"
        )

    if (values < 0).any():

        raise ValueError(
            "음수 물리적 특징값"
        )

    return df


def select_comparison_data(
    df,
    date,
    rpm,
    input_sha256,
):

    if not isinstance(input_sha256, str):

        raise ValueError(
            "입력 파일 해시가 없습니다."
        )

    if (
        len(input_sha256) != 64
        or any(
            ch not in "0123456789abcdefABCDEF"
            for ch in input_sha256
        )
    ):

        raise ValueError(
            "입력 파일 해시 형식 오류"
        )

    selected = df[
        (df["date"].astype(str) == str(date))
        & (df["rpm"] == int(rpm))
    ].copy()

    before = len(selected)

    selected = selected[
        selected["sha256"]
        != input_sha256.lower()
    ].copy()

    excluded = before - len(selected)

    return selected, excluded


def prioritize_features(mapping):

    ranked = []

    for key, row in mapping.items():

        p90 = float(
            row["normal_p90"]
        )

        value = float(row["value"])

        if (
            bool(row["above_reference_p90"])
            and p90 > 1e-12
        ):

            ranked.append((
                key,
                value / p90,
            ))

    ranked.sort(
        key=lambda item: item[1],
        reverse=True,
    )

    return [
        key for key, _ in ranked
    ]


def build_distribution(
    df,
    feature,
    input_value,
    normal_median,
    normal_p90,
):

    if normal_median <= 1e-12:

        raise ValueError(
            "정상 중앙값이 너무 작아 "
            "배율을 계산할 수 없습니다."
        )

    records = []

    for label, display in CLASS_LABELS.items():

        values = df.loc[
            df["label"] == label,
            feature,
        ].to_numpy(dtype=float)

        if len(values) == 0:
            continue

        ratios = values / normal_median

        q10, q25, q50, q75, q90 = (
            np.quantile(
                ratios,
                [.1, .25, .5, .75, .9],
            )
        )

        input_ratio = (
            input_value / normal_median
        )

        records.append({
            "Class": display,
            "Count": len(values),
            "P10": float(q10),
            "P25": float(q25),
            "Median": float(q50),
            "P75": float(q75),
            "P90": float(q90),
            "ReferenceExceedance": float(
                np.mean(values > normal_p90)
                * 100
            ),
            "InputInsideCentral80": bool(
                q10 <= input_ratio <= q90
            ),
        })

    return pd.DataFrame(records)


def distribution_chart(
    stats,
    input_ratio,
    reference_ratio,
):

    base = alt.Chart(stats)

    y = alt.Y(
        "Class:N",
        sort=CLASS_ORDER,
        title=None,
        axis=alt.Axis(
            labelOverlap=False,
            labelPadding=10,
        ),
    )

    # 모든 결함 유형에 동일한 축 적용
    scale = alt.Scale(
        type="symlog",
        constant=1,
        zero=True,
    )

    axis = alt.Axis(
        format="~g",
        values=[
            0, 0.1, 1, 10, 100, 1000
        ],
    )

    # P10~P90 분포
    whisker = base.mark_rule(
        color="#64748b",
        strokeWidth=2,
    ).encode(
        x=alt.X(
            "P10:Q",
            scale=scale,
            axis=axis,
            title="정상 중앙값 대비 배율",
        ),
        x2="P90:Q",
        y=y,
    )

    # P25~P75 중앙 50% 범위
    boxes = base.mark_bar(
        color="#94a3b8",
        opacity=0.65,
        size=25,
        stroke="#64748b",
        strokeWidth=1,
    ).encode(
        x=alt.X(
            "P25:Q",
            scale=scale,
        ),
        x2="P75:Q",
        y=y,
        tooltip=[
            alt.Tooltip(
                "Class:N",
                title="결함 유형",
            ),
            alt.Tooltip(
                "Count:Q",
                title="파일 수",
            ),
            alt.Tooltip(
                "P10:Q",
                format=".2f",
            ),
            alt.Tooltip(
                "P25:Q",
                format=".2f",
            ),
            alt.Tooltip(
                "Median:Q",
                format=".2f",
            ),
            alt.Tooltip(
                "P75:Q",
                format=".2f",
            ),
            alt.Tooltip(
                "P90:Q",
                format=".2f",
            ),
        ],
    )

    # 각 결함의 중앙값
    medians = base.mark_tick(
        color="#334155",
        thickness=3,
        size=28,
    ).encode(
        x=alt.X(
            "Median:Q",
            scale=scale,
        ),
        y=y,
    )

    reference = pd.DataFrame({
        "Value": [
            1.0,
            reference_ratio,
            input_ratio,
        ],
        "Type": [
            "정상 학습 중앙값",
            "정상 학습 P90",
            "현재 입력값",
        ],
    })

    rules = alt.Chart(
        reference
    ).mark_rule(
        strokeWidth=2,
        strokeDash=[5, 3],
    ).encode(
        x=alt.X(
            "Value:Q",
            scale=scale,
        ),
        color=alt.Color(
            "Type:N",
            scale=alt.Scale(
                domain=[
                    "정상 학습 중앙값",
                    "정상 학습 P90",
                    "현재 입력값",
                ],
                range=[
                    "#2563eb",
                    "#d97706",
                    "#dc2626",
                ],
            ),
            legend=alt.Legend(
                title=None,
                orient="bottom",
            ),
        ),
        tooltip=[
            "Type:N",
            alt.Tooltip(
                "Value:Q",
                format=".2f",
            ),
        ],
    )

    return (
        whisker
        + boxes
        + medians
        + rules
    ).properties(
        height=alt.Step(46)
    ).configure_view(
        stroke=None
    ).configure_axis(
        labelFontSize=12,
        titleFontSize=12,
    )


def render_distribution_feature(
    selected,
    mapping,
    feature,
):

    row = mapping[feature]

    median = float(
        row["normal_median"]
    )

    p90 = float(
        row["normal_p90"]
    )

    value = float(
        row["value"]
    )

    st.markdown(
        "#### " + FEATURE_LABELS[feature]
    )

    if median <= 1e-12:

        st.info(
            "정상 중앙값이 너무 작아 "
            "배율 비교를 지원하지 않습니다."
        )

        return

    stats = build_distribution(
        selected,
        feature,
        value,
        median,
        p90,
    )

    if stats.empty:

        st.info(
            "비교할 측정 데이터가 없습니다."
        )

        return

    ratio = value / median
    reference_ratio = p90 / median

    a, b, c = st.columns(3)

    a.metric(
        "입력 측정값",
        f"{value:.6g}",
    )

    b.metric(
        "정상 중앙값 대비",
        f"{ratio:.2f}배",
    )

    c.metric(
        "정상 P90",
        f"{p90:.6g}",
    )

    st.altair_chart(
        distribution_chart(
            stats,
            ratio,
            reference_ratio,
        ),
        width="stretch",
    )

    st.caption(
        "상자: P25~P75 · "
        "가로선: P10~P90 · "
        "상자 내부 표시: 중앙값. "
        "빨간 점선은 현재 입력값입니다. "
        "X축은 대칭 로그 척도입니다."
    )

    matched = stats.loc[
        stats["InputInsideCentral80"],
        "Class",
    ].tolist()

    if matched:

        st.write(
            "현재 입력값이 중앙 80% 범위에 "
            "포함되는 측정 데이터 집단: "
            + ", ".join(matched)
        )

    else:

        st.write(
            "현재 입력값은 비교 집단의 "
            "중앙 80% 범위에 포함되지 않습니다."
        )

    normal = stats[
        stats["Class"] == "정상"
    ]

    if not normal.empty:

        normal = normal.iloc[0]

        if ratio > normal["P90"]:

            st.write(
                "현재 측정값은 동일 조건의 "
                "정상 비교 집단 P90보다 높습니다."
            )

        elif ratio < normal["P10"]:

            st.write(
                "현재 측정값은 동일 조건의 "
                "정상 비교 집단 P10보다 낮습니다."
            )

        else:

            st.write(
                "현재 측정값은 정상 비교 집단의 "
                "중앙 80% 범위에 포함됩니다."
            )

    with st.expander(
        "결함별 분포 상세 수치"
    ):

        table = stats.rename(columns={
            "Class": "결함 종류",
            "Count": "파일 수",
            "Median": "중앙값",
            "ReferenceExceedance":
                "정상 학습 P90 초과율 (%)",
            "InputInsideCentral80":
                "입력값 중앙 80% 포함",
        })

        st.dataframe(
            table.round(3),
            hide_index=True,
            width="stretch",
        )


def render_distribution_flow(
    result,
    csv_path=DEFAULT_CSV,
):

    if result is None:
        return

    physical = result.get("physical")
    input_info = result.get("input") or {}

    if physical is None:
        return

    path = Path(csv_path)

    with st.container(border=True):

        st.subheader(
            "결함별 실제 측정 특징 분포 비교"
        )

        if not path.is_file():

            st.info(
                "기존 특징 비교 데이터가 "
                "현재 환경에 없습니다. "
                "기본 이상 분석 기능에는 "
                "영향이 없습니다."
            )

            return

        try:

            df = load_features(
                str(path),
                path.stat().st_mtime_ns,
            )

            selected, excluded = (
                select_comparison_data(
                    df,
                    physical["date"],
                    physical["rpm"],
                    input_info.get("sha256"),
                )
            )

            mapping = feature_map(
                physical
            )

        except Exception as exc:

            st.warning(
                "결함별 특징 분포를 "
                "불러올 수 없습니다."
            )

            st.caption(
                type(exc).__name__
            )

            return

        if selected.empty:

            st.info(
                "동일 날짜·RPM의 비교 데이터가 "
                "존재하지 않습니다."
            )

            return

        st.caption(
            f"{physical['date']} · "
            f"{physical['rpm']} RPM · "
            f"비교 파일 {len(selected):,}개 · "
            f"동일 입력 파일 제외 {excluded}개"
        )

        st.caption(
            "모든 배율은 기존 정상 학습 "
            "중앙값을 분모로 사용합니다. "
            "분포 비교 집단의 P90과 기존 "
            "정상 학습 P90은 서로 다른 값입니다."
        )

        counts = (
            selected["label"]
            .value_counts()
            .to_dict()
        )

        columns = st.columns(3)

        for index, (
            label, display
        ) in enumerate(
            CLASS_LABELS.items()
        ):

            columns[index % 3].caption(
                f"{display}: "
                f"{counts.get(label, 0)}개"
            )

        # P90 대비 증가 정도가 큰
        # 주요 특징 3개 자동 선택
        recommended = [
            key
            for key in prioritize_features(
                mapping
            )
            if float(
                mapping[key]["normal_median"]
            ) > 1e-12
        ][:3]

        if recommended:

            st.markdown(
                "**자동 선택된 주요 변화 특징**"
            )

            for feature in recommended:

                render_distribution_feature(
                    selected,
                    mapping,
                    feature,
                )

                st.divider()

        else:

            st.info(
                "자동 비교할 주요 P90 초과 "
                "특징이 없습니다."
            )

        with st.expander(
            "전체 16개 특징 직접 비교"
        ):

            feature = st.selectbox(
                "비교 특징",
                list(FEATURE_LABELS),
                format_func=lambda key:
                    FEATURE_LABELS[key],
                key="final_distribution_feature",
            )

            render_distribution_feature(
                selected,
                mapping,
                feature,
            )

        st.caption(
            "기존 정상 및 결함 측정 데이터의 "
            "탐색적 분포 비교입니다. "
            "같은 파일은 제외하지만 물리적 Run "
            "독립성은 미확인 상태입니다. "
            "분포의 중복 여부는 결함 확률이나 "
            "자동 분류 결과가 아니며, "
            "AE 이상 판정을 변경하지 않습니다."
        )
