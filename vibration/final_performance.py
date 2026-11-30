"""최종 발표용 오프라인 모델 성능 비교."""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)

from vibration.four_model_performance_ui import (
    render_four_model_performance,
)


ROOT = (
    Path(__file__).resolve().parents[1]
    / "outputs"
    / "experimental_normal1_training"
)

DATES = ("20260912", "20260916", "20260919")
RPMS = (900, 1200, 1800)

SELECTED = "C_mixed_per_frequency"

METHODS = {
    "A_normal1_per_frequency": "A. Normal1 / 주파수별",
    "B_normal1_global": "B. Normal1 / 전체",
    "C_mixed_per_frequency": "C. 혼합 정상 / 주파수별",
    "D_mixed_global": "D. 혼합 정상 / 전체",
}

NORMALS = {"Normal1", "Normal2"}

CONDITIONS = {
    "Normal1": "정상 Normal1",
    "Normal2": "정상 Normal2",
    "IR": "베어링 내륜",
    "OR": "베어링 외륜",
    "Roller": "베어링 전동체",
    "Looseness0.05": "느슨함 0.05",
    "Looseness0.1": "느슨함 0.1",
    "LoosenessFull": "느슨함 Full",
    "Unbalance_-1": "불평형 1단계",
    "Unbalance_-2": "불평형 2단계",
}


def load_evaluation():

    frames = []

    required = {
        "file", "condition", "rpm",
        "score", "method", "date",
        "threshold", "predicted_anomaly",
        "evaluation_status",
    }

    for date in DATES:

        for rpm in RPMS:

            path = (
                ROOT / date / f"{rpm}rpm"
                / "test_scores.csv"
            )

            frame = pd.read_csv(
                path,
                dtype={"date": str},
            )

            missing = required - set(frame.columns)

            if missing:
                raise ValueError(
                    f"{date}/{rpm}: 필수 열 누락 {missing}"
                )

            frame = frame[
                frame["method"].isin(METHODS)
            ].copy()

            if set(frame["method"]) != set(METHODS):
                raise ValueError("평가 방법 구성 불일치")

            if not frame["date"].eq(date).all():
                raise ValueError("평가 날짜 불일치")

            if not frame["rpm"].eq(rpm).all():
                raise ValueError("평가 RPM 불일치")

            if not frame["evaluation_status"].eq(
                "exploratory_only"
            ).all():
                raise ValueError("평가 정책 불일치")

            if not frame["condition"].isin(
                CONDITIONS
            ).all():
                raise ValueError("지원하지 않는 평가 조건")

            if frame.duplicated(
                ["method", "file"]
            ).any():
                raise ValueError("평가 파일 중복")

            if not np.isfinite(
                frame[["score", "threshold"]]
                .to_numpy(dtype=float)
            ).all():
                raise ValueError("평가 점수 수치 오류")

            if (
                (frame["threshold"] <= 0).any()
                or (frame["score"] < 0).any()
            ):
                raise ValueError("점수 또는 임계값 오류")

            predicted = frame["predicted_anomaly"]

            if not predicted.isin([0, 1]).all():
                raise ValueError("저장 판정값 오류")

            expected = (
                frame["score"] > frame["threshold"]
            ).astype(int)

            if not predicted.eq(expected).all():
                raise ValueError("저장 이상 판정 불일치")

            # A/B/C/D가 동일 파일 및 조건인지 확인
            reference = None

            for method in METHODS:

                subset = frame[
                    frame["method"] == method
                ]

                identities = set(zip(
                    subset["file"],
                    subset["condition"],
                ))

                if reference is None:
                    reference = identities

                elif identities != reference:
                    raise ValueError(
                        "AE 개선 실험 평가 파일 불일치"
                    )

            frame["actual_anomaly"] = (
                ~frame["condition"].isin(NORMALS)
            ).astype(int)

            frame["score_ratio"] = (
                frame["score"] / frame["threshold"]
            )

            frames.append(frame)

    combined = pd.concat(
        frames,
        ignore_index=True,
    )

    if combined.duplicated(
        ["method", "file"]
    ).any():
        raise ValueError("전체 평가 파일 중복")

    return combined


def calculate_metrics(frame):

    y = frame["actual_anomaly"].to_numpy(dtype=int)

    p = frame["predicted_anomaly"].to_numpy(dtype=int)

    scores = frame["score"].to_numpy(dtype=float)

    tp = int(((y == 1) & (p == 1)).sum())
    tn = int(((y == 0) & (p == 0)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum())

    if tp + fn == 0 or tn + fp == 0:
        raise ValueError("정상 또는 이상 평가 데이터 부족")

    recall = tp / (tp + fn)

    fpr = fp / (fp + tn)

    specificity = tn / (tn + fp)

    return {
        "files": len(frame),
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "FPR": fpr,
        "Recall": recall,
        "Specificity": specificity,
        "Balanced_Accuracy": (
            recall + specificity
        ) / 2,
        "AUROC": roc_auc_score(y, scores),
        "AUPRC_AP": average_precision_score(
            y, scores
        ),
        "AUROC_ratio": roc_auc_score(
            y, frame["score_ratio"]
        ),
        "AUPRC_ratio": average_precision_score(
            y, frame["score_ratio"]
        ),
    }


def performance_row(label, frame):

    m = calculate_metrics(frame)

    return {
        "구분": label,
        "평가 파일": m["files"],
        "정상 오탐률 (%)": round(m["FPR"] * 100, 2),
        "이상 탐지율 (%)": round(
            m["Recall"] * 100, 2
        ),
        "균형 정확도 (%)": round(
            m["Balanced_Accuracy"] * 100, 2
        ),
    }


def render_confusion(m):

    frame = pd.DataFrame([
        {
            "실제": "정상",
            "판정": "정상",
            "파일 수": m["TN"],
            "결과": "TN",
            "정확": "정분류",
        },
        {
            "실제": "정상",
            "판정": "이상",
            "파일 수": m["FP"],
            "결과": "FP",
            "정확": "오분류",
        },
        {
            "실제": "이상",
            "판정": "정상",
            "파일 수": m["FN"],
            "결과": "FN",
            "정확": "오분류",
        },
        {
            "실제": "이상",
            "판정": "이상",
            "파일 수": m["TP"],
            "결과": "TP",
            "정확": "정분류",
        },
    ])

    base = alt.Chart(frame).encode(
        x=alt.X(
            "판정:N",
            sort=["정상", "이상"],
            title="AI 판정",
        ),
        y=alt.Y(
            "실제:N",
            sort=["정상", "이상"],
            title="실제 조건",
        ),
    )

    heatmap = base.mark_rect(
        cornerRadius=5,
    ).encode(
        color=alt.Color(
            "정확:N",
            scale=alt.Scale(
                domain=["정분류", "오분류"],
                range=["#dbeafe", "#fee2e2"],
            ),
            legend=None,
        ),
        tooltip=[
            "결과:N",
            "실제:N",
            "판정:N",
            "파일 수:Q",
        ],
    )

    text = base.mark_text(
        fontSize=25,
        fontWeight="bold",
        color="#172033",
    ).encode(
        text="파일 수:Q"
    )

    st.altair_chart(
        (heatmap + text)
        .properties(height=260)
        .configure_view(stroke=None),
        width="stretch",
    )


def render_condition_performance(frame):

    rows = []

    for condition, label in CONDITIONS.items():

        selected = frame[
            frame["condition"] == condition
        ]

        if selected.empty:
            continue

        normal = condition in NORMALS

        detected = int(
            selected["predicted_anomaly"].sum()
        )

        rows.append({
            "측정 조건": label,
            "평가 파일": len(selected),
            "이상 판정 수": detected,
            "평가 지표": (
                "오탐률" if normal else "탐지율"
            ),
            "비율 (%)": round(
                detected / len(selected) * 100, 2
            ),
        })

    table = pd.DataFrame(rows)

    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
    )

    faults = table[
        table["평가 지표"] == "탐지율"
    ]

    chart = alt.Chart(faults).mark_bar(
        color="#2563eb",
        cornerRadiusEnd=4,
    ).encode(
        y=alt.Y(
            "측정 조건:N",
            sort="-x",
            title=None,
        ),
        x=alt.X(
            "비율 (%):Q",
            scale=alt.Scale(domain=[0, 100]),
            title="이상 탐지율 (%)",
        ),
        tooltip=[
            "측정 조건:N",
            "평가 파일:Q",
            "이상 판정 수:Q",
            "비율 (%):Q",
        ],
    ).properties(height=290)

    st.altair_chart(
        chart,
        width="stretch",
    )

    st.caption(
        "결함별 탐지율은 해당 결함 데이터를 "
        "이상으로 판정한 비율입니다. "
        "결함 종류 분류 정확도가 아닙니다."
    )


def render_final_performance():

    st.subheader("이상 탐지 모델 성능 비교")

    st.caption(
        "정상 데이터 학습 기반 모델 · "
        "저장된 오프라인 평가 결과"
    )

    try:

        data = load_evaluation()

        selected = data[
            data["method"] == SELECTED
        ].copy()

        m = calculate_metrics(selected)

    except Exception as error:

        st.error(
            f"혼합 AE 성능 자료 확인 실패: {error}"
        )

        with st.expander("기존 4개 모델 비교"):
            render_four_model_performance()

        return

    with st.container(border=True):

        st.markdown("### 01. 혼합 AE 종합 성능")

        st.caption(
            "Normal1·2 혼합 학습 · 주파수별 정규화 · "
            "Normal Validation Q95"
        )

        cols = st.columns(4)

        cols[0].metric(
            "전체 평가 파일",
            f"{m['files']:,}개",
        )

        cols[1].metric(
            "정상 파일",
            f"{m['TN'] + m['FP']:,}개",
        )

        cols[2].metric(
            "결함 파일",
            f"{m['TP'] + m['FN']:,}개",
        )

        cols[3].metric(
            "측정 조건",
            "9개",
        )

        cols = st.columns(5)

        cols[0].metric(
            "정상 오탐률",
            f"{m['FPR'] * 100:.2f}%",
        )

        cols[1].metric(
            "이상 탐지율",
            f"{m['Recall'] * 100:.2f}%",
        )

        cols[2].metric(
            "균형 정확도",
            f"{m['Balanced_Accuracy'] * 100:.2f}%",
        )

        cols[3].metric(
            "AUROC",
            f"{m['AUROC']:.4f}",
        )

        cols[4].metric(
            "AUPRC (AP)",
            f"{m['AUPRC_AP']:.4f}",
        )

        st.caption(
            "AUROC 및 AP는 전체 파일의 "
            "저장 원시 복원오차를 합쳐 계산한 값입니다."
        )

        with st.expander("평가 점수 기준 상세"):

            st.write(
                f"임계값 대비 비율 기준 AUROC: "
                f"{m['AUROC_ratio']:.6f}"
            )

            st.write(
                f"임계값 대비 비율 기준 AP: "
                f"{m['AUPRC_ratio']:.6f}"
            )

            st.caption(
                "날짜·RPM별 모델과 임계값이 다르므로 "
                "원시 점수 및 임계값 대비 비율의 "
                "순위 평가 결과를 구분합니다. "
                "실제 판정 정책은 변경하지 않습니다."
            )

        st.warning(
            "날짜 기준 탐색적 평가 결과입니다. "
            "물리적 Run 독립성이 확인되지 않았고 "
            "기존 시험 데이터가 개발에 활용되었습니다. "
            "독립 최종 검증 및 산업 현장 성능이 아닙니다."
        )

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            st.markdown("### 02. 혼동행렬")

            render_confusion(m)

            st.caption(
                f"TN {m['TN']:,} · FP {m['FP']:,} · "
                f"FN {m['FN']:,} · TP {m['TP']:,}"
            )

    with right:

        with st.container(border=True):

            st.markdown("### 03. RPM별 성능")

            rows = [
                performance_row(
                    f"{rpm} RPM",
                    selected[selected["rpm"] == rpm],
                )
                for rpm in RPMS
            ]

            frame = pd.DataFrame(rows)

            st.dataframe(
                frame,
                hide_index=True,
                width="stretch",
            )

            st.bar_chart(
                frame.set_index("구분")[
                    [
                        "정상 오탐률 (%)",
                        "이상 탐지율 (%)",
                    ]
                ],
                stack=False,
            )

    with st.container(border=True):

        st.markdown("### 04. 결함 종류별 탐지 성능")

        rpm_filter = st.selectbox(
            "평가 RPM",
            ["전체", *RPMS],
            format_func=lambda value: (
                "전체 RPM"
                if value == "전체"
                else f"{value} RPM"
            ),
            key="final_performance_rpm",
        )

        subset = (
            selected
            if rpm_filter == "전체"
            else selected[selected["rpm"] == rpm_filter]
        )

        render_condition_performance(subset)

    with st.container(border=True):

        st.markdown("### 05. AE 학습 방식 개선 실험")

        st.caption(
            "동일 평가 파일 기준 · "
            "정상 학습 구성과 정규화 방식 비교"
        )

        frame = pd.DataFrame([
            performance_row(
                label,
                data[data["method"] == method],
            )
            for method, label in METHODS.items()
        ])

        st.dataframe(
            frame,
            hide_index=True,
            width="stretch",
        )

        st.bar_chart(
            frame.set_index("구분")[
                [
                    "정상 오탐률 (%)",
                    "이상 탐지율 (%)",
                ]
            ],
            stack=False,
        )

        st.info(
            "최종 개발 후보는 C 방식입니다. "
            "D 방식보다 결함 탐지율을 우선 고려한 "
            "탐색적 모델 선정 결과이며, "
            "모든 지표에서 가장 우수하다는 뜻은 아닙니다."
        )

    with st.expander(
        "06. 기존 AE · OCSVM · IF · DAE 성능 비교"
    ):

        st.caption(
            "아래 기존 모델 평가는 1,484개 파일 기준이며 "
            "위 혼합 AE 평가와 대상 파일 구성이 다릅니다. "
            "직접적인 동일 조건 성능 비교가 아닙니다."
        )

        render_four_model_performance()
