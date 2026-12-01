"""회전체 진동 이상 감지 시스템 - 최종 발표용 웹."""

import hashlib

import pandas as pd
import streamlit as st

from vibration.dashboard_v2 import configuration
from vibration.final_analysis import analyze_final
from vibration.final_navigation import render_navigation
from vibration.final_maintenance import render_maintenance_advice
from vibration.final_information import (
    render_model_information,
    render_user_guide,
)
from vibration.final_signal_details import render_signal_details
from vibration.class_comparison_ui import render_class_comparison
from vibration.final_history import (
    save_final_result,
    render_final_history,
)
from vibration.final_performance import render_final_performance
from vibration.final_explanation import render_explanation
from vibration.final_charts import (
    render_ae_chart,
    render_physical_chart,
)
from vibration.web_inference import (
    preview_mat,
    MAX_UPLOAD_BYTES,
)
from vibration.mixed_ae_inference import (
    SUPPORTED_DATES,
    SUPPORTED_RPMS,
)


st.set_page_config(
    page_title="회전체 진동 이상 감지 시스템",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)


CSS = """
<style>

.stApp {
    background-color: #f4f7fb;
    color: #172033;
}

.block-container {
    max-width: 1600px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg, #19283b, #101e30
    );
    border-right: 1px solid #26384e;
}

[data-testid="stSidebarContent"] {
    padding-top: 2.5rem;
}

[data-testid="stSidebar"] label {
    color: #e2e8f0 !important;
}

[data-testid="stSidebar"] p {
    color: #e2e8f0 !important;
}

[data-testid="stSidebar"] [role="radiogroup"] {
    gap: 12px;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
    padding: 14px 12px;
    border-radius: 9px;
    min-height: 52px;
    font-weight: 650;
    cursor: pointer;
}

[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: #263d59;
}

[data-testid="stSidebar"] [role="radiogroup"]
label:has(input:checked) {
    background: #205da7;
    border: 1px solid #397ac3;
}

.sidebar-brand {
    color: #ffffff;
    font-size: 19px;
    font-weight: 800;
    line-height: 1.5;
    margin-bottom: 32px;
}

.sidebar-brand-icon {
    color: #3294ff;
    font-size: 34px;
    margin-bottom: 10px;
}

.sidebar-footer {
    color: #94a3b8;
    font-size: 11px;
    margin-top: 45px;
    letter-spacing: 1px;
}

.dashboard-header {
    background: linear-gradient(
        110deg, #102b50, #245b9e
    );
    border-radius: 15px;
    padding: 28px 32px;
    margin-bottom: 20px;
    color: white;
}

.dashboard-header h1 {
    color: white;
    font-size: 29px;
    font-weight: 800;
    margin: 0 0 8px 0;
}

.dashboard-header p {
    color: #dbeafe;
    font-size: 14px;
    margin: 0;
}

.section-title {
    font-size: 19px;
    font-weight: 750;
    color: #16365d;
    margin: 4px 0 16px 0;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    background: #ffffff;
    border-color: #dce5ef;
    border-radius: 14px;
}

[data-testid="stMetric"] {
    background: #f5f8fc;
    border: 1px solid #e0e8f2;
    border-radius: 10px;
    padding: 14px;
}

[data-testid="stMetricValue"] {
    font-size: 26px;
    font-weight: 750;
    color: #173b68;
}

[data-testid="stMetricLabel"] {
    font-size: 13px;
    color: #52657d;
}

.stButton > button[kind="primary"] {
    background: #2563a6;
    color: white;
    border: none;
    border-radius: 8px;
    min-height: 46px;
    font-weight: 700;
}

.stButton > button[kind="primary"]:hover {
    background: #194b87;
    color: white;
}

.status-normal {
    background: #ecfdf5;
    color: #047857;
    border: 1px solid #a7f3d0;
    border-radius: 10px;
    padding: 17px;
    font-size: 23px;
    font-weight: 750;
}

.status-abnormal {
    background: #fef2f2;
    color: #b91c1c;
    border: 1px solid #fecaca;
    border-radius: 10px;
    padding: 17px;
    font-size: 23px;
    font-weight: 750;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 24px;
}

.stTabs [data-baseweb="tab"] {
    font-size: 16px;
    font-weight: 650;
    padding: 10px 15px;
}

footer {
    visibility: hidden;
}

</style>
"""

st.markdown(CSS, unsafe_allow_html=True)


RESULT_KEY = "final_result"
IDENTITY_KEY = "final_identity"
CONFIRM_KEY = "final_measurement_confirmed"


def section(title):

    st.markdown(
        f'<div class="section-title">{title}</div>',
        unsafe_allow_html=True,
    )


def header():

    st.markdown(
        """
        <div class="dashboard-header">
            <h1>회전체 진동 이상 감지 시스템</h1>
            <p>
                AI 기반 진동 이상 탐지 및
                물리적 주파수 분석 대시보드
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def reset_result():

    for key in (
        RESULT_KEY,
        IDENTITY_KEY,
        "final_analysis_error",
        "final_ae_segment",
        "final_ae_range",
        "final_physical_chart_type",
    ):
        st.session_state.pop(key, None)

    st.session_state[CONFIRM_KEY] = False


def input_panel():

    with st.container(border=True):

        section("01. 분석 데이터 입력")

        uploaded = st.file_uploader(
            "MAT 진동 데이터",
            type=["mat"],
            key="final_upload",
            on_change=reset_result,
        )

        a, b = st.columns(2)

        with a:
            date = st.selectbox(
                "측정 날짜",
                ("",) + SUPPORTED_DATES,
                format_func=lambda v: (
                    "날짜 선택"
                    if not v
                    else f"{v[:4]}-{v[4:6]}-{v[6:]}"
                ),
                key="final_date",
                on_change=reset_result,
            )

        with b:
            rpm = st.selectbox(
                "회전 속도",
                SUPPORTED_RPMS,
                index=1,
                format_func=lambda v: f"{v} RPM",
                key="final_rpm",
                on_change=reset_result,
            )

        raw = (
            uploaded.getvalue()
            if uploaded is not None
            else None
        )

        identity = (
            hashlib.sha256(raw).hexdigest()
            if raw else None,
            date,
            rpm,
        )

        saved = st.session_state.get(RESULT_KEY)

        if saved is not None:
            previous = (
                saved["input"]["sha256"],
                saved["input"]["date"],
                saved["input"]["rpm"],
            )

            if previous != identity:
                st.session_state.pop(RESULT_KEY, None)

        preview = None

        if raw is not None:

            try:
                if len(raw) > MAX_UPLOAD_BYTES:
                    raise ValueError("파일 크기 제한 초과")

                preview = preview_mat(raw)

                st.success("MAT 데이터 검증 완료")

                st.caption(
                    f"파일: {uploaded.name}"
                )

                st.caption(
                    f"CH3 · {preview['samples']:,} samples · "
                    f"{preview['fs']:,} Hz · "
                    f"{preview['duration']:.2f}초"
                )

            except Exception as error:

                st.session_state.pop(RESULT_KEY, None)
                st.error(f"입력 오류: {error}")

        confirmed = st.checkbox(
            "실제 측정 날짜와 RPM이 일치합니다.",
            key=CONFIRM_KEY,
            disabled=preview is None or not date,
        )

        if not confirmed:
            st.session_state.pop(RESULT_KEY, None)
            st.session_state.pop(
                "final_analysis_error", None
            )

        ready = bool(
            preview is not None
            and date
            and confirmed
        )

        if ready:
            st.caption("분석 준비 완료")

        elif preview is not None and not date:
            st.caption("측정 날짜를 선택하세요.")

        elif preview is not None and not confirmed:
            st.caption("측정 조건 확인란을 선택하세요.")

        run = st.button(
            "통합 분석 시작",
            type="primary",
            width="stretch",
            disabled=not ready,
            key="final_run",
        )

        if run:

            st.session_state.pop(RESULT_KEY, None)
            st.session_state.pop(
                "final_analysis_error", None
            )

            for key in (
                "final_ae_segment",
                "final_ae_range",
                "final_physical_chart_type",
            ):
                st.session_state.pop(key, None)

            print(
                f"[FINAL] 분석 시작: "
                f"{uploaded.name}, {date}, {rpm} RPM",
                flush=True,
            )

            try:

                with st.spinner(
                    "AI 모델 및 진동 주파수 분석 중..."
                ):

                    result = analyze_final(
                        raw,
                        date,
                        rpm,
                        uploaded.name,
                        configuration(),
                        measurement_confirmed=True,
                    )

                    st.session_state[RESULT_KEY] = result

                    try:
                        if save_final_result(result):
                            st.success("분석 이력 저장 완료")

                    except Exception as history_error:
                        st.warning(
                            f"분석은 완료했으나 이력 저장 실패: "
                            f"{history_error}"
                        )
                    st.session_state[IDENTITY_KEY] = identity

                    print(
                        f"[FINAL] 분석 종료: "
                        f"{result['status']}",
                        flush=True,
                    )

            except Exception as error:

                message = (
                    f"{type(error).__name__}: {error}"
                )

                st.session_state[
                    "final_analysis_error"
                ] = message

                print(
                    f"[FINAL] 분석 실패: {message}",
                    flush=True,
                )

        if st.session_state.get(
            "final_analysis_error"
        ):
            st.error(
                "통합 분석 실패: "
                + st.session_state[
                    "final_analysis_error"
                ]
            )

        st.caption(
            "원본 MAT 파일은 디스크에 저장하지 않습니다."
        )

    return st.session_state.get(RESULT_KEY)


def render_summary(result):

    with st.container(border=True):

        section("02. AI 이상 탐지 결과")

        if result is None:

            st.info(
                "MAT 파일과 측정 조건을 선택한 후 "
                "통합 분석을 시작하세요."
            )

            return

        mixed = result.get("mixed_ae")

        labels = {
            "complete": "분석 완료",
            "partial": "부분 완료",
            "failed": "분석 실패",
        }

        a, b, c = st.columns(3)

        a.metric(
            "회전 속도",
            f"{result['input']['rpm']} RPM",
        )

        b.metric(
            "분석 상태",
            labels.get(result["status"], "확인 필요"),
        )

        c.metric(
            "측정 시간",
            f"{result['input']['duration']:.2f}초",
        )

        if mixed is None:

            st.warning("혼합 AE 판정을 사용할 수 없습니다.")

        else:

            abnormal = mixed["predicted_anomaly"]

            css_class = (
                "status-abnormal"
                if abnormal
                else "status-normal"
            )

            decision = (
                "Abnormal · 이상 징후"
                if abnormal
                else "Normal · 정상"
            )

            st.markdown(
                f'<div class="{css_class}">{decision}</div>',
                unsafe_allow_html=True,
            )

            a, b, c = st.columns(3)

            a.metric(
                "혼합 AE 이상 점수",
                f"{mixed['score']:.6f}",
            )

            b.metric(
                "정상 Q95 임계값",
                f"{mixed['threshold']:.6f}",
            )

            c.metric(
                "임계값 대비",
                f"{mixed['score_ratio']:.2f}배",
            )

        st.caption(
            "혼합 AE 실험 판정 · 독립 Run 및 "
            "현장 적용 성능 검증 전"
        )

        baseline = result.get("baseline_ae")

        if baseline is not None:

            item = baseline["models"]["autoencoder"]

            baseline_label = (
                "Abnormal"
                if item["predicted_anomaly"]
                else "Normal"
            )

            st.caption(
                f"기존 기준 AE: {baseline_label} "
                "· RF 적용 여부 판단에 사용"
            )

            if (
                mixed is not None
                and bool(item["predicted_anomaly"])
                != bool(mixed["predicted_anomaly"])
            ):

                st.warning(
                    "기존 AE와 혼합 AE의 판정이 다릅니다."
                )

        if result.get("errors"):

            with st.expander("분석 오류 및 제한 사항"):

                for key, error in result["errors"].items():
                    st.write(f"{key}: {error}")


def render_rf(result):

    with st.container(border=True):

        section("03. RF 결함 유형 참고 분석")

        if result is None:

            st.info("통합 분석 후 결과가 표시됩니다.")
            return

        report = result.get("rf")

        if report is None:

            st.warning("RF 결과를 사용할 수 없습니다.")
            return

        engine = report.get("engine")

        st.markdown(
            "**후보 판정:** " + report["candidate"]
        )

        if engine is not None:

            raw_prediction = engine["raw_prediction"]

            st.caption(
                f"RF 원시 최상위 클래스: {raw_prediction}"
            )

            labels = {
                "Bearing": "베어링",
                "Looseness": "느슨함",
                "Unbalance": "불평형",
                "Normal": "정상",
            }

            scores = engine.get(
                "scores_uncalibrated", {}
            )

            for name, score in sorted(
                scores.items(),
                key=lambda item: item[1],
                reverse=True,
            ):

                st.progress(
                    float(score),
                    text=(
                        f"{labels.get(name, name)}"
                        f" · {score * 100:.1f}%"
                    ),
                )

            st.caption(
                "RF 분류 점수이며 실제 결함 확률이나 "
                "진단 신뢰도가 아닙니다."
            )

        if report.get("reasons"):

            with st.expander("후보 판정 및 보류 근거"):

                for reason in report["reasons"]:
                    st.write(reason)


def format_ratio(value):

    if value is None:
        return "—"

    return f"{float(value):.2f}배"


def render_physical_summary(result):

    with st.container(border=True):

        section("04. 물리적 결함 분석 근거")

        physical = result.get("physical")

        if physical is None:

            st.warning("물리적 분석 결과를 사용할 수 없습니다.")
            return

        comparisons = physical["comparisons"]

        rows = (
            list(comparisons.values())
            if isinstance(comparisons, dict)
            else comparisons
        )

        st.caption(
            f"동일 날짜·RPM 정상 학습 파일 "
            f"{physical['normal_reference_count']}개 기준"
        )

        table = []

        for row in rows:

            table.append({
                "분석 항목": row.get("feature", ""),
                "후보 주파수 (Hz)": row.get("target_hz"),
                "실제 최대점 (Hz)": row.get("actual_peak_hz"),
                "입력 측정값": row.get("value"),
                "정상 중앙값": row.get("normal_median"),
                "정상 P90": row.get("normal_p90"),
                "정상 대비": format_ratio(
                    row.get("ratio_to_median")
                ),
                "P90 초과": (
                    "초과"
                    if row.get("above_reference_p90")
                    else "미초과"
                ),
            })

        exceeded = [
            row for row in rows
            if row.get("above_reference_p90")
        ]

        ratios = [
            row for row in rows
            if row.get("ratio_to_median") is not None
        ]

        ratios.sort(
            key=lambda row: row["ratio_to_median"],
            reverse=True,
        )

        if ratios:

            columns = st.columns(min(6, len(ratios)))

            for column, row in zip(columns, ratios[:6]):

                column.metric(
                    str(row.get("feature", "")),
                    format_ratio(row["ratio_to_median"]),
                )

        st.write(
            f"정상 P90 초과 항목: "
            f"**{len(exceeded)} / {len(rows)}개**"
        )

        with st.expander("물리적 특징 상세 비교"):

            st.dataframe(
                pd.DataFrame(table),
                hide_index=True,
                width="stretch",
            )

        st.caption(
            "P90은 정상 학습 데이터의 기술통계이며 "
            "검증된 결함 판정 임계값이 아닙니다. "
            "물리적 분석은 AE 판정을 변경하지 않습니다."
        )


from vibration.final_fault_charts import render_fault_evidence_charts
from vibration.final_pattern_flow import render_pattern_flow


def analysis_page():

    left, right = st.columns([1, 2.3], gap="large")

    with left:

        result = input_panel()

    with right:

        render_summary(result)
        render_rf(result)

    if result is None:
        return

    render_pattern_flow(result)

    render_maintenance_advice(result)

    with st.expander("결함 유형별 상세 그래프 비교"):

        render_fault_evidence_charts(result)

    with st.expander("AI 판정 및 전체 물리적 근거 상세"):

        render_explanation(result)

    render_signal_details(result)


def sidebar_navigation():

    return render_navigation()


def main():

    # 다른 메뉴로 이동할 때 입력 위젯 상태 보존
    for key in (
        "final_date",
        "final_rpm",
        CONFIRM_KEY,
        "final_ae_segment",
        "final_ae_range",
        "final_physical_chart_type",
    ):
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]

    page = sidebar_navigation()

    header()

    if page == "분석하기":

        analysis_page()

    elif page == "Class별 신호 비교":

        render_class_comparison()

    elif page == "모델 성능 비교":

        render_final_performance()

    elif page == "분석 이력":

        render_final_history()

    elif page == "모델 정보":

        render_model_information()

    elif page == "사용 가이드":

        render_user_guide()

    st.divider()

    st.caption(
        "회전체 진동 이상 감지 시스템 | "
        "캡스톤 디자인 · 실험용 분석 대시보드"
    )


if __name__ == "__main__":

    main()
