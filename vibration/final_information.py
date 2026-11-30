"""최종 웹 모델 정보 및 사용자 가이드."""

import pandas as pd
import streamlit as st


def render_model_information():

    st.subheader("모델 정보")

    st.caption(
        "정상 진동 데이터 학습 기반 "
        "회전체 이상 탐지 시스템"
    )

    with st.container(border=True):

        st.markdown("### 01. 주요 분석 모델")

        a, b, c = st.columns(3)

        a.metric("주요 모델", "1D CNN AE")
        b.metric("학습 방식", "One-class")
        c.metric("판정 기준", "Q95")

        st.write(
            "Normal1과 Normal2의 정상 진동 데이터를 "
            "학습한 혼합 Autoencoder입니다. "
            "정상 진동 스펙트럼을 복원하도록 학습하고 "
            "입력과 복원 스펙트럼의 차이로 "
            "이상 여부를 판단합니다."
        )

        st.caption(
            "결함 데이터는 혼합 AE 학습에 사용하지 않고 "
            "평가에 활용했습니다."
        )

    with st.container(border=True):

        st.markdown("### 02. 입력 데이터 및 분석 조건")

        st.dataframe(
            pd.DataFrame([
                ["입력 형식", "MAT"],
                ["분석 채널", "CH3 · NDE 수평 방향"],
                ["샘플링 주파수", "25,600 Hz"],
                ["샘플 수", "65,536"],
                ["측정 시간", "2.56초"],
                ["분석 구간", "8개 × 8,192 samples"],
                ["구간 길이", "0.32초"],
                ["지원 RPM", "900 / 1200 / 1800"],
                ["AE 분석 대역", "0–10,000 Hz"],
                ["입력 스펙트럼", "구간별 3,201개 주파수 bin"],
            ], columns=["분석 항목", "설정"]),
            hide_index=True,
            width="stretch",
        )

    with st.container(border=True):

        st.markdown("### 03. 데이터 처리 과정")

        steps = [
            (
                "CH3 진동 데이터 추출",
                "MAT 입력 검증 및 수평 방향 가속도 신호 추출",
            ),
            (
                "신호 구간 분할",
                "65,536개 샘플을 8개 구간으로 분할",
            ),
            (
                "FFT 변환",
                "DC 제거 및 Hann Window 적용 후 진폭 계산",
            ),
            (
                "로그 변환",
                "log1p를 적용하여 진폭 범위 조정",
            ),
            (
                "주파수별 정규화",
                "Normal Train의 평균과 표준편차 사용",
            ),
            (
                "Autoencoder 복원",
                "정상 진동 패턴을 기준으로 입력 스펙트럼 복원",
            ),
            (
                "이상 점수 계산",
                "8개 구간의 평균 제곱 복원오차 계산",
            ),
            (
                "정상·이상 판정",
                "저장된 Normal Validation Q95 임계값과 비교",
            ),
        ]

        for i, (title, description) in enumerate(steps, 1):

            st.markdown(f"**{i:02d}. {title}**")
            st.caption(description)

    with st.container(border=True):

        st.markdown("### 04. Autoencoder 구조")

        st.graphviz_chart("""
        digraph AE {
            rankdir=LR;
            graph [bgcolor="transparent", nodesep=0.3];
            node [
                shape=box,
                style="rounded,filled",
                fontname="Sans",
                fillcolor="#e8f1fb",
                color="#94a3b8"
            ];
            Input [label="Input\\n1 x 3201"];
            E1 [label="Conv1D\\n16 channels"];
            E2 [label="Conv1D\\n8 channels"];
            Latent [label="Latent\\n4 channels",
                    fillcolor="#bfdbfe"];
            D1 [label="ConvTranspose1D\\n8 channels"];
            D2 [label="ConvTranspose1D\\n16 channels"];
            Output [label="Reconstruction\\n1 x 3201"];

            Input -> E1 -> E2 -> Latent;
            Latent -> D1 -> D2 -> Output;
        }
        """)

        st.caption(
            "1D Convolutional Encoder와 Decoder의 "
            "채널 구성 개념도입니다."
        )

    with st.container(border=True):

        st.markdown("### 05. 정상·이상 판정 원리")

        st.latex(
            r"MSE = \frac{1}{N}"
            r"\sum_{i=1}^{N}(x_i-\hat{x}_i)^2"
        )

        st.write(
            "입력 스펙트럼과 복원 스펙트럼의 "
            "차이를 제곱하여 평균한 값입니다."
        )

        st.latex(
            r"S_{file}=\frac{1}{8}"
            r"\sum_{j=1}^{8}MSE_j"
        )

        st.write(
            "8개 구간의 MSE 평균을 "
            "파일 단위 이상 점수로 사용합니다."
        )

        left, right = st.columns(2)

        with left:

            st.success("Normal · 이상 점수 ≤ Q95")

        with right:

            st.error("Abnormal · 이상 점수 > Q95")

        st.caption(
            "Q95는 정상 Validation 데이터로 설정한 "
            "저장 임계값입니다. 업로드 파일에 따라 "
            "임계값을 다시 조정하지 않습니다."
        )

    with st.container(border=True):

        st.markdown("### 06. 보조 분석 기능")

        st.dataframe(
            pd.DataFrame([
                [
                    "기존 기준 AE",
                    "RF 적용 여부 판단",
                ],
                [
                    "Random Forest",
                    "결함 유형 참고 분류 및 후보 보류",
                ],
                [
                    "FFT",
                    "회전 주파수 및 고조파 분석",
                ],
                [
                    "Envelope",
                    "베어링 관련 반복 충격 성분 분석",
                ],
                [
                    "정상 기준 비교",
                    "정상 중앙값 및 P90 대비 변화 표시",
                ],
            ], columns=["분석 기능", "역할"]),
            hide_index=True,
            width="stretch",
        )

        st.caption(
            "보조 분석 결과는 혼합 AE의 "
            "정상·이상 판정을 변경하지 않습니다."
        )

    with st.container(border=True):

        st.markdown("### 07. 모델 적용 범위 및 한계")

        st.write(
            "- 독립적인 물리적 Run 검증 미완료\n"
            "- 기존 시험 데이터를 활용한 탐색적 평가\n"
            "- 실제 산업 현장 데이터 적용 성능 미검증\n"
            "- 베어링 형상 기반 이론적 결함 주파수 미확인\n"
            "- RF 후보 판정은 기존 검증 정책에 따라 제한\n"
            "- 실시간 수집이 아닌 MAT 파일 기반 분석"
        )

        st.warning(
            "본 시스템은 설비 점검을 지원하는 "
            "연구용 이상 탐지 시스템이며, "
            "결함을 확정 진단하는 장비가 아닙니다."
        )


def render_user_guide():

    st.subheader("사용 가이드")

    st.caption(
        "진동 데이터 입력부터 분석 결과 확인까지"
    )

    with st.container(border=True):

        st.markdown("### 01. 분석하기")

        steps = [
            "사이드바에서 분석하기 메뉴 선택",
            "MAT 진동 데이터 업로드",
            "실제 측정 날짜 선택",
            "실제 측정 RPM 선택",
            "측정 조건 일치 여부 확인",
            "통합 분석 시작 버튼 선택",
        ]

        for i, step in enumerate(steps, 1):
            st.markdown(f"**{i}.** {step}")

        st.info(
            "측정 날짜와 RPM을 변경하면 "
            "해당 조건의 모델과 정상 기준을 사용합니다. "
            "실제 측정 조건을 정확히 선택해야 합니다."
        )

    with st.container(border=True):

        st.markdown("### 02. AI 분석 결과 해석")

        st.success(
            "Normal: 복원오차가 저장된 정상 임계값 이하"
        )

        st.error(
            "Abnormal: 복원오차가 저장된 정상 임계값 초과"
        )

        st.write(
            "임계값 대비 비율은 이상 점수를 "
            "Q95 임계값으로 나눈 값입니다. "
            "1보다 크면 혼합 AE 기준 이상입니다."
        )

        st.caption(
            "정상 판정은 실제 결함 부재를 보장하지 않습니다."
        )

    with st.container(border=True):

        st.markdown("### 03. 물리적 결함 분석 결과 해석")

        st.dataframe(
            pd.DataFrame([
                [
                    "1X 회전 성분",
                    "불평형 등 회전 관련 진동 변화",
                ],
                [
                    "2X·3X 회전 성분",
                    "느슨함 등 고조파 변화",
                ],
                [
                    "외륜 후보 5.25X",
                    "외륜 관련 후보 주파수 성분",
                ],
                [
                    "내륜 후보 7.8178X",
                    "내륜 관련 후보 주파수 성분",
                ],
                [
                    "포락 RMS",
                    "포락 신호의 전체적인 변동 크기",
                ],
            ], columns=["분석 항목", "참고 해석"]),
            hide_index=True,
            width="stretch",
        )

        st.latex(
            r"R=\frac{\text{Input amplitude}}"
            r"{\text{Normal median amplitude}}"
        )

        st.write(
            "정상 대비 배율은 동일 날짜·RPM의 "
            "정상 학습 파일 중앙값과 비교한 결과입니다. "
            "정상 P90을 초과하면 해당 특징이 "
            "정상 기준보다 높게 관측되었다는 의미입니다."
        )

        st.warning(
            "P90 초과는 결함 확정 기준이 아닙니다. "
            "외륜·내륜 후보 주파수는 실측 기반이며 "
            "다른 결함 성분과 겹칠 수 있습니다."
        )

    with st.container(border=True):

        st.markdown("### 04. RPM별 결함 후보 주파수")

        rows = []

        for rpm in (900, 1200, 1800):

            rotation = rpm / 60

            rows.append({
                "RPM": rpm,
                "1X (Hz)": rotation,
                "2X (Hz)": rotation * 2,
                "3X (Hz)": rotation * 3,
                "외륜 후보 (Hz)": round(
                    rotation * 5.25, 2
                ),
                "내륜 후보 (Hz)": round(
                    rotation * 7.8178, 2
                ),
            })

        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            width="stretch",
        )

        st.caption(
            "명목 RPM 기반 후보 주파수입니다. "
            "베어링 형상으로 검증한 "
            "BPFO·BPFI 이론값은 아닙니다."
        )

    with st.container(border=True):

        st.markdown("### 05. 그래프 활용 방법")

        st.dataframe(
            pd.DataFrame([
                [
                    "원본 진동 파형",
                    "시간에 따른 실제 진동 변화 확인",
                ],
                [
                    "AE 입력·복원 스펙트럼",
                    "정상 학습 패턴과의 복원 차이 확인",
                ],
                [
                    "주파수별 복원오차",
                    "복원이 어려웠던 주파수 확인",
                ],
                [
                    "대역별 복원오차",
                    "전체 AE 점수에 대한 대역별 기여 확인",
                ],
                [
                    "8개 구간별 MSE",
                    "시간 구간별 복원오차 분포 확인",
                ],
                [
                    "FFT·포락 스펙트럼",
                    "정상 대비 진동 성분 변화 확인",
                ],
            ], columns=["그래프", "확인 내용"]),
            hide_index=True,
            width="stretch",
        )

    with st.container(border=True):

        st.markdown("### 06. 기타 메뉴 활용")

        st.write(
            "**Class별 신호 비교**: "
            "기존 실제 정상 및 결함 파일의 "
            "진동 특성을 비교합니다."
        )

        st.write(
            "**모델 성능 비교**: "
            "저장된 오프라인 평가 결과를 확인합니다."
        )

        st.write(
            "**분석 이력**: "
            "혼합 AE 분석 결과를 조회하고 "
            "CSV로 내보낼 수 있습니다."
        )

        st.caption(
            "분석 이력에는 요약 결과를 저장하며 "
            "원본 MAT 파일을 별도로 저장하지 않습니다."
        )
