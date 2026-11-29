"""선정 혼합 AE의 실험용 Streamlit 분석 화면."""

import hashlib
import json

import pandas as pd
import streamlit as st

from vibration.mixed_ae_inference import (
    SUPPORTED_DATES,
    SUPPORTED_RPMS,
)

from vibration.mixed_ae_bundle import (
    MANIFEST_SHA256,
    verify_bundle,
    predict_bundled_mixed_ae,
)

from vibration.web_inference import (
    MAX_UPLOAD_BYTES,
    preview_mat,
)


RESULT_KEY = "mixed_ae_result"
IDENTITY_KEY = "mixed_ae_identity"
DATE_KEY = "mixed_ae_date"
CONFIRM_KEY = "mixed_ae_confirm"


def reset_mixed_ae_ui():

    for key in (
        RESULT_KEY,
        IDENTITY_KEY,
        DATE_KEY,
        CONFIRM_KEY,
    ):
        st.session_state.pop(key, None)


def render_mixed_ae_analysis(raw, rpm):

    st.subheader("Normal1·2 혼합 AE 분석")

    st.caption(
        "최종 개발 후보 · Normal Train 주파수별 정규화 · "
        "Normal Validation Q95"
    )

    st.warning(
        "독립 Run 검증이 완료되지 않은 실험용 분석입니다. "
        "기존 운영 AE 판정 및 RF 결함 후보를 변경하지 않습니다."
    )

    if (
        not isinstance(raw, bytes)
        or not raw
        or len(raw) > MAX_UPLOAD_BYTES
        or rpm not in SUPPORTED_RPMS
    ):

        reset_mixed_ae_ui()

        st.info("유효한 MAT 파일과 RPM을 선택해 주세요.")

        return

    try:
        preview_mat(raw)

    except Exception as error:

        reset_mixed_ae_ui()

        st.error("입력 파일 검증 실패: " + str(error))

        return

    date = st.selectbox(
        "혼합 AE 실제 측정 날짜",
        ("",) + SUPPORTED_DATES,
        key=DATE_KEY,
        format_func=lambda value: (
            "측정 날짜 선택"
            if not value
            else f"{value[:4]}-{value[4:6]}-{value[6:]}"
        ),
    )

    st.caption(f"선택된 RPM: {rpm}")

    identity = (
        hashlib.sha256(raw).hexdigest(),
        date,
        rpm,
        MANIFEST_SHA256,
    )

    if st.session_state.get(IDENTITY_KEY) != identity:

        st.session_state.pop(RESULT_KEY, None)
        st.session_state.pop(CONFIRM_KEY, None)

        st.session_state[IDENTITY_KEY] = identity

    confirmed = st.checkbox(
        "실제 측정 날짜와 RPM이 일치함을 확인했습니다.",
        key=CONFIRM_KEY,
        disabled=not date,
    )

    if not confirmed:
        st.session_state.pop(RESULT_KEY, None)

    bundle_ready = False

    try:

        status = verify_bundle()

        bundle_ready = (
            status["bundle_integrity_verified"] is True
        )

        if bundle_ready:
            st.success("혼합 AE 배포 파일 무결성 검증 완료")

    except Exception as error:

        st.session_state.pop(RESULT_KEY, None)

        st.warning(
            "혼합 AE 배포 패키지 사용 불가: "
            + str(error)
        )

    ready = bool(
        date
        and confirmed
        and bundle_ready
    )

    if st.button(
        "혼합 AE 분석 실행",
        key="mixed_ae_run",
        disabled=not ready,
    ):

        st.session_state.pop(RESULT_KEY, None)

        try:

            result = predict_bundled_mixed_ae(
                raw, date, rpm
            )

            st.session_state[RESULT_KEY] = result

        except Exception as error:

            st.error("혼합 AE 분석 실패: " + str(error))

    result = st.session_state.get(RESULT_KEY)

    if not ready or result is None:
        return

    columns = st.columns(3)

    columns[0].metric(
        "이상 점수",
        f"{result['score']:.6f}",
    )

    columns[1].metric(
        "저장 임계값",
        f"{result['threshold']:.6f}",
    )

    columns[2].metric(
        "임계값 대비 비율",
        f"{result['score_ratio']:.3f}배",
    )

    if result["predicted_anomaly"]:

        st.error("혼합 AE 실험 판정: Abnormal (이상)")

    else:

        st.success("혼합 AE 실험 판정: Normal (정상)")

    st.markdown("**8개 구간별 복원 이상 점수**")

    frame = pd.DataFrame({
        "구간": list(range(1, 9)),
        "Reconstruction MSE": result["segment_scores"],
    })

    st.bar_chart(
        frame.set_index("구간")
    )

    st.dataframe(
        frame,
        hide_index=True,
    )

    st.caption(
        "파일 이상 점수는 8개 구간 MSE의 평균입니다. "
        "저장 Q95는 파일 단위 임계값이며 "
        "개별 구간의 판정 기준이 아닙니다."
    )

    st.download_button(
        "혼합 AE 결과 JSON 다운로드",
        data=json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        file_name="mixed_ae_result.json",
        mime="application/json",
        key="mixed_ae_download",
    )

    st.caption(
        "실제 측정 조건 및 Run 독립성은 자동으로 "
        "검증되지 않습니다. 기존 분석 이력에는 저장하지 않습니다."
    )
