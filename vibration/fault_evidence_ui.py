"""Exploratory physical evidence UI for V3."""

import hashlib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from vibration.fault_evidence import (
    analyze_fault_evidence,
    DATES,
    RPMS,
)

LABELS = {
    "rotation_1x": "1X 회전 성분",
    "rotation_2x": "2X 회전 성분",
    "rotation_3x": "3X 회전 성분",

    **{
        f"or_h{i}": f"외륜 후보 H{i}"
        for i in range(1, 6)
    },

    "ir_h1": "내륜 후보 H1",
    "ir_h2": "내륜 후보 H2",

    "rms_ac": "진동 RMS",
    "peak_ac": "최대 진폭",
    "envelope_rms_ac": "포락 RMS",
    "energy_low": "저주파 대역 평균제곱",
    "energy_mid": "중주파 대역 평균제곱",
    "energy_high": "고주파 대역 평균제곱",
}

STATE_KEY = "fault_evidence_result_v1"


def reset_fault_evidence_ui():
    st.session_state.pop(STATE_KEY, None)


def spectrum_plot(data, title, xmax, markers):

    f = data["frequency"]
    mask = (f >= 0) & (f <= xmax)

    fig, ax = plt.subplots(figsize=(12, 4.5))

    ax.fill_between(
        f[mask],
        data["normal_p10"][mask],
        data["normal_p90"][mask],
        color="#94a3b8",
        alpha=.25,
        label="Normal P10-P90",
    )

    ax.plot(
        f[mask],
        data["normal_mean"][mask],
        color="#2563eb",
        linewidth=1.3,
        label="Normal mean",
    )

    ax.plot(
        f[mask],
        data["input"][mask],
        color="#dc2626",
        linewidth=1.1,
        label="Input signal",
    )

    for hz, label in markers:

        if hz > xmax:
            continue

        ax.axvline(
            hz,
            color="#b45309",
            linestyle="--",
            linewidth=.9,
            alpha=.8,
        )

        ax.text(
            hz, .96,
            f"{label}\n{hz:.1f} Hz",
            transform=ax.get_xaxis_transform(),
            rotation=90,
            fontsize=8,
            ha="right",
            va="top",
        )

    ax.set_title(title)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Amplitude (raw units)")
    ax.set_xlim(0, xmax)
    ax.set_ylim(bottom=0)

    ax.legend(loc="upper right")
    ax.grid(alpha=.18)

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)


def show_table(rows):

    table = pd.DataFrame([
        {
            "분석 항목": LABELS[row["feature"]],
            "후보 주파수(Hz)": row["target_hz"],
            "실제 최대점(Hz)": row["actual_peak_hz"],
            "입력 측정값": row["value"],
            "정상 중앙값": row["normal_median"],
            "정상 P90": row["normal_p90"],
            "정상 대비 배율": row["ratio_to_median"],
            "P90 초과": (
                "초과"
                if row["above_reference_p90"]
                else "미초과"
            ),
        }
        for row in rows
    ])

    st.dataframe(
        table.round(6),
        use_container_width=True,
        hide_index=True,
    )


def show_summary(rows):

    features = {
        row["feature"]: row
        for row in rows
    }

    keys = [
        "rotation_1x",
        "rotation_2x",
        "rotation_3x",
        "or_h1",
        "ir_h1",
        "envelope_rms_ac",
    ]

    cols = st.columns(3)

    for i, key in enumerate(keys):

        row = features[key]
        ratio = row["ratio_to_median"]

        cols[i % 3].metric(
            LABELS[key],
            f"{ratio:.2f}배"
            if ratio is not None
            else "비교 불가",
        )

    groups = {
        "회전 주파수 성분": [
            "rotation_1x",
            "rotation_2x",
            "rotation_3x",
        ],
        "외륜 후보 주파수": [
            f"or_h{i}" for i in range(1, 6)
        ],
        "내륜 후보 주파수": [
            "ir_h1", "ir_h2"
        ],
        "공통 진동 특징": [
            "rms_ac",
            "peak_ac",
            "envelope_rms_ac",
            "energy_low",
            "energy_mid",
            "energy_high",
        ],
    }

    st.markdown("#### 실제 진동 변화 요약")

    for title, group_keys in groups.items():

        exceeded = [
            features[key]
            for key in group_keys
            if features[key]["above_reference_p90"]
        ]

        if not exceeded:
            st.write(
                f"**{title}:** "
                "정상 학습 기준 P90 초과 성분 없음"
            )
            continue

        names = ", ".join(
            LABELS[row["feature"]]
            for row in exceeded
        )

        st.write(
            f"**{title}:** "
            f"{len(exceeded)}/{len(group_keys)}개 "
            f"항목 P90 초과 — {names}"
        )

    st.caption(
        "P90 초과는 정상 학습 데이터와의 "
        "물리적 차이를 나타냅니다. "
        "결함 판정이나 AE 이상 판정 기준은 아닙니다."
    )


def render_fault_evidence_analysis(raw):

    st.subheader("결함 주파수 및 물리적 분석 근거")

    st.caption(
        "업로드한 CH3 진동 데이터를 "
        "같은 날짜·RPM의 정상 학습 데이터 "
        "20개와 비교합니다."
    )

    left, right = st.columns(2)

    date = left.selectbox(
        "정상 기준 측정 날짜",
        DATES,
        key="fault_evidence_date",
    )

    rpm = right.selectbox(
        "정상 기준 RPM",
        RPMS,
        key="fault_evidence_rpm",
    )

    identity = (
        hashlib.sha256(raw).hexdigest(),
        date,
        rpm,
    )

    saved = st.session_state.get(STATE_KEY)

    if saved and saved["identity"] != identity:
        reset_fault_evidence_ui()

    confirmed = st.checkbox(
        "입력 데이터의 실제 측정 날짜와 RPM이 "
        "선택한 조건과 일치함을 확인했습니다.",
        key="fault_evidence_confirm_" +
            hashlib.sha256(
                repr(identity).encode()
            ).hexdigest()[:20],
    )

    if not confirmed:
        reset_fault_evidence_ui()
        return

    if st.button(
        "결함 주파수 분석하기",
        key="fault_evidence_run",
        use_container_width=True,
    ):

        reset_fault_evidence_ui()

        try:
            with st.spinner("진동 주파수 분석 중..."):

                result = analyze_fault_evidence(
                    raw, date, rpm
                )

            st.session_state[STATE_KEY] = {
                "identity": identity,
                "result": result,
            }

        except Exception:
            st.error(
                "분석에 실패했습니다. "
                "MAT 형식과 정상 기준 파일을 "
                "확인해 주세요."
            )
            return

    saved = st.session_state.get(STATE_KEY)

    if not saved:
        return

    result = saved["result"]
    rows = result["comparisons"]
    fr = result["rotation_hz"]

    st.info(
        "탐색적 물리 분석 결과입니다. "
        "결함 확정 진단 또는 기존 AE 판정을 "
        "변경하는 기능이 아닙니다."
    )

    show_summary(rows)

    st.divider()

    st.markdown("#### FFT 회전 주파수 분석")

    spectrum_plot(
        result["fft"],
        f"FFT | {date} | {rpm} RPM",
        200,
        [(fr * h, f"{h}X") for h in (1, 2, 3)],
    )

    show_table([
        row for row in rows
        if row["feature"].startswith("rotation_")
    ])

    st.divider()

    st.markdown("#### 베어링 포락 스펙트럼 분석")

    st.caption(
        "Carrier band: 1800–2800 Hz / "
        "Hilbert envelope / CH3"
    )

    tab_or, tab_ir, tab_roller = st.tabs([
        "외륜 후보",
        "내륜 후보",
        "전동체 관련 특징",
    ])

    with tab_or:

        spectrum_plot(
            result["envelope"],
            "Outer race candidate frequencies",
            800,
            [
                (5.25 * fr * h, f"H{h}")
                for h in range(1, 6)
            ],
        )

        show_table([
            row for row in rows
            if row["feature"].startswith("or_")
        ])

    with tab_ir:

        spectrum_plot(
            result["envelope"],
            "Inner race candidate frequencies",
            800,
            [
                (7.8178 * fr * h, f"H{h}")
                for h in (1, 2)
            ],
        )

        show_table([
            row for row in rows
            if row["feature"].startswith("ir_")
        ])

    with tab_roller:

        spectrum_plot(
            result["envelope"],
            "Envelope spectrum and dominant peaks",
            800,
            [],
        )

        st.caption(
            "전동체의 이론 결함 주파수가 "
            "확인되지 않아 실제 주요 피크만 표시합니다."
        )

        st.dataframe(
            pd.DataFrame(
                result["envelope_peaks"]
            ).round(6),
            use_container_width=True,
            hide_index=True,
        )

    st.divider()

    st.markdown("#### 공통 물리적 진동 특징")

    show_table([
        row for row in rows
        if row["target_hz"] is None
    ])

    carrier = result["carrier_power_fraction"]

    if carrier is not None:
        st.caption(
            f"선택한 포락 필터 대역의 "
            f"원신호 평균제곱 비율: {carrier:.2%}"
        )

    st.warning(
        "베어링 후보 주파수는 기존 실측 데이터에서 "
        "도출한 탐색적 값입니다. "
        "이론 BPFO·BPFI·BSF는 확인되지 않았으며, "
        "외륜과 내륜 후보 탐색 구간이 겹칠 수 있습니다. "
        "정상 기준과의 차이만으로 결함 종류를 "
        "확정하지 않습니다."
    )
