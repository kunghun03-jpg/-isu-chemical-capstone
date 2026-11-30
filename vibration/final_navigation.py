"""설비 관리 중심의 최종 웹 사이드바."""

import streamlit as st
from textwrap import dedent


PAGE_KEY = "final_navigation"

MENU_GROUPS = (
    (
        "설비 분석 및 관리",
        (
            ("분석하기", "진동 이상 분석", ":material/monitoring:"),
            ("분석 이력", "분석 이력 및 상태 비교", ":material/history:"),
        ),
    ),
    (
        "연구 및 검증",
        (
            ("Class별 신호 비교", "Class별 신호 비교", ":material/query_stats:"),
            ("모델 성능 비교", "모델 성능 비교", ":material/bar_chart:"),
        ),
    ),
    (
        "시스템 정보",
        (
            ("모델 정보", "모델 정보", ":material/memory:"),
            ("사용 가이드", "사용 가이드", ":material/menu_book:"),
        ),
    ),
)


CSS = """
<style>
[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg, #19283b, #101e30
    );
}

[data-testid="stSidebar"] [data-testid="stButton"] button {
    justify-content: flex-start;
    text-align: left;
    min-height: 46px;
    padding: 10px 12px;
    border-radius: 8px;
    transition: background 0.15s;
}

[data-testid="stSidebar"] button[kind="secondary"] {
    background: transparent !important;
    border: 1px solid transparent !important;
    color: #e2e8f0 !important;
}

[data-testid="stSidebar"] button[kind="secondary"]:hover {
    background: #263d59 !important;
}

[data-testid="stSidebar"] button[kind="primary"] {
    background: #205da7 !important;
    border: 1px solid #397ac3 !important;
    color: white !important;
}

[data-testid="stSidebar"] [data-testid="stButton"] p {
    font-size: 14px;
    font-weight: 600;
    color: #e2e8f0 !important;
}

.final-nav-brand {
    color: white;
    font-size: 21px;
    font-weight: 800;
    line-height: 1.45;
    margin: 12px 0 4px;
}

.final-nav-subtitle {
    font-size: 10px;
    color: #94a3b8;
    letter-spacing: 0.8px;
    margin-bottom: 24px;
}

.final-nav-group {
    color: #94a3b8;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1px;
    margin: 8px 0 4px;
}

.final-nav-note {
    background: #1e3047;
    border: 1px solid #33465d;
    border-radius: 10px;
    padding: 14px;
    color: #cbd5e1;
    font-size: 12px;
    line-height: 1.9;
    margin-top: 20px;
}

.final-nav-note strong {
    color: #93c5fd;
}
</style>
"""


WAVE = """
<svg width="160" height="32" viewBox="0 0 180 40">
    <path
        d="M0 20 H22 L31 12 L40 28 L52 3
           L64 37 L76 12 L86 27 L96 20 H180"
        stroke="#60a5fa"
        stroke-width="2.5"
        stroke-linejoin="round"
        fill="none"
    />
</svg>
"""


def select_page(page):

    st.session_state[PAGE_KEY] = page


def render_navigation():

    pages = {
        page
        for _, items in MENU_GROUPS
        for page, _, _ in items
    }

    if st.session_state.get(PAGE_KEY) not in pages:

        st.session_state[PAGE_KEY] = "분석하기"

    current = st.session_state[PAGE_KEY]

    st.markdown(
        CSS,
        unsafe_allow_html=True,
    )

    with st.sidebar:

        st.html(WAVE + dedent("""
            <div class="final-nav-brand">
                회전체 진동<br>
                이상 감지 시스템
            </div>
            <div class="final-nav-subtitle">
                ROTATING MACHINERY MONITORING
            </div>
            """).strip())

        for i, (group, items) in enumerate(MENU_GROUPS):

            if i > 0:
                st.divider()

            st.html(f'<div class="final-nav-group">{group}</div>')

            for page, label, icon in items:

                st.button(
                    label,
                    icon=icon,
                    key=f"final_nav_button_{page}",
                    type=(
                        "primary"
                        if current == page
                        else "secondary"
                    ),
                    use_container_width=True,
                    on_click=select_page,
                    args=(page,),
                )

        st.html(dedent("""
            <div class="final-nav-note">
                <strong>시스템 정보</strong><br>
                MAT 파일 기반 분석<br>
                CH3 · 25,600 Hz<br>
                900 / 1200 / 1800 RPM
                <hr style="border-color:#40516a">
                연구용 이상 탐지 시스템<br>
                실시간 센서 수집 및<br>
                확정 결함 진단 기능 아님
                <hr style="border-color:#40516a">
                CAPSTONE DESIGN
            </div>
            """).strip())

    return current
