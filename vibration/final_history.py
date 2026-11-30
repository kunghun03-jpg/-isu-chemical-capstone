"""최종 웹 전용 분석 이력 관리."""

from datetime import datetime
import hashlib
import json
from pathlib import Path
import sqlite3

import pandas as pd
import streamlit as st

from vibration.final_history_charts import render_history_visualization


ROOT = Path.home() / ".isu-capstone-final"
DB = ROOT / "analysis_history.sqlite3"


def connect():

    ROOT.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DB, timeout=15)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            payload TEXT NOT NULL
        )
    """)

    connection.commit()

    return connection


def save_final_result(result):

    mixed = result.get("mixed_ae")

    if mixed is None:
        return False

    input_data = result["input"]
    physical = result.get("physical")
    rf = result.get("rf")

    identity = json.dumps([
        input_data["sha256"],
        input_data["date"],
        input_data["rpm"],
        mixed["manifest_sha256"],
    ])

    record_id = hashlib.sha256(
        identity.encode("utf-8")
    ).hexdigest()

    record = {
        "filename": input_data["filename"],
        "sha256": input_data["sha256"],
        "date": input_data["date"],
        "rpm": input_data["rpm"],
        "decision": mixed["experimental_decision"],
        "score": float(mixed["score"]),
        "threshold": float(mixed["threshold"]),
        "score_ratio": float(mixed["score_ratio"]),
        "model_manifest": mixed["manifest_sha256"],
        "analysis_status": result["status"],
        "rf_candidate": (
            rf.get("candidate")
            if rf is not None else None
        ),
        "physical_available": physical is not None,
        "physical_summary": [],
        "exploratory_only": True,
        "approved_for_production": False,
        "run_independence_verified": False,
    }

    if physical is not None:

        comparisons = physical["comparisons"]

        rows = (
            comparisons.values()
            if isinstance(comparisons, dict)
            else comparisons
        )

        for row in rows:

            record["physical_summary"].append({
                "feature": row.get("feature"),
                "target_hz": row.get("target_hz"),
                "actual_peak_hz": row.get(
                    "actual_peak_hz"
                ),
                "ratio_to_median": row.get(
                    "ratio_to_median"
                ),
                "above_reference_p90": bool(
                    row.get("above_reference_p90")
                ),
            })

    created_at = datetime.now().astimezone().isoformat(
        timespec="seconds"
    )

    payload = json.dumps(
        record,
        ensure_ascii=False,
        allow_nan=False,
    )

    connection = connect()

    try:

        with connection:

            cursor = connection.execute(
                """
                INSERT OR IGNORE INTO history
                    (id, created_at, payload)
                VALUES (?, ?, ?)
                """,
                (record_id, created_at, payload),
            )

        return cursor.rowcount == 1

    finally:

        connection.close()


def load_history():

    connection = connect()

    try:

        rows = connection.execute(
            """
            SELECT id, created_at, payload
            FROM history
            ORDER BY created_at DESC
            """
        ).fetchall()

    finally:

        connection.close()

    records = []

    for record_id, created_at, payload in rows:

        item = json.loads(payload)

        item["id"] = record_id
        item["created_at"] = created_at

        records.append(item)

    return records


def render_final_history():

    st.subheader("진동 데이터 분석 이력")

    st.caption(
        "최종 웹의 혼합 AE 실험 판정 기록 · "
        "원본 MAT 파일은 저장하지 않습니다."
    )

    try:

        records = load_history()

    except Exception as error:

        st.error(f"분석 이력 조회 실패: {error}")
        return

    if not records:

        st.info("저장된 분석 이력이 없습니다.")
        return

    render_history_visualization(records)

    st.markdown("### 전체 분석 기록")

    normal = sum(
        r["decision"] == "Normal"
        for r in records
    )

    abnormal = sum(
        r["decision"] == "Abnormal"
        for r in records
    )

    a, b, c = st.columns(3)

    a.metric("전체 분석 기록", f"{len(records)}건")
    b.metric("정상 판정", f"{normal}건")
    c.metric("이상 판정", f"{abnormal}건")

    a, b = st.columns(2)

    with a:

        decision = st.selectbox(
            "판정 결과",
            ["전체", "Normal", "Abnormal"],
            key="final_history_decision",
        )

    with b:

        rpm = st.selectbox(
            "RPM",
            ["전체", 900, 1200, 1800],
            key="final_history_rpm",
        )

    selected = [
        r for r in records
        if (
            decision == "전체"
            or r["decision"] == decision
        )
        and (
            rpm == "전체"
            or r["rpm"] == rpm
        )
    ]

    if not selected:

        st.info("선택한 조건의 분석 이력이 없습니다.")
        return

    frame = pd.DataFrame([
        {
            "분석 시간": r["created_at"],
            "파일명": r["filename"],
            "측정 날짜": r["date"],
            "RPM": r["rpm"],
            "혼합 AE 판정": r["decision"],
            "이상 점수": round(r["score"], 6),
            "임계값": round(r["threshold"], 6),
            "임계값 대비": round(
                r["score_ratio"], 3
            ),
            "RF 후보": r["rf_candidate"],
            "분석 상태": r["analysis_status"],
        }
        for r in selected
    ])

    st.dataframe(
        frame,
        hide_index=True,
        width="stretch",
    )

    index = st.selectbox(
        "상세 분석 기록 선택",
        range(len(selected)),
        format_func=lambda i: (
            selected[i]["filename"]
            + " / "
            + selected[i]["date"]
            + " / "
            + str(selected[i]["rpm"])
            + " RPM"
        ),
        key="final_history_detail",
    )

    record = selected[index]

    with st.expander("선택한 기록의 상세 분석"):

        st.write(
            "혼합 AE 판정:",
            record["decision"],
        )

        st.write(
            "RF 후보:",
            record["rf_candidate"],
        )

        if record["physical_summary"]:

            st.dataframe(
                pd.DataFrame(
                    record["physical_summary"]
                ),
                hide_index=True,
                width="stretch",
            )

        st.caption(
            "저장된 요약 정보입니다. "
            "원본 파형과 복원 그래프는 "
            "MAT 파일 재업로드 후 확인할 수 있습니다."
        )

    st.download_button(
        "분석 이력 CSV 내보내기",
        data=frame.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="final_analysis_history.csv",
        mime="text/csv",
        key="final_history_export",
    )

    st.caption(
        "분석 이력은 실험용 기록이며 "
        "독립적인 모델 성능 평가 자료가 아닙니다."
    )
