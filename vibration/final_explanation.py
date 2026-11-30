"""최종 웹의 AI 판정 및 물리적 분석 근거 자동 설명."""

import math

import pandas as pd
import streamlit as st


def ratio_text(value):

    if value is None:
        return "계산 불가"

    value = float(value)

    if not math.isfinite(value):
        return "계산 불가"

    return f"{value:.2f}배"


def number_text(value):

    if value is None:
        return "—"

    return f"{float(value):.6g}"


def group_frequency_rows(physical):

    comparisons = physical["comparisons"]

    rows = (
        list(comparisons.values())
        if isinstance(comparisons, dict)
        else list(comparisons)
    )

    rotation = float(physical["rotation_hz"])

    groups = {
        "rotation": [],
        "outer": [],
        "inner": [],
        "common": [],
        "other": [],
    }

    for row in rows:

        target = row.get("target_hz")

        if target is None:

            groups["common"].append(row)
            continue

        target = float(target)

        if any(
            math.isclose(
                target, rotation * h,
                rel_tol=1e-6, abs_tol=1e-6
            )
            for h in range(1, 4)
        ):

            groups["rotation"].append(row)

        elif any(
            math.isclose(
                target, rotation * 5.25 * h,
                rel_tol=1e-6, abs_tol=1e-6
            )
            for h in range(1, 6)
        ):

            groups["outer"].append(row)

        elif any(
            math.isclose(
                target, rotation * 7.8178 * h,
                rel_tol=1e-6, abs_tol=1e-6
            )
            for h in range(1, 3)
        ):

            groups["inner"].append(row)

        else:

            groups["other"].append(row)

    for key in ("rotation", "outer", "inner"):

        groups[key].sort(
            key=lambda row: row["target_hz"]
        )

    return groups


def exceeded(rows):

    return [
        row for row in rows
        if row.get("above_reference_p90") is True
    ]


def describe_frequency(row):

    target = row.get("target_hz")
    peak = row.get("actual_peak_hz")

    target_text = (
        f"{float(target):.2f} Hz"
        if target is not None else "—"
    )

    peak_text = (
        f"{float(peak):.2f} Hz"
        if peak is not None else "—"
    )

    status = (
        "정상 P90 초과"
        if row.get("above_reference_p90")
        else "정상 P90 이하"
    )

    return (
        f"후보 주파수 {target_text} 부근에서 "
        f"실제 최대점 {peak_text}가 관측되었으며, "
        f"진폭은 정상 중앙값 대비 "
        f"{ratio_text(row.get('ratio_to_median'))}입니다. "
        f"({status})"
    )


def frequency_table(rows, order_base):

    table = []

    for row in rows:

        harmonic = (
            round(float(row["target_hz"]) / order_base)
            if order_base > 0 else 0
        )

        table.append({
            "성분": f"H{harmonic}",
            "후보 주파수 (Hz)": round(
                float(row["target_hz"]), 2
            ),
            "실제 최대점 (Hz)": (
                round(float(row["actual_peak_hz"]), 2)
                if row.get("actual_peak_hz") is not None
                else None
            ),
            "입력 진폭": number_text(row.get("value")),
            "정상 중앙값": number_text(
                row.get("normal_median")
            ),
            "정상 P90": number_text(
                row.get("normal_p90")
            ),
            "정상 대비": ratio_text(
                row.get("ratio_to_median")
            ),
            "비교 결과": (
                "P90 초과"
                if row.get("above_reference_p90")
                else "P90 이하"
            ),
        })

    return pd.DataFrame(table)


def build_explanation(result):

    explanation = {
        "ai": None,
        "physical": None,
        "rf": None,
        "observations": [],
    }

    mixed = result.get("mixed_ae")

    if mixed is not None:

        score = float(mixed["score"])
        threshold = float(mixed["threshold"])
        abnormal = bool(mixed["predicted_anomaly"])

        if abnormal:

            text = (
                f"입력 데이터의 평균 복원오차는 "
                f"{score:.6f}이며, 정상 Validation에서 "
                f"설정한 Q95 임계값 {threshold:.6f}의 "
                f"{score / threshold:.2f}배입니다. "
                "복원오차가 임계값을 초과하여 "
                "혼합 AE가 이상으로 판정했습니다."
            )

        else:

            text = (
                f"입력 데이터의 평균 복원오차는 "
                f"{score:.6f}이며, 정상 Q95 임계값 "
                f"{threshold:.6f} 이하입니다. "
                "혼합 AE 기준에서는 정상으로 판정했습니다. "
                "다만 실제 결함이 없음을 보장하지 않습니다."
            )

        explanation["ai"] = {
            "abnormal": abnormal,
            "text": text,
        }

    physical = result.get("physical")

    if physical is not None:

        groups = group_frequency_rows(physical)

        rotation = float(physical["rotation_hz"])

        explanation["physical"] = {
            "groups": groups,
            "rotation_hz": rotation,
            "reference_count": physical[
                "normal_reference_count"
            ],
        }

        specifications = [
            (
                "rotation",
                "회전 주파수 및 고조파",
                rotation,
                "불평형·느슨함 등 회전 관련 진동",
            ),
            (
                "outer",
                "베어링 외륜 후보",
                rotation * 5.25,
                "베어링 외륜 결함 관련 진동",
            ),
            (
                "inner",
                "베어링 내륜 후보",
                rotation * 7.8178,
                "베어링 내륜 결함 관련 진동",
            ),
        ]

        for key, title, base, relation in specifications:

            rows = groups[key]

            if not rows:
                continue

            raised = exceeded(rows)

            explanation["observations"].append({
                "key": key,
                "title": title,
                "relation": relation,
                "base_hz": base,
                "rows": rows,
                "raised": raised,
                "summary": (
                    f"{len(raised)}개 성분이 정상 P90을 초과했습니다."
                    if raised else
                    "분석한 성분에서 정상 P90 초과가 "
                    "확인되지 않았습니다."
                ),
            })

    report = result.get("rf")

    if report is not None:

        engine = report.get("engine") or {}

        explanation["rf"] = {
            "candidate": report.get("candidate"),
            "status": report.get("status"),
            "raw_prediction": engine.get(
                "raw_prediction"
            ),
            "accepted": engine.get("accepted", False),
            "reasons": report.get("reasons", []),
        }

    return explanation


def render_explanation(result):

    if result is None:
        return

    explanation = build_explanation(result)

    with st.container(border=True):

        st.subheader("이상 판정 및 물리적 분석 근거")

        ai = explanation["ai"]

        if ai is None:
            st.warning("AI 판정 근거를 사용할 수 없습니다.")

        else:
            st.markdown("**AI 판정 근거**")
            st.write(ai["text"])

        physical = explanation["physical"]

        if physical is None:
            st.warning("물리적 분석 결과를 사용할 수 없습니다.")
            return

        groups = physical["groups"]
        rotation = physical["rotation_hz"]

        st.caption(
            f"동일 날짜·RPM 정상 학습 파일 "
            f"{physical['reference_count']}개 기준"
        )

        # 주요 주파수 성분 고정 배치
        def find_target(rows, target):

            for row in rows:

                if math.isclose(
                    float(row["target_hz"]),
                    target,
                    rel_tol=1e-6,
                    abs_tol=1e-6,
                ):
                    return row

            return None

        common = groups["common"]

        envelope = next(
            (
                row for row in common
                if row.get("feature") == "envelope_rms_ac"
            ),
            None,
        )

        metrics = [
            (
                "1X 회전 성분",
                find_target(groups["rotation"], rotation),
            ),
            (
                "2X 회전 성분",
                find_target(groups["rotation"], rotation * 2),
            ),
            (
                "3X 회전 성분",
                find_target(groups["rotation"], rotation * 3),
            ),
            (
                "외륜 후보 H1",
                find_target(groups["outer"], rotation * 5.25),
            ),
            (
                "내륜 후보 H1",
                find_target(groups["inner"], rotation * 7.8178),
            ),
            (
                "포락 RMS",
                envelope,
            ),
        ]

        columns = st.columns(6)

        for column, (label, row) in zip(columns, metrics):

            column.metric(
                label,
                ratio_text(row.get("ratio_to_median"))
                if row is not None else "—",
            )

        st.markdown("**주요 물리적 관측 결과**")

        summary_rows = []

        for item in explanation["observations"]:

            rows = item["rows"]
            raised = item["raised"]

            st.write(
                f"**{item['title']}** · "
                f"{len(raised)}/{len(rows)}개 성분 P90 초과"
            )

            for row in raised:

                summary_rows.append({
                    "분석 항목": (
                        item["title"]
                        + " H"
                        + str(round(
                            float(row["target_hz"])
                            / item["base_hz"]
                        ))
                    ),
                    "후보 주파수 (Hz)": number_text(
                        row.get("target_hz")
                    ),
                    "실제 최대점 (Hz)": number_text(
                        row.get("actual_peak_hz")
                    ),
                    "정상 대비": ratio_text(
                        row.get("ratio_to_median")
                    ),
                })

        if summary_rows:

            st.dataframe(
                pd.DataFrame(summary_rows),
                hide_index=True,
                width="stretch",
            )

        else:

            st.info(
                "분석한 주파수 성분에서 "
                "정상 P90 초과가 확인되지 않았습니다."
            )

        # 외륜·내륜 후보가 동일 최대점을 공유하는지 확인
        overlaps = []

        for outer in exceeded(groups["outer"]):

            for inner in exceeded(groups["inner"]):

                outer_peak = outer.get("actual_peak_hz")
                inner_peak = inner.get("actual_peak_hz")

                if outer_peak is None or inner_peak is None:
                    continue

                if math.isclose(
                    float(outer_peak),
                    float(inner_peak),
                    rel_tol=0,
                    abs_tol=1e-6,
                ):

                    outer_h = round(
                        float(outer["target_hz"])
                        / (rotation * 5.25)
                    )

                    inner_h = round(
                        float(inner["target_hz"])
                        / (rotation * 7.8178)
                    )

                    overlaps.append(
                        f"외륜 H{outer_h}와 내륜 H{inner_h}: "
                        f"{float(outer_peak):.2f} Hz"
                    )

        if overlaps:

            st.warning(
                "동일 최대점 중복 관측: "
                + " / ".join(overlaps)
                + ". 동일 진동 성분이므로 독립적인 "
                "두 결함의 증거로 해석하지 않습니다."
            )

        elif (
            exceeded(groups["outer"])
            and exceeded(groups["inner"])
        ):

            st.caption(
                "외륜과 내륜 후보 성분이 모두 증가했으나 "
                "특정 결함으로 확정할 수 없습니다."
            )

        with st.expander("전체 주파수 및 정상 기준 상세 비교"):

            for item in explanation["observations"]:

                st.markdown(
                    "**" + item["title"] + "**"
                )

                st.dataframe(
                    frequency_table(
                        item["rows"],
                        item["base_hz"],
                    ),
                    hide_index=True,
                    width="stretch",
                )

            if common:

                st.markdown("**공통 진동 특징**")

                st.dataframe(
                    pd.DataFrame([
                        {
                            "분석 항목": row.get("feature"),
                            "입력 측정값": number_text(
                                row.get("value")
                            ),
                            "정상 중앙값": number_text(
                                row.get("normal_median")
                            ),
                            "정상 P90": number_text(
                                row.get("normal_p90")
                            ),
                            "정상 대비": ratio_text(
                                row.get("ratio_to_median")
                            ),
                        }
                        for row in common
                    ]),
                    hide_index=True,
                    width="stretch",
                )

        st.caption(
            "외륜·내륜 주파수는 실측 기반 후보값입니다. "
            "전동체의 이론적 결함 주파수는 미확인 상태입니다. "
            "P90 초과는 물리적 비교 근거이며 "
            "AE 이상 판정 기준이나 확정 진단이 아닙니다."
        )
