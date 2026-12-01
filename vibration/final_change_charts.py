"""Highlight observed spectral changes against normal references."""

import math

import altair as alt
import numpy as np
import pandas as pd

from vibration.final_fault_charts import FEATURE_LABELS


def search_tolerance(feature, rotation):

    if feature.startswith("rotation_"):
        return 1.0

    if feature.startswith("or_h"):
        return 0.125 * rotation

    if feature.startswith("ir_h"):
        return 2.0

    raise ValueError(
        f"지원하지 않는 주파수 특징: {feature}"
    )


def prepare_peak_rows(rows, rotation, limit):

    records = []

    for row in rows:

        target = row.get("target_hz")
        peak = row.get("actual_peak_hz")

        if target is None or peak is None:
            continue

        target = float(target)
        peak = float(peak)

        if not 0 <= peak <= limit:
            continue

        value = float(row["value"])
        median = float(row["normal_median"])
        p90 = float(row["normal_p90"])

        tolerance = search_tolerance(
            row["feature"],
            rotation,
        )

        ratio = row.get("ratio_to_median")

        ratio_label = (
            f"{float(ratio):.2f}배"
            if ratio is not None
            and math.isfinite(float(ratio))
            else "배율 계산 불가"
        )

        exceeded = bool(
            row["above_reference_p90"]
        )

        records.append({
            "Feature": FEATURE_LABELS.get(
                row["feature"],
                row["feature"],
            ),
            "Target": target,
            "Frequency": peak,
            "Amplitude": value,
            "Median": median,
            "P90": p90,
            "Ratio": ratio,
            "RatioLabel": ratio_label,
            "Left": max(0.0, target - tolerance),
            "Right": min(limit, target + tolerance),
            "Exceeded": exceeded,
            "Status": (
                "정상 P90 초과"
                if exceeded else "정상 P90 이하"
            ),
        })

    return pd.DataFrame(records)


def merge_peak_labels(frame):

    if frame.empty:
        return frame

    records = []

    for frequency, group in frame.groupby(
        "Frequency",
        sort=True,
    ):

        exceeded = group[
            group["Exceeded"]
        ]

        # 동일 실제 최대점은 한 번만 표시한다.
        selected = (
            exceeded
            if not exceeded.empty else group
        )

        labels = []

        for _, row in selected.iterrows():

            labels.append(
                row["Feature"]
                + ": "
                + row["RatioLabel"]
            )

        records.append({
            "Frequency": frequency,
            "Amplitude": float(
                selected["Amplitude"].max()
            ),
            "Label": " / ".join(labels),
            "Exceeded": bool(
                selected["Exceeded"].any()
            ),
        })

    return pd.DataFrame(records)


def change_spectrum_chart(
    data,
    limit,
    rows,
    rotation,
):

    frequency = np.asarray(
        data["frequency"],
        dtype=float,
    )

    mask = (
        (frequency >= 0)
        & (frequency <= limit)
    )

    frame = pd.DataFrame({
        "Frequency": frequency[mask],
        "Input": np.asarray(
            data["input"]
        )[mask],
        "Normal": np.asarray(
            data["normal_mean"]
        )[mask],
        "P10": np.asarray(
            data["normal_p10"]
        )[mask],
        "P90": np.asarray(
            data["normal_p90"]
        )[mask],
    })

    x = alt.X(
        "Frequency:Q",
        title="주파수 (Hz)",
        scale=alt.Scale(
            domain=[0, limit]
        ),
    )

    peaks = prepare_peak_rows(
        rows,
        rotation,
        limit,
    )

    layers = []

    # P90을 초과한 특징의 실제 탐색 구간 강조
    if not peaks.empty:

        changed = peaks[
            peaks["Exceeded"]
        ].copy()

        if not changed.empty:

            regions = alt.Chart(
                changed
            ).mark_rect(
                color="#dc2626",
                opacity=0.12,
            ).encode(
                x=alt.X(
                    "Left:Q",
                    scale=alt.Scale(
                        domain=[0, limit]
                    ),
                    title="주파수 (Hz)",
                ),
                x2="Right:Q",
                tooltip=[
                    "Feature:N",
                    "Target:Q",
                    "Frequency:Q",
                    "RatioLabel:N",
                    "Status:N",
                ],
            )

            layers.append(regions)

    # 정상 스펙트럼의 P10~P90 영역
    normal_area = alt.Chart(
        frame
    ).mark_area(
        color="#94a3b8",
        opacity=0.28,
    ).encode(
        x=x,
        y=alt.Y(
            "P10:Q",
            title="진폭 (raw units)",
        ),
        y2="P90:Q",
    )

    layers.append(normal_area)

    lines = frame.melt(
        id_vars="Frequency",
        value_vars=["Normal", "Input"],
        var_name="구분",
        value_name="Amplitude",
    )

    lines["구분"] = lines["구분"].map({
        "Normal": "정상 평균",
        "Input": "입력 데이터",
    })

    line = alt.Chart(
        lines
    ).mark_line(
        strokeWidth=1.4,
    ).encode(
        x=x,
        y=alt.Y(
            "Amplitude:Q",
            title="진폭 (raw units)",
        ),
        color=alt.Color(
            "구분:N",
            scale=alt.Scale(
                domain=[
                    "정상 평균",
                    "입력 데이터",
                ],
                range=[
                    "#2563eb",
                    "#dc2626",
                ],
            ),
            legend=alt.Legend(
                title=None,
                orient="top",
            ),
        ),
        tooltip=[
            alt.Tooltip(
                "Frequency:Q",
                format=".2f",
            ),
            "구분:N",
            alt.Tooltip(
                "Amplitude:Q",
                format=".6g",
            ),
        ],
    )

    layers.append(line)

    if not peaks.empty:

        # 후보 주파수
        rules = alt.Chart(
            peaks
        ).mark_rule(
            color="#d97706",
            strokeDash=[4, 4],
            opacity=0.65,
        ).encode(
            x=alt.X(
                "Target:Q",
                scale=alt.Scale(
                    domain=[0, limit]
                ),
            ),
            tooltip=[
                "Feature:N",
                alt.Tooltip(
                    "Target:Q",
                    format=".2f",
                ),
            ],
        )

        layers.append(rules)

        # 실제 최대점
        points = alt.Chart(
            peaks
        ).mark_point(
            filled=True,
            size=85,
            stroke="white",
            strokeWidth=1,
        ).encode(
            x=x,
            y="Amplitude:Q",
            color=alt.condition(
                alt.datum.Exceeded,
                alt.value("#dc2626"),
                alt.value("#64748b"),
            ),
            tooltip=[
                alt.Tooltip(
                    "Feature:N",
                    title="분석 특징",
                ),
                alt.Tooltip(
                    "Target:Q",
                    title="후보 주파수",
                    format=".2f",
                ),
                alt.Tooltip(
                    "Frequency:Q",
                    title="실제 최대점",
                    format=".2f",
                ),
                alt.Tooltip(
                    "Amplitude:Q",
                    title="입력 진폭",
                    format=".6g",
                ),
                alt.Tooltip(
                    "Median:Q",
                    title="정상 중앙값",
                    format=".6g",
                ),
                alt.Tooltip(
                    "P90:Q",
                    title="정상 P90",
                    format=".6g",
                ),
                "RatioLabel:N",
                "Status:N",
            ],
        )

        layers.append(points)

        # 중복 최대점 통합 후 증가 배율 표시
        labels = merge_peak_labels(peaks)

        labels = labels[
            labels["Exceeded"]
        ].copy()

        if not labels.empty:

            # 지나치게 많은 글자가 겹치지 않도록
            # 실제 진폭이 큰 최대점 3개를 우선 표시한다.
            labels = labels.nlargest(
                3,
                "Amplitude",
            )

            text = alt.Chart(
                labels
            ).mark_text(
                color="#dc2626",
                dy=-13,
                fontSize=11,
                fontWeight="bold",
            ).encode(
                x=x,
                y="Amplitude:Q",
                text="Label:N",
                tooltip=[
                    "Label:N",
                    "Frequency:Q",
                    "Amplitude:Q",
                ],
            )

            layers.append(text)

    chart = alt.layer(
        *layers
    ).properties(
        height=330,
    ).configure_view(
        stroke=None
    ).configure_axis(
        labelFontSize=11,
        titleFontSize=12,
    )

    return chart
