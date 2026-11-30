"""Build exploratory vibration references using mixed AE train files only."""

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

from scripts.analyze_fault_signatures import (
    analyze_signal,
    peak_component,
)
from vibration.web_inference import preview_mat

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SOURCE = ROOT / "outputs/experimental_normal1_training"

OUT = Path.home() / "fault-reference-v1"

METHOD = "C_mixed_per_frequency"
DATES = ("20260912", "20260916", "20260919")
RPMS = (900, 1200, 1800)
BAND = (1800., 2800.)


def describe(values):
    values = np.asarray(values, dtype=np.float64)

    if not np.isfinite(values).all():
        raise ValueError("Non-finite reference values")

    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p10": float(np.percentile(values, 10)),
        "p90": float(np.percentile(values, 90)),
    }


def collect_train_files(date, rpm):

    df = pd.read_csv(
        SOURCE / date / f"{rpm}rpm" / "split.csv",
        dtype={"date": str},
    )

    df = df[df["method"] == METHOD].copy()

    if df.empty:
        raise ValueError("Mixed AE split not found")

    df["resolved"] = df["file"].map(
        lambda p: (ROOT / p).resolve()
    )

    if df["resolved"].duplicated().any():
        raise ValueError("Duplicate file in model split")

    if not (
        (df["date"] == date)
        & (df["rpm"] == rpm)
    ).all():
        raise ValueError("Date/RPM mismatch")

    train = df[df["split"] == "train"].copy()

    expected = {"Normal1": 10, "Normal2": 10}

    if train["condition"].value_counts().to_dict() != expected:
        raise ValueError("Unexpected normal train composition")

    other = df[df["split"].isin(["validation", "test"])]

    if set(train["resolved"]) & set(other["resolved"]):
        raise ValueError("Train leakage detected")

    for row in train.itertuples():
        path = row.resolved

        expected_folder = (
            DATA / date / f"{date}_{rpm}RPM"
            / row.condition / "Vib"
        ).resolve()

        if path.parent != expected_folder:
            raise ValueError("Unexpected normal file location")

        if not path.is_file():
            raise FileNotFoundError(path)

    return train


def analyze_file(path, rpm):

    raw = path.read_bytes()
    preview = preview_mat(raw)

    result = analyze_signal(
        preview["signal"],
        preview["fs"],
        rpm,
        envelope_band=BAND,
        order_tolerance=1.,
        trim_seconds=.1,
    )

    fr = rpm / 60

    values = {}

    # 회전 주파수 및 고조파
    for h in (1, 2, 3):

        _, amp = peak_component(
            result["frequency"],
            result["amplitude"],
            fr * h,
            1.,
        )

        values[f"rotation_{h}x"] = amp

    # 외륜 결함 후보 주파수 및 고조파
    for h in range(1, 6):

        _, amp = peak_component(
            result["envelope_frequency"],
            result["envelope_amplitude"],
            5.25 * fr * h,
            0.125 * fr,
        )

        values[f"or_h{h}"] = amp

    # 내륜 결함 후보 주파수
    for h in (1, 2):

        _, amp = peak_component(
            result["envelope_frequency"],
            result["envelope_amplitude"],
            7.8178 * fr * h,
            2.,
        )

        values[f"ir_h{h}"] = amp

    # 공통 물리적 특징
    for name in (
        "rms_ac",
        "peak_ac",
        "envelope_rms_ac",
        "energy_low",
        "energy_mid",
        "energy_high",
    ):
        values[name] = result["features"][name]

    return result, values, hashlib.sha256(raw).hexdigest()


def main():

    if OUT.exists():
        raise FileExistsError(
            f"Output already exists: {OUT}"
        )

    prepared = {
        (date, rpm): collect_train_files(date, rpm)
        for date in DATES
        for rpm in RPMS
    }

    OUT.mkdir(parents=True)

    manifest = {
        "method": METHOD,
        "reference_source": "normal_train_only",
        "exploratory_only": True,
        "diagnosis_approved": False,
        "run_independence_verified": False,
        "channel": "CH3",
        "fs": 25600,
        "samples": 65536,
        "envelope_band_hz": list(BAND),
        "trim_seconds": .1,
        "conditions": [],
    }

    for (date, rpm), train in prepared.items():

        spectra = []
        envelopes = []
        features = []
        hashes = []

        for row in train.itertuples():

            result, values, digest = analyze_file(
                row.resolved, rpm
            )

            if spectra:
                if not np.array_equal(
                    frequency, result["frequency"]
                ):
                    raise ValueError("FFT grid mismatch")

                if not np.array_equal(
                    envelope_frequency,
                    result["envelope_frequency"],
                ):
                    raise ValueError("Envelope grid mismatch")

            frequency = result["frequency"]

            envelope_frequency = result[
                "envelope_frequency"
            ]

            spectra.append(result["amplitude"])

            envelopes.append(
                result["envelope_amplitude"]
            )

            features.append(values)
            hashes.append(digest)

        if len(set(hashes)) != 20:
            raise ValueError("Duplicate normal file content")

        spectra = np.stack(spectra)
        envelopes = np.stack(envelopes)

        folder = OUT / date / f"{rpm}rpm"
        folder.mkdir(parents=True)

        np.savez_compressed(
            folder / "reference.npz",

            frequency=frequency,
            fft_mean=spectra.mean(axis=0),
            fft_p10=np.percentile(spectra, 10, axis=0),
            fft_p90=np.percentile(spectra, 90, axis=0),

            envelope_frequency=envelope_frequency,
            envelope_mean=envelopes.mean(axis=0),
            envelope_p10=np.percentile(
                envelopes, 10, axis=0
            ),
            envelope_p90=np.percentile(
                envelopes, 90, axis=0
            ),
        )

        metadata = {
            "date": date,
            "rpm": rpm,
            "normal1_n": 10,
            "normal2_n": 10,
            "normal_count": 20,
            "features": {
                key: describe([
                    row[key] for row in features
                ])
                for key in features[0]
            },
            "train_sha256": hashes,
        }

        (folder / "reference.json").write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )

        manifest["conditions"].append({
            "date": date,
            "rpm": rpm,
            "normal_count": 20,
        })

        print(
            f"[OK] {date} / {rpm} RPM"
            " | Normal1=10 | Normal2=10"
            " | Reference generated",
            flush=True,
        )

    manifest["completed"] = True

    (OUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("\n===== Reference generation complete =====")
    print("Conditions:", len(manifest["conditions"]))
    print("Normal train files: 180")
    print("Validation/test files used: 0")
    print("Output:", OUT)
    print("Model retraining: NONE")
    print("Threshold modification: NONE")


if __name__ == "__main__":
    main()
