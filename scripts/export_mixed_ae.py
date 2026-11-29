"""선정 혼합 AE의 실험용 배포 패키지 생성."""

from pathlib import Path
import hashlib
import json
import shutil
import tempfile

from vibration.mixed_ae_inference import (
    MixedAEInference,
    METHOD,
    SUPPORTED_DATES,
    SUPPORTED_RPMS,
    DEFAULT_ROOT,
)


ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "artifacts" / "mixed_ae"


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def export_bundle():

    if TARGET.exists():
        raise FileExistsError(
            "기존 배포 패키지는 덮어쓰지 않습니다."
        )

    TARGET.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest = {
        "schema_version": 1,
        "method": METHOD,
        "normalization": "per_frequency",
        "score_method": "normalized_mse",
        "threshold_method": "Q95",
        "evaluation_status": "exploratory_only",
        "approved_for_production": False,
        "run_independence_verified": False,
        "test_previously_examined": True,
        "datasets": [],
        "files": {},
    }

    with tempfile.TemporaryDirectory(
        dir=TARGET.parent
    ) as temporary:

        bundle = Path(temporary) / "mixed_ae"
        bundle.mkdir()

        for date in SUPPORTED_DATES:
            for rpm in SUPPORTED_RPMS:

                original = MixedAEInference(
                    date, rpm
                )

                source = (
                    DEFAULT_ROOT / date / f"{rpm}rpm"
                )

                destination = (
                    bundle / date / f"{rpm}rpm"
                )

                model_dir = destination / METHOD
                model_dir.mkdir(parents=True)

                # 기존 가중치 및 정규화 파일을
                # 수정하지 않고 그대로 복사
                for name in (
                    "autoencoder.pt",
                    "normalization.npz",
                ):

                    src = source / METHOD / name
                    dst = model_dir / name

                    before = sha256(src)

                    shutil.copyfile(src, dst)

                    if (
                        sha256(dst) != before
                        or sha256(src) != before
                    ):
                        raise ValueError(
                            "저장 파일 무결성 불일치"
                        )

                # 필요한 설정만 허용 목록으로 저장
                metadata = {
                    "date": date,
                    "rpm": rpm,
                    "threshold_method": "Q95",
                    "score_method": "normalized_mse",
                    "thresholds": {
                        METHOD: original.threshold
                    },
                    "evaluation_status":
                        "exploratory_only",
                    "approved_for_production": False,
                    "run_independence_verified": False,
                    "test_previously_examined": True,
                }

                metadata_path = (
                    destination
                    / "experiment_metadata.json"
                )

                metadata_path.write_text(
                    json.dumps(
                        metadata,
                        ensure_ascii=False,
                        indent=2,
                        allow_nan=False,
                    ) + "\n",
                    encoding="utf-8",
                )

                # 배포 패키지만으로 모델 로딩 확인
                exported = MixedAEInference(
                    date,
                    rpm,
                    model_root=bundle,
                )

                if exported.threshold != original.threshold:
                    raise ValueError(
                        "배포 임계값 불일치"
                    )

                manifest["datasets"].append({
                    "date": date,
                    "rpm": rpm,
                    "threshold": original.threshold,
                })

                for path in (
                    model_dir / "autoencoder.pt",
                    model_dir / "normalization.npz",
                    metadata_path,
                ):

                    relative = path.relative_to(
                        bundle
                    ).as_posix()

                    manifest["files"][relative] = (
                        sha256(path)
                    )

                print(
                    date,
                    rpm,
                    f"threshold={original.threshold:.10f}",
                    "EXPORT PASS",
                )

        assert len(manifest["datasets"]) == 9
        assert len(manifest["files"]) == 27

        manifest_path = bundle / "manifest.json"

        manifest_path.write_text(
            json.dumps(
                manifest,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            ) + "\n",
            encoding="utf-8",
        )

        files = [
            p for p in bundle.rglob("*")
            if p.is_file()
        ]

        assert len(files) == 28

        assert not any(
            p.suffix.lower() == ".mat"
            for p in files
        )

        for relative, expected in manifest["files"].items():

            if sha256(bundle / relative) != expected:
                raise ValueError(
                    "최종 파일 해시 불일치"
                )

        # 검증을 모두 통과한 경우에만 배포 경로 생성
        bundle.rename(TARGET)

    print("\n===== Export summary =====")

    print("Model sets: 9/9")
    print("Verified artifacts: 27/27")
    print("Total files: 28")
    print("MAT files: 0")
    print("Manifest SHA256:", sha256(
        TARGET / "manifest.json"
    ))
    print("Retraining: NONE")
    print("Threshold modification: NONE")
    print("Production approval: FALSE")
    print("Export verification: PASS")


if __name__ == "__main__":
    export_bundle()
