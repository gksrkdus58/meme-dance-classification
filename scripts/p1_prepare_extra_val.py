from pathlib import Path
from importlib import import_module
import json
import unicodedata

import numpy as np

from p1_create_raw_keypoints import extract


ROOT = Path(__file__).resolve().parents[1]

VIDEO_DIR = ROOT / "data" / "extra_val_videos"
RAW_DIR = ROOT / "data" / "extra_val_keypoints"
OUT_DIR = ROOT / "data" / "processed" / "extra_val"

post_processing = import_module("p1_2_post_processing")

VIDEOS = {
    "floss": "플로스_추가검증.MOV",
    "take_1": "L을가져가_추가검증.MOV",
}


def normalize_name(name):
    return unicodedata.normalize("NFC", name).casefold()


def find_video(filename):
    matches = [
        path
        for path in VIDEO_DIR.iterdir()
        if path.is_file()
        and normalize_name(path.name) == normalize_name(filename)
    ]

    if len(matches) != 1:
        raise FileNotFoundError(
            f"파일을 확인해주세요: {VIDEO_DIR / filename}"
        )

    return matches[0]


def main():
    if not VIDEO_DIR.is_dir():
        raise FileNotFoundError(
            f"먼저 영상 폴더를 만들어주세요: {VIDEO_DIR}"
        )

    paths = {
        class_name: find_video(filename)
        for class_name, filename in VIDEOS.items()
    }

    records = []

    for class_name, video in paths.items():
        print(f"\n처리 중: {class_name}/{video.name}")

        raw_path = (
            RAW_DIR / class_name / f"{video.stem}.npz"
        )
        raw_path.parent.mkdir(parents=True, exist_ok=True)

        extract(video, raw_path)

        motion, visibility, fps = (
            post_processing.load_raw_keypoints(raw_path)
        )

        corrected = post_processing.correct_height(motion)

        output = OUT_DIR / class_name
        output.mkdir(parents=True, exist_ok=True)

        motion_path = output / f"{video.stem}_target.npy"
        csv_path = output / f"{video.stem}_target.csv"

        np.save(motion_path, corrected)

        post_processing.export_unity_csv(
            corrected,
            visibility,
            csv_path,
        )

        records.append({
            "class": class_name,
            "role": "additional_validation",
            "video": video.relative_to(ROOT).as_posix(),
            "keypoints": motion_path.relative_to(ROOT).as_posix(),
            "frames": len(corrected),
            "fps": fps,
        })

        print(
            f"완료: {class_name}, "
            f"{len(corrected)}프레임, {fps:g}fps"
        )

    with open(
        OUT_DIR / "manifest.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            records,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("\n추가 검증 영상 2개 준비 완료")
    print("기존 학습·검증·테스트 데이터는 변경하지 않았습니다.")
    print("저장 위치: data/processed/extra_val")


if __name__ == "__main__":
    main()