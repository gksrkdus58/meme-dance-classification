from pathlib import Path
import json
import unicodedata

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "data" / "processed" / "train_val"
OUTPUT_DIR = ROOT / "data" / "dataset"

SEQ_LENGTH = 30
STRIDE = 15

# 검증용 영상은 클래스별 유튜브 영상 1개로 고정한다.
VAL_FILES = {
    "floss": "플로스1_target.npy",
    "gangnam": "강남스타일2_target.npy",
    "take_1": "L을 가져가1_target.npy",
}


def normalize_name(name):
    # 맥에서 한글 파일명을 비교할 때 생기는 차이를 처리한다.
    return unicodedata.normalize("NFC", name)


def load_motion(path):
    motion = np.load(path, allow_pickle=False)

    if motion.ndim != 3 or motion.shape[1:] != (33, 3):
        raise ValueError(
            f"좌표 형식 오류: {path.name}, {motion.shape}"
        )

    if not np.isfinite(motion).all():
        raise ValueError(f"잘못된 좌표가 있음: {path.name}")

    return motion.astype(np.float32)


def create_sequences(motion):
    sequences = []
    starts = []

    for start in range(
        0,
        len(motion) - SEQ_LENGTH + 1,
        STRIDE,
    ):
        clip = motion[start:start + SEQ_LENGTH]
        sequences.append(clip.reshape(SEQ_LENGTH, 99))
        starts.append(start)

    return sequences, starts


def build_dataset():
    if not INPUT_DIR.is_dir():
        raise FileNotFoundError(
            f"보정 데이터 폴더가 없음: {INPUT_DIR}"
        )

    class_dirs = sorted(
        path for path in INPUT_DIR.iterdir()
        if path.is_dir()
    )

    found_classes = {path.name for path in class_dirs}

    if found_classes != set(VAL_FILES):
        raise ValueError(
            f"클래스 폴더를 확인해줘: {found_classes}"
        )

    labels = {
        class_dir.name: index
        for index, class_dir in enumerate(class_dirs)
    }

    samples = {"train": [], "val": []}
    targets = {"train": [], "val": []}
    video_counts = {"train": 0, "val": 0}

    # 영상별 분할과 각 시퀀스의 출처를 기록한다.
    video_records = []
    sequence_records = {"train": [], "val": []}

    for class_dir in class_dirs:
        class_name = class_dir.name
        label = labels[class_name]

        paths = sorted(class_dir.glob("*_target.npy"))

        if len(paths) != 4:
            raise ValueError(
                f"{class_name}: 파일이 4개여야 함. "
                f"현재 {len(paths)}개"
            )

        val_name = normalize_name(VAL_FILES[class_name])

        val_paths = [
            path for path in paths
            if normalize_name(path.name) == val_name
        ]

        if len(val_paths) != 1:
            raise FileNotFoundError(
                f"검증 파일을 찾을 수 없음: "
                f"{class_name}/{VAL_FILES[class_name]}"
            )

        val_path = val_paths[0]

        print(f"\n[{class_name}]")

        for path in paths:
            split = "val" if path == val_path else "train"

            motion = load_motion(path)
            sequences, starts = create_sequences(motion)

            if not sequences:
                raise ValueError(
                    f"30프레임보다 짧은 영상: {path.name}"
                )

            source = path.relative_to(ROOT).as_posix()
            first_index = len(samples[split])

            samples[split].extend(sequences)
            targets[split].extend([label] * len(sequences))
            video_counts[split] += 1

            video_records.append({
                "source": source,
                "class": class_name,
                "label": label,
                "split": split,
                "frames": len(motion),
                "sequences": len(sequences),
            })

            for offset, start in enumerate(starts):
                sequence_records[split].append({
                    "index": first_index + offset,
                    "source": source,
                    "start_frame": start,
                    "end_frame_exclusive": start + SEQ_LENGTH,
                })

            print(
                f"  {split}: {path.name} "
                f"→ {len(sequences)}개 시퀀스"
            )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for split in ("train", "val"):
        X = np.asarray(samples[split], dtype=np.float32)
        y = np.asarray(targets[split], dtype=np.int64)

        if len(X) == 0:
            raise RuntimeError(f"{split} 데이터가 비어 있음")

        np.save(OUTPUT_DIR / f"X_{split}.npy", X)
        np.save(OUTPUT_DIR / f"y_{split}.npy", y)

        print(
            f"\n{split}: 영상 {video_counts[split]}개"
            f"\nX_{split}: {X.shape}"
            f"\ny_{split}: {y.shape}"
        )

    with open(
        OUTPUT_DIR / "labels.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(labels, file, indent=2, ensure_ascii=False)

    manifest = {
        "input": INPUT_DIR.relative_to(ROOT).as_posix(),
        "seq_length": SEQ_LENGTH,
        "stride": STRIDE,
        "features": "height-corrected xyz, 33 joints",
        "labels": labels,
        "videos": video_records,
        "sequences": sequence_records,
    }

    with open(
        OUTPUT_DIR / "split_manifest.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            manifest,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("\n데이터셋 생성 완료")
    print("학습 영상: 9개 / 검증 영상: 3개")
    print("테스트 데이터는 읽거나 포함하지 않았음")
    print("클래스 번호:", labels)


if __name__ == "__main__":
    build_dataset()