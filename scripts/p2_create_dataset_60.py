from pathlib import Path
import json
import unicodedata

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "data" / "processed" / "train_val"
OUTPUT_DIR = ROOT / "data" / "dataset_60"

SEQ_LENGTH = 60
STRIDE = 15

VAL_FILES = {
    "floss": "플로스1_target.npy",
    "gangnam": "강남스타일2_target.npy",
    "take_1": "L을 가져가1_target.npy",
}


def normalize_name(name):
    return unicodedata.normalize("NFC", name)


def build_dataset():
    samples = {"train": [], "val": []}
    targets = {"train": [], "val": []}
    sequence_records = {"train": [], "val": []}
    video_records = []

    labels = {
        name: index
        for index, name in enumerate(sorted(VAL_FILES))
    }

    for class_name, label in labels.items():
        class_dir = INPUT_DIR / class_name
        paths = sorted(class_dir.glob("*_target.npy"))

        if len(paths) != 4:
            raise ValueError(
                f"{class_name}: 파일이 4개여야 합니다. "
                f"현재 {len(paths)}개"
            )

        val_paths = [
            path for path in paths
            if normalize_name(path.name)
            == normalize_name(VAL_FILES[class_name])
        ]

        if len(val_paths) != 1:
            raise ValueError(
                f"검증 파일을 확인해주세요: {class_name}"
            )

        print(f"\n[{class_name}]")

        for path in paths:
            split = "val" if path == val_paths[0] else "train"
            motion = np.load(path, allow_pickle=False)

            if (
                motion.ndim != 3
                or motion.shape[1:] != (33, 3)
                or not np.isfinite(motion).all()
            ):
                raise ValueError(f"좌표 오류: {path}")

            starts = list(range(
                0,
                len(motion) - SEQ_LENGTH + 1,
                STRIDE,
            ))

            if not starts:
                raise ValueError(
                    f"60프레임보다 짧습니다: {path.name}"
                )

            source = path.relative_to(ROOT).as_posix()

            for start in starts:
                index = len(samples[split])

                samples[split].append(
                    motion[start:start + SEQ_LENGTH].reshape(
                        SEQ_LENGTH, 99
                    )
                )
                targets[split].append(label)

                sequence_records[split].append({
                    "index": index,
                    "source": source,
                    "start_frame": start,
                    "end_frame_exclusive": start + SEQ_LENGTH,
                })

            video_records.append({
                "source": source,
                "class": class_name,
                "label": label,
                "split": split,
                "frames": len(motion),
                "sequences": len(starts),
            })

            print(
                f"{split}: {path.name} "
                f"→ {len(starts)}개 시퀀스"
            )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for split in ("train", "val"):
        X = np.asarray(samples[split], dtype=np.float32)
        y = np.asarray(targets[split], dtype=np.int64)

        np.save(OUTPUT_DIR / f"X_{split}.npy", X)
        np.save(OUTPUT_DIR / f"y_{split}.npy", y)

        print(f"\nX_{split}: {X.shape}")
        print(f"y_{split}: {y.shape}")

    with open(
        OUTPUT_DIR / "labels.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(labels, file, indent=2, ensure_ascii=False)

    manifest = {
        "seq_length": SEQ_LENGTH,
        "stride": STRIDE,
        "labels": labels,
        "videos": video_records,
        "sequences": sequence_records,
    }

    with open(
        OUTPUT_DIR / "split_manifest.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(manifest, file, indent=2, ensure_ascii=False)

    print("\n2초 데이터셋 생성 완료")
    print("학습 영상 9개 / 검증 영상 3개")
    print("테스트 데이터는 사용하지 않았습니다.")


if __name__ == "__main__":
    build_dataset()