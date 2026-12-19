from pathlib import Path
import csv
import json

import numpy as np
import torch

from p3_train_mlp import ActionMLP
from p3_train_dropout_mlp import DropoutMLP
from p3_train_normalized_mlp import normalize_sequences


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "dataset"
EXTRA_DIR = ROOT / "data" / "processed" / "extra_val"
RESULT_DIR = ROOT / "results" / "validation_comparison"

MODELS = [
    (
        "normalized",
        ActionMLP,
        ROOT / "checkpoints" / "best_normalized_mlp.pth",
    ),
    (
        "dropout",
        DropoutMLP,
        ROOT / "checkpoints" / "best_dropout_mlp.pth",
    ),
    (
        "dropout_added",
        DropoutMLP,
        ROOT / "checkpoints" / "best_dropout_added.pth",
    ),
]

DISPLAY_NAMES = {
    "floss": "플로스",
    "gangnam": "강남스타일",
    "take_1": "L을 가져가",
}


def create_sequences(path):
    motion = np.load(path, allow_pickle=False)

    if (
        motion.ndim != 3
        or motion.shape[1:] != (33, 3)
        or not np.isfinite(motion).all()
    ):
        raise ValueError(f"좌표 오류: {path}")

    sequences = [
        motion[start:start + 30].reshape(30, 99)
        for start in range(0, len(motion) - 30 + 1, 15)
    ]

    if not sequences:
        raise ValueError(f"영상이 너무 짧습니다: {path}")

    return np.asarray(sequences, dtype=np.float32)


def load_validation_videos():
    with open(
        DATA_DIR / "labels.json",
        encoding="utf-8",
    ) as file:
        labels = json.load(file)

    with open(
        DATA_DIR / "split_manifest.json",
        encoding="utf-8",
    ) as file:
        manifest = json.load(file)

    X_val = np.load(
        DATA_DIR / "X_val.npy",
        allow_pickle=False,
    )
    y_val = np.load(
        DATA_DIR / "y_val.npy",
        allow_pickle=False,
    )

    videos = []

    # 기존 검증 영상의 시퀀스를 출처별로 묶는다.
    groups = {}

    for record in manifest["sequences"]["val"]:
        groups.setdefault(
            record["source"], []
        ).append(record["index"])

    for source, indices in groups.items():
        indices = np.asarray(indices, dtype=np.int64)
        ids = np.unique(y_val[indices])

        if len(ids) != 1:
            raise ValueError(f"영상 정답이 섞여 있음: {source}")

        actual = next(
            name for name, index in labels.items()
            if index == int(ids[0])
        )

        videos.append({
            "source": source,
            "group": "original",
            "actual": actual,
            "X": X_val[indices],
        })

    if len(videos) != 3:
        raise ValueError("기존 검증 영상은 3개여야 합니다.")

    for class_name in ("floss", "take_1"):
        paths = sorted(
            (EXTRA_DIR / class_name).glob("*_target.npy")
        )

        if len(paths) != 1:
            raise ValueError(
                f"{class_name}: 추가 검증 파일이 "
                f"1개여야 합니다. 현재 {len(paths)}개"
            )

        path = paths[0]

        videos.append({
            "source": path.relative_to(ROOT).as_posix(),
            "group": "additional",
            "actual": class_name,
            "X": create_sequences(path),
        })

    # 세 모델에 정확히 같은 정규화 입력을 사용한다.
    for video in videos:
        video["X"] = normalize_sequences(video["X"])

    return labels, videos


def main():
    labels, videos = load_validation_videos()

    class_names = [
        name for name, _ in sorted(
            labels.items(),
            key=lambda item: item[1],
        )
    ]

    for _, _, path in MODELS:
        if not path.is_file():
            raise FileNotFoundError(f"모델 파일이 없음: {path}")

    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    predictions = []
    summaries = []

    print("검증 영상: 기존 3개 + 추가 2개")
    print("학습과 테스트 평가는 실행하지 않습니다.")
    print("영상 전체 예측은 시퀀스 확률의 평균입니다.\n")

    for model_name, model_class, path in MODELS:
        model = model_class(
            num_classes=len(labels)
        ).cpu()

        model.load_state_dict(
            torch.load(
                path,
                map_location="cpu",
                weights_only=True,
            )
        )
        model.eval()

        model_rows = []
        window_correct = 0
        window_total = 0

        print(f"\n===== {model_name} =====")

        for video in videos:
            with torch.no_grad():
                probabilities = torch.softmax(
                    model(torch.from_numpy(video["X"])),
                    dim=1,
                ).numpy()

            average = probabilities.mean(axis=0)
            predicted_id = int(average.argmax())
            predicted = class_names[predicted_id]
            actual = video["actual"]
            actual_id = labels[actual]

            window_predictions = probabilities.argmax(axis=1)
            correct_windows = int(
                (window_predictions == actual_id).sum()
            )

            window_correct += correct_windows
            window_total += len(probabilities)

            row = {
                "model": model_name,
                "group": video["group"],
                "source": video["source"],
                "actual": actual,
                "predicted": predicted,
                "correct": predicted == actual,
                "windows": len(probabilities),
                "correct_windows": correct_windows,
            }

            for index, name in enumerate(class_names):
                row[f"prob_{name}"] = float(average[index])

            predictions.append(row)
            model_rows.append(row)

            group_name = (
                "기존"
                if video["group"] == "original"
                else "추가"
            )

            print(
                f"[{group_name}] "
                f"{DISPLAY_NAMES[actual]} → "
                f"{DISPLAY_NAMES[predicted]} "
                f"({'정답' if row['correct'] else '오답'})"
            )

        original_correct = sum(
            row["correct"] for row in model_rows
            if row["group"] == "original"
        )
        additional_correct = sum(
            row["correct"] for row in model_rows
            if row["group"] == "additional"
        )
        total_correct = original_correct + additional_correct

        # 행동별 영상 수가 다르므로 행동별 정답률 평균도 계산한다.
        per_class = {}

        for name in class_names:
            selected = [
                row for row in model_rows
                if row["actual"] == name
            ]
            per_class[name] = (
                sum(row["correct"] for row in selected)
                / len(selected)
            )

        macro_accuracy = float(
            np.mean(list(per_class.values()))
        )

        summary = {
            "model": model_name,
            "checkpoint": path.relative_to(ROOT).as_posix(),
            "original_correct": original_correct,
            "original_total": 3,
            "additional_correct": additional_correct,
            "additional_total": 2,
            "video_correct": total_correct,
            "video_total": 5,
            "video_accuracy": total_correct / 5,
            "per_class_video_accuracy": per_class,
            "macro_video_accuracy": macro_accuracy,
            "window_correct": window_correct,
            "window_total": window_total,
            "window_accuracy": window_correct / window_total,
        }

        summaries.append(summary)

        print(f"기존 검증: {original_correct}/3")
        print(f"추가 검증: {additional_correct}/2")
        print(f"영상 전체: {total_correct}/5")
        print(f"행동별 영상 정답률 평균: {macro_accuracy:.1%}")

    with open(
        RESULT_DIR / "video_predictions.csv",
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(predictions[0]),
        )
        writer.writeheader()
        writer.writerows(predictions)

    with open(
        RESULT_DIR / "summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            {
                "evaluation": "expanded validation, not final test",
                "models": summaries,
            },
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("\n비교 완료")
    print("저장 위치: results/validation_comparison")


if __name__ == "__main__":
    main()