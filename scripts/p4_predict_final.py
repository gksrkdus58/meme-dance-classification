from pathlib import Path
import argparse
import csv
import hashlib
import json
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from p3_train_dropout_mlp import DropoutMLP
from p3_train_normalized_mlp import normalize_sequences


MODEL_PATH = ROOT / "checkpoints" / "best_dropout_added.pth"
LABEL_PATH = ROOT / "data" / "dataset_added" / "labels.json"

INPUT_DIR = ROOT / "data" / "processed" / "test"
RESULT_DIR = ROOT / "results" / "demo_final"
UNITY_DIR = ROOT / "data" / "output" / "demo_final"

SEQ_LENGTH = 30
STRIDE = 15
FPS = 30

DISPLAY_NAMES = {
    "floss": "플로스",
    "gangnam": "강남스타일",
    "take_1": "L을 가져가",
}


def load_motion(path):
    motion = np.load(path, allow_pickle=False)

    if motion.ndim != 3 or motion.shape[1:] != (33, 3):
        raise ValueError(f"좌표 형식 오류: {path}")

    if not np.isfinite(motion).all():
        raise ValueError(f"좌표에 NaN 또는 Inf가 있습니다: {path}")

    return motion.astype(np.float32)


def create_sequences(motion):
    starts = list(
        range(0, len(motion) - SEQ_LENGTH + 1, STRIDE)
    )

    if not starts:
        raise ValueError("영상이 30프레임보다 짧습니다.")

    sequences = np.stack([
        motion[start:start + SEQ_LENGTH].reshape(
            SEQ_LENGTH, 99
        )
        for start in starts
    ]).astype(np.float32)

    return sequences, starts


def save_records(path, records):
    if not records:
        raise ValueError(f"저장할 결과가 없습니다: {path}")

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0]),
        )
        writer.writeheader()
        writer.writerows(records)


def save_matrix(path, matrix, class_names):
    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.writer(file)

        writer.writerow(
            ["실제 행동 / 예측 행동"]
            + [DISPLAY_NAMES[name] for name in class_names]
        )

        for name, row in zip(class_names, matrix):
            writer.writerow(
                [DISPLAY_NAMES[name]] + row.tolist()
            )


def export_unity_csv(motion, path):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(file)

        # Unity에서 읽는 열 이름은 유지합니다.
        writer.writerow([
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility",
        ])

        for frame, pose in enumerate(motion):
            for landmark, position in enumerate(pose):
                writer.writerow([
                    frame,
                    landmark,
                    float(position[0]),
                    float(position[1]),
                    float(position[2]),
                    1.0,
                ])


def main():
    parser = argparse.ArgumentParser(
        description="최종 모델 예측 및 Unity용 CSV 생성"
    )
    parser.add_argument(
        "--view",
        choices=sorted(DISPLAY_NAMES),
        help="결과를 확인한 뒤 재생할 행동",
    )
    args = parser.parse_args()

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"모델 파일이 없습니다: {MODEL_PATH}"
        )

    with LABEL_PATH.open(encoding="utf-8") as file:
        labels = json.load(file)

    if sorted(labels.values()) != list(range(len(labels))):
        raise ValueError(
            "클래스 번호가 0부터 연속된 정수인지 확인하세요."
        )

    if set(labels) != set(DISPLAY_NAMES):
        raise ValueError(
            f"예상과 다른 클래스가 있습니다: {labels}"
        )

    class_names = [
        name
        for name, _ in sorted(
            labels.items(),
            key=lambda item: item[1],
        )
    ]

    # 실행 전에 입력 파일을 확인합니다.
    inputs = []

    for actual in class_names:
        paths = sorted(
            (INPUT_DIR / actual).glob("*_target.npy")
        )

        if len(paths) != 1:
            raise ValueError(
                f"{actual}: 테스트 파일이 1개여야 합니다. "
                f"현재 {len(paths)}개입니다."
            )

        path = paths[0]
        motion = load_motion(path)
        inputs.append((actual, path, motion))

    model = DropoutMLP(
        num_classes=len(labels)
    ).cpu()

    state = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(state)

    # 예측할 때는 Dropout을 끕니다.
    model.eval()

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    UNITY_DIR.mkdir(parents=True, exist_ok=True)

    video_matrix = np.zeros(
        (len(labels), len(labels)),
        dtype=np.int64,
    )
    window_matrix = np.zeros_like(video_matrix)

    video_records = []
    window_records = []
    view_data = None

    print("사용 모델:", MODEL_PATH.name)
    print("기존 테스트 영상 재평가 및 데모 자료 생성")
    print("학습 때와 같은 좌표 정규화를 적용합니다.")
    print("Unity CSV 재생 속도: 30fps\n")

    for actual, path, motion in inputs:
        sequences, starts = create_sequences(motion)

        normalized = np.ascontiguousarray(
            normalize_sequences(sequences),
            dtype=np.float32,
        )

        if not np.isfinite(normalized).all():
            raise ValueError(
                f"정규화 결과에 잘못된 좌표가 있습니다: {path}"
            )

        with torch.inference_mode():
            probabilities = torch.softmax(
                model(torch.from_numpy(normalized)),
                dim=1,
            ).numpy()

        window_predictions = probabilities.argmax(axis=1)
        average = probabilities.mean(axis=0)

        actual_id = labels[actual]
        predicted_id = int(average.argmax())
        predicted = class_names[predicted_id]
        correct = predicted_id == actual_id

        video_matrix[actual_id, predicted_id] += 1

        # 시퀀스별 예측 결과를 기록합니다.
        for index, window_id in enumerate(window_predictions):
            window_id = int(window_id)

            window_matrix[
                actual_id,
                window_id,
            ] += 1

            row = {
                "file": path.relative_to(ROOT).as_posix(),
                "window_index": index,
                "start_frame": starts[index],
                "end_frame_exclusive": (
                    starts[index] + SEQ_LENGTH
                ),
                "start_seconds": starts[index] / FPS,
                "end_seconds": (
                    starts[index] + SEQ_LENGTH
                ) / FPS,
                "actual": actual,
                "predicted": class_names[window_id],
                "correct": window_id == actual_id,
            }

            for class_id, name in enumerate(class_names):
                row[f"prob_{name}"] = float(
                    probabilities[index, class_id]
                )

            window_records.append(row)

        # Unity에는 높이 보정된 좌표를 내보냅니다.
        # 모델 입력용 몸 크기 정규화는 적용하지 않습니다.
        unity_path = UNITY_DIR / f"{actual}_motion.csv"
        export_unity_csv(motion, unity_path)

        record = {
            "file": path.relative_to(ROOT).as_posix(),
            "actual": actual,
            "actual_display": DISPLAY_NAMES[actual],
            "predicted": predicted,
            "predicted_display": DISPLAY_NAMES[predicted],
            "correct": correct,
            "frames": len(motion),
            "fps": FPS,
            "windows": len(sequences),
            "unity_csv": unity_path.relative_to(ROOT).as_posix(),
        }

        for class_id, name in enumerate(class_names):
            record[f"prob_{name}"] = float(
                average[class_id]
            )

        video_records.append(record)

        # 화면 표시와 편집에 사용할 영상 전체 예측 결과입니다.
        metadata = {
            "actual": actual,
            "actual_display": DISPLAY_NAMES[actual],
            "whole_video_prediction": predicted,
            "prediction_display": DISPLAY_NAMES[predicted],
            "correct": correct,
            "fps": FPS,
            "frames": len(motion),
            "aggregation": "시퀀스별 예측 확률의 평균",
            "probabilities": {
                name: float(average[class_id])
                for class_id, name in enumerate(class_names)
            },
            "visibility_note": (
                "NPY에 원래 검출 신뢰도가 없어 "
                "CSV의 visibility는 1.0으로 저장했습니다."
            ),
        }

        metadata_path = (
            UNITY_DIR / f"{actual}_prediction.json"
        )

        with metadata_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                metadata,
                file,
                indent=2,
                ensure_ascii=False,
            )

        print("실제 행동:", DISPLAY_NAMES[actual])
        print("예측 행동:", DISPLAY_NAMES[predicted])
        print("결과:", "정답" if correct else "오답")

        for class_id, name in enumerate(class_names):
            print(
                f"  {DISPLAY_NAMES[name]}: "
                f"{average[class_id]:.1%}"
            )

        print(
            "Unity CSV:",
            unity_path.relative_to(ROOT),
        )
        print()

        if args.view == actual:
            view_data = (
                motion,
                DISPLAY_NAMES[actual],
                DISPLAY_NAMES[predicted],
                float(average[predicted_id]),
            )

    save_records(
        RESULT_DIR / "video_predictions.csv",
        video_records,
    )
    save_records(
        RESULT_DIR / "window_predictions.csv",
        window_records,
    )

    save_matrix(
        RESULT_DIR / "confusion_matrix_video.csv",
        video_matrix,
        class_names,
    )
    save_matrix(
        RESULT_DIR / "confusion_matrix_window.csv",
        window_matrix,
        class_names,
    )

    video_correct = int(np.trace(video_matrix))
    video_total = int(video_matrix.sum())

    window_correct = int(np.trace(window_matrix))
    window_total = int(window_matrix.sum())

    summary = {
        "model": MODEL_PATH.relative_to(ROOT).as_posix(),
        "model_sha256": hashlib.sha256(
            MODEL_PATH.read_bytes()
        ).hexdigest(),
        "evaluation": "이미 확인한 기존 테스트 영상 재평가",
        "labels": labels,
        "sequence_length": SEQ_LENGTH,
        "stride": STRIDE,
        "fps": FPS,
        "video_aggregation": "시퀀스별 예측 확률의 평균",
        "video_correct": video_correct,
        "video_total": video_total,
        "video_accuracy": video_correct / video_total,
        "window_correct": window_correct,
        "window_total": window_total,
        "window_accuracy": window_correct / window_total,
        "video_confusion_matrix": video_matrix.tolist(),
        "window_confusion_matrix": window_matrix.tolist(),
        "unity_directory": (
            UNITY_DIR.relative_to(ROOT).as_posix()
        ),
    }

    with (RESULT_DIR / "summary.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("데모 자료 생성 완료")
    print(
        f"영상 단위 정답: {video_correct}/{video_total} "
        f"({video_correct / video_total:.1%})"
    )
    print(
        f"시퀀스 단위 정답: {window_correct}/{window_total} "
        f"({window_correct / window_total:.1%})"
    )
    print("Unity CSV: data/output/demo_final")
    print("평가 결과: results/demo_final")
    print("이번 평가는 이미 확인한 테스트 영상 3개를 사용했습니다.")

    if view_data is not None:
        from utils.viser_test import PoseViser

        motion, actual, predicted, probability = view_data
        vis = PoseViser(fps=FPS)

        vis.server.gui.add_text(
            "실제 행동",
            initial_value=actual,
            disabled=True,
        )
        vis.server.gui.add_text(
            "영상 전체 예측",
            initial_value=predicted,
            disabled=True,
        )
        vis.server.gui.add_number(
            "평균 예측 확률",
            initial_value=probability,
            disabled=True,
        )

        vis.play_sequence(motion)


if __name__ == "__main__":
    main()