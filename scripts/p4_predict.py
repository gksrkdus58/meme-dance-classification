from pathlib import Path
import argparse
import csv
import json
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from p3_train_mlp import ActionMLP
from p3_train_normalized_mlp import normalize_sequences


MODEL_PATH = (
    ROOT / "checkpoints" / "best_normalized_mlp.pth"
)
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"
INPUT_DIR = ROOT / "data" / "processed" / "test"
RESULT_DIR = ROOT / "results" / "test_normalized_mlp"

SEQ_LENGTH = 30
STRIDE = 15

DISPLAY_NAMES = {
    "floss": "플로스",
    "gangnam": "강남스타일",
    "take_1": "L을 가져가",
}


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

    for start in range(
        0,
        len(motion) - SEQ_LENGTH + 1,
        STRIDE,
    ):
        clip = motion[start:start + SEQ_LENGTH]
        sequences.append(clip.reshape(SEQ_LENGTH, 99))

    if not sequences:
        raise ValueError("영상이 30프레임보다 짧습니다.")

    return np.asarray(sequences, dtype=np.float32)


def save_confusion_matrix(matrix, class_names, filename):
    path = RESULT_DIR / filename

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["actual / predicted"] + class_names)

        for name, row in zip(class_names, matrix):
            writer.writerow([name] + row.tolist())


def save_confusion_plot(matrix, class_names, filename, title):
    # 그래프 저장에 실패해도 CSV 평가 결과는 남는다.
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib이 없어 그래프는 생략합니다.")
        return

    fig, ax = plt.subplots(figsize=(6, 5))

    image = ax.imshow(matrix, cmap="Blues", vmin=0)
    fig.colorbar(image, ax=ax)

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)

    threshold = matrix.max() / 2.0

    for row in range(len(class_names)):
        for col in range(len(class_names)):
            ax.text(
                col,
                row,
                str(matrix[row, col]),
                ha="center",
                va="center",
                color=(
                    "white"
                    if matrix[row, col] > threshold
                    else "black"
                ),
            )

    fig.tight_layout()
    fig.savefig(
        RESULT_DIR / filename,
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="정규화 모델로 테스트 영상을 평가합니다."
    )
    parser.add_argument(
        "--view",
        choices=sorted(DISPLAY_NAMES),
        help="평가 후 재생할 행동 이름",
    )
    args = parser.parse_args()

    with open(
        LABEL_PATH,
        encoding="utf-8",
    ) as file:
        labels = json.load(file)

    if sorted(labels.values()) != list(range(len(labels))):
        raise ValueError("클래스 번호를 확인해주세요.")

    class_names = [
        name
        for name, _ in sorted(
            labels.items(),
            key=lambda item: item[1],
        )
    ]

    # 테스트 클래스별 파일이 1개씩 있는지 확인한다.
    test_paths = []

    for class_name in class_names:
        paths = sorted(
            (INPUT_DIR / class_name).glob("*_target.npy")
        )

        if len(paths) != 1:
            raise ValueError(
                f"{class_name}: 테스트 파일이 1개여야 합니다. "
                f"현재 {len(paths)}개"
            )

        test_paths.append((class_name, paths[0]))

    model = ActionMLP(
        input_size=SEQ_LENGTH * 99,
        num_classes=len(labels),
    ).cpu()

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location="cpu",
            weights_only=True,
        )
    )
    model.eval()

    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    video_matrix = np.zeros(
        (len(labels), len(labels)),
        dtype=np.int64,
    )
    window_matrix = np.zeros_like(video_matrix)

    video_records = []
    window_records = []
    view_data = None

    print("사용 모델: best_normalized_mlp.pth")
    print("학습 때와 같은 좌표 정규화를 적용합니다.")
    print("테스트 결과로 재학습하거나 모델을 선택하지 않습니다.\n")

    for actual_label, path in test_paths:
        motion = load_motion(path)

        sequences = create_sequences(motion)

        # 반드시 30프레임 단위로 학습 때와 똑같이 정규화한다.
        normalized = normalize_sequences(sequences)

        with torch.no_grad():
            logits = model(torch.from_numpy(normalized))
            probabilities = torch.softmax(
                logits,
                dim=1,
            ).numpy()

        window_predictions = probabilities.argmax(axis=1)

        # 영상 전체 예측은 시퀀스별 확률의 평균으로 정한다.
        average_probabilities = probabilities.mean(axis=0)
        predicted_id = int(average_probabilities.argmax())

        predicted_label = class_names[predicted_id]
        actual_id = labels[actual_label]
        correct = predicted_id == actual_id

        video_matrix[actual_id, predicted_id] += 1

        for index, predicted_window_id in enumerate(
            window_predictions
        ):
            predicted_window_id = int(predicted_window_id)

            window_matrix[
                actual_id,
                predicted_window_id,
            ] += 1

            window_record = {
                "file": path.relative_to(ROOT).as_posix(),
                "window_index": index,
                "start_frame": index * STRIDE,
                "end_frame_exclusive": (
                    index * STRIDE + SEQ_LENGTH
                ),
                "actual": actual_label,
                "predicted": class_names[predicted_window_id],
                "correct": predicted_window_id == actual_id,
            }

            for class_id, name in enumerate(class_names):
                window_record[f"prob_{name}"] = float(
                    probabilities[index, class_id]
                )

            window_records.append(window_record)

        record = {
            "file": path.relative_to(ROOT).as_posix(),
            "actual": actual_label,
            "predicted": predicted_label,
            "correct": correct,
            "frames": len(motion),
            "windows": len(sequences),
        }

        for class_id, name in enumerate(class_names):
            record[f"prob_{name}"] = float(
                average_probabilities[class_id]
            )

        video_records.append(record)

        actual_name = DISPLAY_NAMES.get(
            actual_label,
            actual_label,
        )
        predicted_name = DISPLAY_NAMES.get(
            predicted_label,
            predicted_label,
        )

        print(f"실제 행동: {actual_name}")
        print(f"예측 행동: {predicted_name}")
        print("결과:", "정답" if correct else "오답")
        print(
            f"프레임: {len(motion)} / "
            f"시퀀스: {len(sequences)}"
        )

        for class_id, name in enumerate(class_names):
            print(
                f"  {DISPLAY_NAMES.get(name, name)}: "
                f"{average_probabilities[class_id]:.3f}"
            )

        print()

        if args.view == actual_label:
            view_data = (
                motion,
                actual_label,
                predicted_label,
                float(average_probabilities[predicted_id]),
            )

    for filename, records in [
        ("video_predictions.csv", video_records),
        ("window_predictions.csv", window_records),
    ]:
        with open(
            RESULT_DIR / filename,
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

    save_confusion_matrix(
        video_matrix,
        class_names,
        "confusion_matrix_video.csv",
    )
    save_confusion_matrix(
        window_matrix,
        class_names,
        "confusion_matrix_window.csv",
    )

    save_confusion_plot(
        video_matrix,
        class_names,
        "confusion_matrix_video.png",
        "Test: video-level predictions",
    )
    save_confusion_plot(
        window_matrix,
        class_names,
        "confusion_matrix_window.png",
        "Test: window-level predictions",
    )

    video_correct = int(np.trace(video_matrix))
    video_total = int(video_matrix.sum())

    window_correct = int(np.trace(window_matrix))
    window_total = int(window_matrix.sum())

    summary = {
        "model": MODEL_PATH.relative_to(ROOT).as_posix(),
        "labels": labels,
        "sequence_length": SEQ_LENGTH,
        "stride": STRIDE,
        "video_aggregation": "mean softmax probabilities",
        "video_correct": video_correct,
        "video_total": video_total,
        "video_accuracy": video_correct / video_total,
        "window_correct": window_correct,
        "window_total": window_total,
        "window_accuracy": window_correct / window_total,
        "video_confusion_matrix": video_matrix.tolist(),
        "window_confusion_matrix": window_matrix.tolist(),
        "note": (
            "Overlapping windows are not independent videos. "
            "Only three test videos were evaluated."
        ),
    }

    with open(
        RESULT_DIR / "summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("테스트 평가 완료")
    print(
        f"영상 단위 정답: {video_correct}/{video_total} "
        f"({video_correct / video_total:.1%})"
    )
    print(
        f"시퀀스 단위 정답: {window_correct}/{window_total} "
        f"({window_correct / window_total:.1%})"
    )
    print("결과 폴더: results/test_normalized_mlp")
    print("테스트 영상이 3개이므로 성능 해석에 주의가 필요합니다.")

    if view_data is not None:
        from utils.viser_test import PoseViser

        motion, actual, predicted, confidence = view_data

        vis = PoseViser(fps=30)

        vis.server.gui.add_text(
            "Actual Action",
            initial_value=actual,
            disabled=True,
        )
        vis.server.gui.add_text(
            "Predicted Action",
            initial_value=predicted,
            disabled=True,
        )
        vis.server.gui.add_number(
            "Mean probability",
            initial_value=confidence,
            disabled=True,
        )

        # 시각화에는 몸 크기를 정규화하기 전 보정 좌표를 사용한다.
        vis.play_sequence(motion)


if __name__ == "__main__":
    main()