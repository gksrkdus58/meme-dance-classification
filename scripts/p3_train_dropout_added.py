from pathlib import Path
import csv
import json
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from p3_train_normalized_mlp import normalize_sequences
from p3_train_dropout_mlp import DropoutMLP, run_epoch


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "dataset_added"
RESULT_DIR = ROOT / "results" / "dropout_added_retrained"
MODEL_DIR = ROOT / "checkpoints"

SEED = 42
BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    with open(
        DATA_DIR / "labels.json",
        encoding="utf-8",
    ) as file:
        labels = json.load(file)

    arrays = {
        name: np.load(
            DATA_DIR / f"{name}.npy",
            allow_pickle=False,
        )
        for name in ("X_train", "y_train", "X_val", "y_val")
    }

    for split in ("train", "val"):
        X = arrays[f"X_{split}"]
        y = arrays[f"y_{split}"]

        if X.ndim != 3 or X.shape[1:] != (30, 99):
            raise ValueError(f"{split} 입력 크기 오류")

        if y.ndim != 1 or len(X) != len(y) or len(y) == 0:
            raise ValueError(f"{split} 데이터 개수 오류")

        if not np.isfinite(X).all():
            raise ValueError(f"{split} 좌표 오류")

        if not np.issubdtype(y.dtype, np.integer):
            raise ValueError(f"{split} 정답 형식 오류")

        if set(y.tolist()) != set(labels.values()):
            raise ValueError(f"{split} 클래스 구성 오류")

    X_train = normalize_sequences(arrays["X_train"])
    X_val = normalize_sequences(arrays["X_val"])
    y_train = arrays["y_train"]
    y_val = arrays["y_val"]

    generator = torch.Generator().manual_seed(SEED)

    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_train),
            torch.from_numpy(y_train.astype(np.int64)),
        ),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=generator,
    )

    val_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_val),
            torch.from_numpy(y_val.astype(np.int64)),
        ),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    model = DropoutMLP(num_classes=len(labels)).cpu()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("실험: 강남스타일 학습 영상 1개 추가")
    print("모델: 기존 정규화 + Dropout 0.3")
    print("학습 데이터:", X_train.shape)
    print("검증 데이터:", X_val.shape)
    print("테스트 데이터는 사용하지 않습니다.\n")

    history = []
    best_acc = -1.0
    best_epoch = 0

    with open(
        RESULT_DIR / "training_history.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "epoch", "train_loss", "train_acc",
                "val_loss", "val_acc",
            ],
        )
        writer.writeheader()

        for epoch in range(1, EPOCHS + 1):
            train_loss, train_acc = run_epoch(
                model, train_loader, criterion, optimizer
            )
            val_loss, val_acc = run_epoch(
                model, val_loader, criterion
            )

            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            }

            history.append(row)
            writer.writerow(row)
            file.flush()

            print(
                f"Epoch {epoch:02d}/{EPOCHS} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Train Acc: {train_acc:.3f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Acc: {val_acc:.3f}"
            )

            if val_acc > best_acc:
                best_acc = val_acc
                best_epoch = epoch

                torch.save(
                    model.state_dict(),
                    RESULT_DIR / "best_mlp.pth",
                )
                torch.save(
                    model.state_dict(),
                    MODEL_DIR / "best_dropout_added_retrained.pth",
                )

    model.load_state_dict(
        torch.load(
            RESULT_DIR / "best_mlp.pth",
            map_location="cpu",
            weights_only=True,
        )
    )
    model.eval()

    with torch.no_grad():
        probabilities = torch.softmax(
            model(torch.from_numpy(X_val)),
            dim=1,
        ).numpy()

    predictions = probabilities.argmax(axis=1)
    confusion = np.zeros(
        (len(labels), len(labels)),
        dtype=np.int64,
    )
    np.add.at(confusion, (y_val, predictions), 1)

    class_names = [
        name for name, _ in sorted(
            labels.items(), key=lambda item: item[1]
        )
    ]

    with open(
        RESULT_DIR / "val_predictions.csv",
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.writer(file)
        writer.writerow(
            ["index", "actual", "predicted"]
            + [f"prob_{name}" for name in class_names]
        )

        for index, (actual, predicted, probs) in enumerate(
            zip(y_val, predictions, probabilities)
        ):
            writer.writerow([
                index,
                class_names[int(actual)],
                class_names[int(predicted)],
                *probs.tolist(),
            ])

    with open(
        RESULT_DIR / "confusion_matrix_val.csv",
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["actual / predicted"] + class_names)

        for name, row in zip(class_names, confusion):
            writer.writerow([name] + row.tolist())

    summary = {
        "experiment": "dropout MLP with one added gangnam video",
        "dataset": DATA_DIR.relative_to(ROOT).as_posix(),
        "input_shape": [30, 99],
        "hidden_layers": [128, 64],
        "dropout": 0.3,
        "normalization": "hip centering and median torso length",
        "labels": labels,
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "train_sequences": len(y_train),
        "val_sequences": len(y_val),
        "best_epoch": best_epoch,
        "best_val_accuracy": best_acc,
        "best_epoch_metrics": history[best_epoch - 1],
        "val_confusion_matrix": confusion.tolist(),
        "torch_version": str(torch.__version__),
        "device": "cpu",
    }

    with open(
        RESULT_DIR / "summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary, file, indent=2, ensure_ascii=False
        )

    print("\n추가 영상 학습 완료")
    print(f"최고 검증 정확도: {best_acc:.3f}")
    print(f"최고 모델의 학습 회차: {best_epoch}")
    print("혼동 행렬 순서:", class_names)
    print(confusion)
    print("결과 폴더: results/dropout_added_retrained")


if __name__ == "__main__":
    main()