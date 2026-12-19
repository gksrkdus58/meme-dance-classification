from pathlib import Path
import csv
import json
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from p3_train_normalized_mlp import normalize_sequences, load_data


ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "results" / "dropout_mlp"
MODEL_DIR = ROOT / "checkpoints"

SEED = 42
BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001
DROPOUT = 0.3


class DropoutMLP(nn.Module):
    def __init__(self, input_size=30 * 99, num_classes=3):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.network(x)


def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_correct = 0
    total_count = 0

    with torch.set_grad_enabled(training):
        for X, y in loader:
            if training:
                optimizer.zero_grad()

            logits = model(X)
            loss = criterion(logits, y)

            if training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * len(y)
            total_correct += (
                logits.argmax(dim=1) == y
            ).sum().item()
            total_count += len(y)

    return (
        total_loss / total_count,
        total_correct / total_count,
    )


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    arrays, labels = load_data()

    X_train = normalize_sequences(arrays["X_train"])
    X_val = normalize_sequences(arrays["X_val"])
    y_train = arrays["y_train"]
    y_val = arrays["y_val"]

    train_dataset = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(y_train.astype(np.int64)),
    )
    val_dataset = TensorDataset(
        torch.from_numpy(X_val),
        torch.from_numpy(y_val.astype(np.int64)),
    )

    generator = torch.Generator().manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    model = DropoutMLP(
        num_classes=len(labels),
    ).cpu()

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("실험: 1초 정규화 MLP + Dropout")
    print(f"Dropout 비율: {DROPOUT}")
    print("학습 데이터:", X_train.shape)
    print("검증 데이터:", X_val.shape)
    print("테스트 데이터는 사용하지 않습니다.\n")

    history = []
    best_val_acc = -1.0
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
                "epoch",
                "train_loss",
                "train_acc",
                "val_loss",
                "val_acc",
            ],
        )
        writer.writeheader()

        for epoch in range(1, EPOCHS + 1):
            train_loss, train_acc = run_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
            )
            val_loss, val_acc = run_epoch(
                model,
                val_loader,
                criterion,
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

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch = epoch

                torch.save(
                    model.state_dict(),
                    RESULT_DIR / "best_mlp.pth",
                )
                torch.save(
                    model.state_dict(),
                    MODEL_DIR / "best_dropout_mlp.pth",
                )

    # 저장된 최고 모델로 검증 예측을 남긴다.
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
        name
        for name, _ in sorted(
            labels.items(),
            key=lambda item: item[1],
        )
    ]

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

    summary = {
        "experiment": "normalized MLP with dropout",
        "input_shape": [30, 99],
        "hidden_layers": [128, 64],
        "dropout": DROPOUT,
        "labels": labels,
        "normalization": {
            "center": "per-frame midpoint of joints 23 and 24",
            "scale": (
                "per-sequence median distance between "
                "hip midpoint and shoulder midpoint"
            ),
        },
        "class_weights": None,
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "train_sequences": len(train_dataset),
        "val_sequences": len(val_dataset),
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_acc,
        "best_epoch_metrics": history[best_epoch - 1],
        "val_confusion_matrix": confusion.tolist(),
        "parameter_count": sum(
            parameter.numel()
            for parameter in model.parameters()
        ),
        "torch_version": str(torch.__version__),
        "device": "cpu",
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

    print("\nDropout 모델 학습 완료")
    print(f"최고 검증 정확도: {best_val_acc:.3f}")
    print(f"최고 모델의 학습 회차: {best_epoch}")
    print("\n검증 혼동 행렬")
    print("행: 실제 / 열: 예측")
    print("클래스 순서:", class_names)
    print(confusion)
    print("\n결과 폴더: results/dropout_mlp")
    print("모델: checkpoints/best_dropout_mlp.pth")


if __name__ == "__main__":
    main()