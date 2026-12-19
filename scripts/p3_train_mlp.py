from pathlib import Path
import csv
import json
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
RESULT_DIR = ROOT / "results" / "weighted_mlp"

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001
SEED = 42


class ActionMLP(nn.Module):
    def __init__(self, input_size=30 * 99, num_classes=3):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.network(x)


def load_dataset():
    X_train = np.load(
        DATA_DIR / "X_train.npy",
        allow_pickle=False,
    )
    y_train = np.load(
        DATA_DIR / "y_train.npy",
        allow_pickle=False,
    )
    X_val = np.load(
        DATA_DIR / "X_val.npy",
        allow_pickle=False,
    )
    y_val = np.load(
        DATA_DIR / "y_val.npy",
        allow_pickle=False,
    )

    with open(
        DATA_DIR / "labels.json",
        encoding="utf-8",
    ) as file:
        labels = json.load(file)

    if sorted(labels.values()) != list(range(len(labels))):
        raise ValueError("클래스 번호가 0부터 연속이어야 합니다.")

    for split, X, y in [
        ("train", X_train, y_train),
        ("val", X_val, y_val),
    ]:
        if X.ndim != 3 or X.shape[1:] != (30, 99):
            raise ValueError(
                f"{split} 입력 크기 오류: {X.shape}"
            )

        if y.ndim != 1 or len(X) != len(y) or len(y) == 0:
            raise ValueError(
                f"{split} 입력과 정답 개수를 확인해주세요."
            )

        if not np.isfinite(X).all():
            raise ValueError(
                f"{split} 좌표에 NaN 또는 Inf가 있습니다."
            )

        if not np.issubdtype(y.dtype, np.integer):
            raise ValueError(
                f"{split} 정답은 정수여야 합니다."
            )

        if set(y.tolist()) != set(labels.values()):
            raise ValueError(
                f"{split}에 모든 클래스가 포함되어야 합니다."
            )

    return X_train, y_train, X_val, y_val, labels


def run_epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None,
):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_weight = 0.0
    total_correct = 0
    total_count = 0

    with torch.set_grad_enabled(training):
        for X, y in loader:
            X = X.to(device)
            y = y.to(device)

            if training:
                optimizer.zero_grad()

            logits = model(X)
            loss = criterion(logits, y)

            if training:
                loss.backward()
                optimizer.step()

            # 가중 손실의 전체 평균을 올바르게 계산한다.
            if criterion.weight is None:
                batch_weight = float(len(y))
            else:
                batch_weight = (
                    criterion.weight[y].sum().item()
                )

            total_loss += loss.item() * batch_weight
            total_weight += batch_weight

            total_correct += (
                logits.argmax(dim=1) == y
            ).sum().item()
            total_count += len(y)

    return (
        total_loss / total_weight,
        total_correct / total_count,
    )


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    device = torch.device("cpu")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    X_train, y_train, X_val, y_val, labels = load_dataset()

    print("실행 장치:", device)
    print("클래스:", labels)
    print("학습 데이터:", X_train.shape)
    print("검증 데이터:", X_val.shape)
    print("테스트 데이터는 사용하지 않습니다.")

    train_dataset = TensorDataset(
        torch.from_numpy(X_train.astype(np.float32)),
        torch.from_numpy(y_train.astype(np.int64)),
    )
    val_dataset = TensorDataset(
        torch.from_numpy(X_val.astype(np.float32)),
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

    model = ActionMLP(
        input_size=30 * 99,
        num_classes=len(labels),
    ).to(device)

    # 학습 데이터만 사용해 클래스별 가중치를 계산한다.
    class_counts = np.bincount(
        y_train,
        minlength=len(labels),
    )

    class_weights = len(y_train) / (
        len(labels) * class_counts
    )

    class_weights = torch.tensor(
        class_weights,
        dtype=torch.float32,
        device=device,
    )

    print("\n클래스별 학습 개수와 가중치")

    for name, index in sorted(
        labels.items(),
        key=lambda item: item[1],
    ):
        print(
            f"{name}: {class_counts[index]}개, "
            f"가중치 {class_weights[index].item():.3f}"
        )

    print()

    # 기본 실험에서 변경한 것은 학습 손실의 클래스 가중치다.
    train_criterion = nn.CrossEntropyLoss(
        weight=class_weights,
    )

    # 검증 손실은 기본 실험과 같은 일반 교차 엔트로피다.
    val_criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    best_val_acc = -1.0
    best_epoch = 0
    history = []

    history_path = RESULT_DIR / "training_history.csv"

    with open(
        history_path,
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
                train_criterion,
                device,
                optimizer=optimizer,
            )

            val_loss, val_acc = run_epoch(
                model,
                val_loader,
                val_criterion,
                device,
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

                # 이번 실험의 모델을 별도로 저장한다.
                torch.save(
                    model.state_dict(),
                    MODEL_DIR / "best_weighted_mlp.pth",
                )

                torch.save(
                    model.state_dict(),
                    RESULT_DIR / "best_mlp.pth",
                )

    summary = {
        "experiment": "class-weighted cross entropy",
        "model": "MLP: 2970 -> 128 -> 64 -> classes",
        "input_shape": [30, 99],
        "labels": labels,
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "train_sequences": len(train_dataset),
        "val_sequences": len(val_dataset),
        "class_counts": class_counts.tolist(),
        "class_weights": class_weights.tolist(),
        "train_loss_type": "weighted cross entropy",
        "val_loss_type": "unweighted cross entropy",
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_acc,
        "best_epoch_metrics": history[best_epoch - 1],
        "torch_version": str(torch.__version__),
        "device": str(device),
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

    print("\n가중치 적용 모델 학습 완료")
    print(f"최고 검증 정확도: {best_val_acc:.3f}")
    print(f"최고 모델의 학습 회차: {best_epoch}")
    print("모델: checkpoints/best_weighted_mlp.pth")
    print("학습 기록: results/weighted_mlp/training_history.csv")
    print("결과 요약: results/weighted_mlp/summary.json")


if __name__ == "__main__":
    main()