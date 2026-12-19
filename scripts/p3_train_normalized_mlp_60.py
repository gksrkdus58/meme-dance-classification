from pathlib import Path
import csv
import json
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from p3_train_mlp import ActionMLP


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "dataset_60"
RESULT_DIR = ROOT / "results" / "normalized_mlp_60"
MODEL_DIR = ROOT / "checkpoints"

SEQ_LENGTH = 60
BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001
SEED = 42


def normalize_sequences(X):
    motion = np.asarray(
        X, dtype=np.float32
    ).reshape(-1, SEQ_LENGTH, 33, 3).copy()

    hip_center = (
        motion[:, :, 23] + motion[:, :, 24]
    ) / 2.0

    shoulder_center = (
        motion[:, :, 11] + motion[:, :, 12]
    ) / 2.0

    torso_lengths = np.linalg.norm(
        shoulder_center - hip_center,
        axis=-1,
    )

    scales = np.median(torso_lengths, axis=1)

    if not np.isfinite(scales).all() or np.any(scales < 1e-6):
        raise ValueError("몸통 길이를 확인해주세요.")

    motion -= hip_center[:, :, None, :]
    motion /= scales[:, None, None, None]

    return motion.reshape(
        -1, SEQ_LENGTH, 99
    ).astype(np.float32)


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

    with open(
        DATA_DIR / "labels.json",
        encoding="utf-8",
    ) as file:
        labels = json.load(file)

    if sorted(labels.values()) != list(range(len(labels))):
        raise ValueError("클래스 번호를 확인해주세요.")

    arrays = {}

    for name in ("X_train", "y_train", "X_val", "y_val"):
        arrays[name] = np.load(
            DATA_DIR / f"{name}.npy",
            allow_pickle=False,
        )

    for split in ("train", "val"):
        X = arrays[f"X_{split}"]
        y = arrays[f"y_{split}"]

        if X.ndim != 3 or X.shape[1:] != (SEQ_LENGTH, 99):
            raise ValueError(f"{split} 입력 크기 오류")

        if y.ndim != 1 or len(X) != len(y) or len(y) == 0:
            raise ValueError(f"{split} 데이터 개수 오류")

        if not np.isfinite(X).all():
            raise ValueError(f"{split} 좌표 오류")

        if not np.issubdtype(y.dtype, np.integer):
            raise ValueError(f"{split} 정답은 정수여야 합니다.")

        if set(y.tolist()) != set(labels.values()):
            raise ValueError(f"{split} 클래스 구성 오류")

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

    model = ActionMLP(
        input_size=SEQ_LENGTH * 99,
        num_classes=len(labels),
    ).cpu()

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("실험: 60프레임 입력 + 좌표 정규화")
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

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch = epoch

                torch.save(
                    model.state_dict(),
                    RESULT_DIR / "best_mlp.pth",
                )
                torch.save(
                    model.state_dict(),
                    MODEL_DIR / "best_normalized_mlp_60.pth",
                )

    summary = {
        "experiment": "60-frame normalized MLP",
        "input_shape": [SEQ_LENGTH, 99],
        "hidden_layers": [128, 64],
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
        "stride": 15,
        "train_sequences": len(train_dataset),
        "val_sequences": len(val_dataset),
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_acc,
        "best_epoch_metrics": history[best_epoch - 1],
        "torch_version": str(torch.__version__),
        "device": "cpu",
    }

    with open(
        RESULT_DIR / "summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    print("\n2초 입력 모델 학습 완료")
    print(f"최고 검증 정확도: {best_val_acc:.3f}")
    print(f"최고 모델의 학습 회차: {best_epoch}")
    print("결과 폴더: results/normalized_mlp_60")


if __name__ == "__main__":
    main()