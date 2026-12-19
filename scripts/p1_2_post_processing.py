from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

SOURCES = {
    "train_val": ROOT / "data" / "raw_keypoints",
    "test": ROOT / "data" / "test_keypoints",
}

OUT_DIR = ROOT / "data" / "processed"


def load_raw_keypoints(path):
    with np.load(path, allow_pickle=False) as saved:
        data = saved["data"]

        if data.ndim != 2 or data.shape[1] != 6:
            raise ValueError(f"데이터 형식 오류: {path}")

        if not np.isfinite(data).all():
            raise ValueError(f"잘못된 값이 포함되어 있음: {path}")

        order = np.lexsort((data[:, 1], data[:, 0]))
        data = data[order]

        frames, counts = np.unique(
            data[:, 0],
            return_counts=True,
        )

        total_frames = (
            int(saved["total_frames"].item())
            if "total_frames" in saved
            else len(frames)
        )

        if total_frames == 0:
            raise ValueError(f"프레임이 없는 파일: {path}")

        if not np.array_equal(frames, np.arange(total_frames)):
            raise ValueError(f"프레임 누락 또는 번호 오류: {path}")

        if not np.all(counts == 33):
            raise ValueError(f"관절 개수 오류: {path}")

        grouped = data.reshape(total_frames, 33, 6)

        if not np.all(grouped[:, :, 1] == np.arange(33)):
            raise ValueError(f"관절 번호 오류: {path}")

        motion = grouped[:, :, 2:5].astype(np.float32)
        visibility = grouped[:, :, 5].astype(np.float32)

        fps = (
            float(saved["fps"].item())
            if "fps" in saved
            else 30.0
        )

        if not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"FPS 오류: {path}")

    return motion, visibility, fps


def correct_height(motion):
    corrected = motion.copy()

    # 입력 좌표는 y가 위쪽으로 증가한다.
    # 매 프레임에서 더 낮은 발끝의 높이를 0에 맞춘다.
    ground = np.minimum(
        corrected[:, 31, 1],
        corrected[:, 32, 1],
    )

    corrected[:, :, 1] -= ground[:, None]

    # 보정 후 음수로 남은 높이는 0으로 처리한다.
    corrected[:, :, 1] = np.maximum(
        corrected[:, :, 1],
        0,
    )

    return corrected


def export_unity_csv(motion, visibility, path):
    frame_count = len(motion)

    table = np.column_stack([
        np.repeat(np.arange(frame_count), 33),
        np.tile(np.arange(33), frame_count),
        motion.reshape(-1, 3),
        visibility.reshape(-1),
    ])

    df = pd.DataFrame(
        table,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility",
        ],
    )

    df["frame"] = df["frame"].astype(int)
    df["landmark"] = df["landmark"].astype(int)

    df.to_csv(
        path,
        index=False,
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(
        description="관절 데이터의 발 높이를 보정합니다."
    )
    parser.add_argument(
        "--view",
        help="재생할 원본 npz 파일 경로",
    )
    args = parser.parse_args()

    # 입력 폴더와 파일을 먼저 확인한다.
    jobs = []

    for split, source in SOURCES.items():
        if not source.is_dir():
            raise FileNotFoundError(f"입력 폴더가 없음: {source}")

        paths = sorted(source.glob("*/*.npz"))

        if not paths:
            raise FileNotFoundError(f"npz 파일이 없음: {source}")

        jobs.append((split, paths))

    count = 0

    for split, paths in jobs:
        print(f"\n[{split}] {len(paths)}개 파일 발견")

        for path in paths:
            motion, visibility, fps = load_raw_keypoints(path)
            corrected = correct_height(motion)

            class_name = path.parent.name
            output = OUT_DIR / split / class_name
            output.mkdir(parents=True, exist_ok=True)

            # 분류에 사용할 좌표: (프레임 수, 33, 3)
            np.save(
                output / f"{path.stem}_target.npy",
                corrected,
            )

            # Unity에서 재생할 CSV
            export_unity_csv(
                corrected,
                visibility,
                output / f"{path.stem}_target.csv",
            )

            print(
                f"완료: {class_name}/{path.stem} "
                f"({len(corrected)}프레임, {fps:g}fps)"
            )
            count += 1

    print(f"\n총 {count}개 파일 높이 보정 완료")

    # --view 옵션을 넣었을 때만 관절 움직임을 재생한다.
    if args.view:
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))

        from utils.viser_test import PoseViser

        path = Path(args.view)

        if not path.is_absolute():
            path = ROOT / path

        motion, _, fps = load_raw_keypoints(path)
        corrected = correct_height(motion)

        vis = PoseViser(fps=fps)
        vis.play_sequence(corrected)


if __name__ == "__main__":
    main()