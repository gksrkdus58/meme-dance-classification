from pathlib import Path
import subprocess
import tempfile

import cv2
import imageio_ffmpeg
import mediapipe as mp
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
FPS = 30

FOLDERS = [
    ("raw_videos", "raw_keypoints"),
    ("test_videos", "test_keypoints"),
]

EXTENSIONS = {".mov", ".mp4", ".m4v"}


def extract(video, output):
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as temp:
        converted = Path(temp) / "video_30fps.mp4"

        # 원본은 유지하고 임시 영상만 30fps로 변환
        subprocess.run(
            [
                ffmpeg, "-y", "-v", "error",
                "-i", str(video),
                "-vf", "fps=30,pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-an",
                "-c:v", "libx264",
                "-preset", "fast",
                "-crf", "18",
                "-pix_fmt", "yuv420p",
                str(converted),
            ],
            check=True,
        )

        cap = cv2.VideoCapture(str(converted))
        if not cap.isOpened():
            raise RuntimeError(f"영상 열기 실패: {video}")

        rows = []
        detected = []
        frame_index = 0

        try:
            # 영상마다 추적 상태 초기화
            with mp.solutions.pose.Pose(
                static_image_mode=False,
                model_complexity=2,
                smooth_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            ) as pose:

                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break

                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    result = pose.process(rgb)
                    found = result.pose_world_landmarks is not None
                    detected.append(found)

                    if found:
                        for joint, point in enumerate(
                            result.pose_world_landmarks.landmark
                        ):
                            rows.append([
                                frame_index,
                                joint,
                                point.x,
                                -point.y,
                                point.z,
                                point.visibility,
                            ])

                    frame_index += 1
        finally:
            cap.release()

    if not rows:
        raise RuntimeError(f"관절을 찾지 못했음: {video}")

    np.savez_compressed(
        output,
        data=np.asarray(rows, dtype=np.float32),
        fps=np.asarray(FPS),
        total_frames=np.asarray(frame_index),
        detected_mask=np.asarray(detected, dtype=bool),
    )

    found_count = sum(detected)
    print(
        f"저장 완료: {output.relative_to(ROOT)}\n"
        f"관절 검출: {found_count}/{frame_index}프레임 "
        f"({found_count / frame_index:.1%})",
        flush=True,
    )


def main():
    count = 0

    for input_name, output_name in FOLDERS:
        input_root = ROOT / "data" / input_name
        output_root = ROOT / "data" / output_name

        if not input_root.exists():
            raise FileNotFoundError(f"폴더가 없음: {input_root}")

        videos = sorted(
            p for p in input_root.glob("*/*")
            if p.is_file() and p.suffix.lower() in EXTENSIONS
        )

        if not videos:
            raise RuntimeError(f"영상이 없음: {input_root}")

        for video in videos:
            output = (
                output_root
                / video.parent.name
                / f"{video.stem}.npz"
            )

            print(
                f"\n처리 중: {video.relative_to(ROOT)}",
                flush=True,
            )

            extract(video, output)
            count += 1

    print(f"\n총 {count}개 영상 추출 완료")


if __name__ == "__main__":
    main()