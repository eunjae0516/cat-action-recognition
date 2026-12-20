"""
p2. 관절 데이터 → 학습용 데이터셋 (교수님 p2_create_dataset.py를 고양이 26관절용으로 수정)

[교수님 원본과 달라진 점]
1. 관절 수: 사람 33개 → 고양이 26개 (Animal3D 형식). 한 프레임의 특징 수 99 → 78 (= 26 × 3)
2. 라벨과 분할: 클래스 폴더 + 무작위 분할(VAL_RATIO) 대신,
   data/labels.csv(영상 → 클래스)와 data/split.csv(영상 → train/test)를 읽는다.
   → 영상 단위 분할이 파일로 고정돼 있어서, 누가 언제 돌려도 같은 분할이 나온다.
3. 후처리 추가 (preprocess.py):
   - 신뢰도 낮은 관절 지우기 → 빈 값(NaN) 보간 → 3Hz Butterworth 스무딩 (FMPose3D 3D 떨림 제거)
   - 크기 정규화: 몸길이(목~꼬리 시작)로 나눠서 고양이 몸집 차이를 없앤다
4. 어느 window가 어느 영상에서 나왔는지 window_index.csv로 저장한다 (영상 단위 분석용)

[Sliding Window]  교수님 설정 그대로: 30프레임씩, 15프레임 간격으로 자른다.
    (T, 26, 3) → (N, 30, 78)

실행:  python scripts/p2_create_dataset.py
결과:  data/dataset/X_train.npy, y_train.npy, X_test.npy, y_test.npy, labels.json, window_index.csv
"""

import csv
import json
from pathlib import Path

import numpy as np

from preprocess import clean

ROOT = Path(__file__).resolve().parent.parent
KEYPOINT_DIR = ROOT / "data" / "keypoints"
LABELS_CSV = ROOT / "data" / "labels.csv"
SPLIT_CSV = ROOT / "data" / "split.csv"
OUTPUT_DIR = ROOT / "data" / "dataset"

SEQ_LENGTH = 30          # window 길이 (프레임). 30fps에서 1초
STRIDE = 15              # window 시작점 간격 (프레임)
N_JOINTS = 26            # Animal3D 관절 수
N_FEATURES = N_JOINTS * 3  # 프레임당 특징 수 = 78
NECK, TAIL_BASE = 18, 7  # Animal3D 번호. 몸길이 기준


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_keypoints(path):
    """.npz → 좌표 (T, 26, 3), 신뢰도 (T, 26), fps.

    npz의 data는 행마다 [frame, landmark, x, y, z, confidence] (교수님 p1과 같은 형식).
    """
    npz = np.load(path)
    data = npz["data"]
    fps = float(npz["fps"]) if "fps" in npz.files else 30.0
    order = np.lexsort((data[:, 1], data[:, 0]))  # frame 순, 같은 frame 안에서는 landmark 순
    data = data[order]
    T = int(data[:, 0].max()) + 1
    xyz = data[:, 2:5].reshape(T, N_JOINTS, 3)
    conf = np.nan_to_num(data[:, 5].reshape(T, N_JOINTS), nan=0.0)
    return xyz, conf, fps


def preprocess_motion(xyz, conf, fps):
    """후처리: 정리 + 스무딩 → 크기 정규화. 결과 (T, 26, 3), NaN 없음."""
    motion = clean(xyz, conf, fps=fps)  # 신뢰도 낮은 값 제거, 보간, 3Hz 저역통과
    body = np.median(np.linalg.norm(motion[:, NECK] - motion[:, TAIL_BASE], axis=1))
    if body > 1e-8:
        motion = motion / body           # 몸길이 = 1이 되도록
    return motion


def create_sequences(motion):
    """(T, 26, 3) → [(30, 78), ...]  교수님 코드와 같은 방식의 Sliding Window."""
    if motion.ndim != 3 or motion.shape[1:] != (N_JOINTS, 3):
        raise ValueError(f"Invalid motion shape: {motion.shape}")
    if not np.isfinite(motion).all():
        raise ValueError("Motion contains NaN or Inf")

    sequences = []
    for start in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE):
        clip = motion[start:start + SEQ_LENGTH]
        sequences.append(clip.reshape(SEQ_LENGTH, N_FEATURES))
    return sequences


def build_dataset():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    labels_rows = {r["video"]: r for r in read_csv(LABELS_CSV)}
    split_rows = read_csv(SPLIT_CSV)

    class_names = sorted({r["label"] for r in labels_rows.values()})
    labels = {name: i for i, name in enumerate(class_names)}

    data = {"train": ([], []), "test": ([], [])}
    index_rows = []

    for row in split_rows:
        video, split = row["video"], row["split"]
        label_name = labels_rows[video]["label"]
        label = labels[label_name]

        xyz, conf, fps = load_keypoints(KEYPOINT_DIR / f"{video}.npz")
        motion = preprocess_motion(xyz, conf, fps)
        sequences = create_sequences(motion)
        if not sequences:
            print(f"  Skipped (too short): {video}")
            continue

        X, y = data[split]
        for k, seq in enumerate(sequences):
            index_rows.append({"split": split, "row": len(X), "video": video,
                               "label": label_name, "start_frame": k * STRIDE})
            X.append(seq)
            y.append(label)
        print(f"{split:5s} | {video:14s} | {label_name:9s} | {len(motion):4d} frames → {len(sequences):3d} windows")

    for split in ("train", "test"):
        X, y = data[split]
        if not X:
            raise RuntimeError(f"No {split} sequences were created.")
        np.save(OUTPUT_DIR / f"X_{split}.npy", np.asarray(X, dtype=np.float32))
        np.save(OUTPUT_DIR / f"y_{split}.npy", np.asarray(y, dtype=np.int64))

    with open(OUTPUT_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)
    with open(OUTPUT_DIR / "window_index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["split", "row", "video", "label", "start_frame"])
        w.writeheader()
        w.writerows(index_rows)

    print("\nDataset created successfully!")
    for split in ("train", "test"):
        X, y = data[split]
        counts = {name: int(np.sum(np.asarray(y) == i)) for name, i in labels.items()}
        print(f"X_{split}: {np.asarray(X).shape}  windows per class: {counts}")
    print("Labels:", labels)


if __name__ == "__main__":
    build_dataset()
