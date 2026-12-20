"""
p8. 5클래스 최종 모델로 관절 파일 하나의 동작 예측 (p4와 같은 방식 + 특징 계산과 표준화)
    모델은 p7 --final 로 만든 experiments/5class_E3_sitseg/final/<exp>/seed<n>/ 에서 읽는다 (최종 데이터 = 앉기 구간 수정 후)

순서: 관절 파일 → 후처리(p2) → (선택) 역재생 또는 속도 변경 → 특징 계산(features.py) → 30프레임 window
      → 학습 때 저장한 train 평균/표준편차로 표준화 → MLP → window 확률 평균 → 가장 큰 클래스

실행:  python scripts/p8_predict_5class.py data/keypoints/catA_sit_left_1.npz
       python scripts/p8_predict_5class.py data/keypoints/catA_sit_left_1.npz --reverse    (역재생해서 예측 → stand_up이 나와야 함)
       python scripts/p8_predict_5class.py data/keypoints/catA_walk_left_1.npz --speed 2   (2배 빠르게 해서 예측 → fast_walking이 나와야 함)
       --exp xyz+vel --seed 42  로 모델을 고른다 (--exp는 p7 --final 에 준 이름과 같아야 한다)
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from features import compute_features, resolve_groups, reverse_motion, speed_change
from p2_create_dataset import SEQ_LENGTH, load_keypoints, preprocess_motion
from p3_train_mlp import ActionMLP
from p5_create_dataset_5class import windows

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--exp", required=True, help="최종 모델의 실험 이름 (예: xyz+vel)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--reverse", action="store_true", help="시간을 뒤집어서 예측")
    ap.add_argument("--speed", type=float, default=None, help="이 배수만큼 빠르게 해서 예측 (예: 2)")
    ap.add_argument("--start", type=int, default=None, help="동작 구간 시작 프레임")
    ap.add_argument("--end", type=int, default=None, help="동작 구간 끝 프레임")
    ap.add_argument("--root", default=ROOT / "experiments" / "5class_E3_sitseg", help="p7 결과 최상위 폴더")
    a = ap.parse_args()

    run_dir = Path(a.root) / "final" / a.exp / f"seed{a.seed}"
    with open(run_dir / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    class_names = [c for c, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    stats = np.load(run_dir / "norm_stats.npz")

    xyz, conf, fps = load_keypoints(a.npz)
    motion = preprocess_motion(xyz, conf, fps)
    motion = motion[a.start or 0: (a.end + 1) if a.end is not None else None]
    if a.reverse:
        motion = reverse_motion(motion)
    if a.speed:
        motion = speed_change(motion, a.speed)
    feats = compute_features(motion, fps, resolve_groups(a.exp))
    X = np.asarray(windows(feats), dtype=np.float32)
    if len(X) == 0:
        raise ValueError(f"Segment is shorter than {SEQ_LENGTH} frames.")
    X = (X - stats["mean"]) / stats["std"]

    model = ActionMLP(input_size=SEQ_LENGTH * X.shape[2], num_classes=len(class_names))
    model.load_state_dict(torch.load(run_dir / "model.pth", map_location="cpu", weights_only=True))
    model.eval()
    with torch.no_grad():
        prob = torch.softmax(model(torch.from_numpy(X.astype(np.float32))), dim=1).mean(dim=0).numpy()

    print(f"\nInput: {Path(a.npz).name}{' (reversed)' if a.reverse else ''}{f' (x{a.speed:g} speed)' if a.speed else ''}  |  model: {a.exp} seed {a.seed}")
    print(f"Frames: {len(motion)} ({fps:.0f} fps), windows: {len(X)}")
    for c, p in zip(class_names, prob):
        print(f"  {c:14s} {p:.4f}")
    print(f"Predicted action: {class_names[int(prob.argmax())]}")


if __name__ == "__main__":
    main()
