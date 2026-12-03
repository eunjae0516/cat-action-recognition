"""
p4. 학습한 Baseline MLP로 관절 파일 하나의 동작을 예측 (교수님 p4_predict.py를 고양이 26관절용으로 수정)

방식은 교수님 코드와 같다: 영상을 30프레임 window로 자르고 → 각 window의 클래스 확률을 구해 →
모든 window의 확률을 평균한 값이 가장 큰 클래스를 영상의 예측으로 정한다.
전처리는 학습 때와 똑같이 p2의 preprocess_motion을 쓴다.
(교수님 코드의 Unity CSV 내보내기와 사람 뼈대 viser 재생은 뺐다. 고양이 3D 재생은 visualize_viser.py)

실행:  python scripts/p4_predict.py                          (기본: data/keypoints/cat_sit_02.npz)
       python scripts/p4_predict.py data/keypoints/cat_lying_02.npz
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from p2_create_dataset import create_sequences, load_keypoints, preprocess_motion
from p3_train_mlp import ActionMLP

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "checkpoints" / "baseline_mlp.pth"
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"
DEFAULT_INPUT = ROOT / "data" / "keypoints" / "cat_sit_02.npz"


def main():
    input_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_INPUT
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(LABEL_PATH, encoding="utf-8") as f:
        labels = json.load(f)
    id_to_label = {v: k for k, v in labels.items()}

    model = ActionMLP(num_classes=len(labels)).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval()

    xyz, conf, fps = load_keypoints(input_path)
    motion = preprocess_motion(xyz, conf, fps)
    sequences = np.asarray(create_sequences(motion), dtype=np.float32)
    if len(sequences) == 0:
        raise ValueError("Video is shorter than 30 frames.")

    with torch.no_grad():
        probabilities = torch.softmax(model(torch.from_numpy(sequences).to(device)), dim=1)
    avg = probabilities.mean(dim=0)
    predicted = id_to_label[int(avg.argmax())]

    print(f"\nInput: {input_path.name}")
    print(f"Frames: {len(motion)}  ({fps:.0f} fps)")
    print(f"Windows: {len(sequences)}")
    print("\nPrediction probabilities (average over windows):")
    for i, p in enumerate(avg):
        print(f"  {id_to_label[i]:10s} {p.item():.4f}")
    print(f"\nPredicted action: {predicted}")


if __name__ == "__main__":
    main()
