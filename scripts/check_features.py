"""
특징 계산 검사: 관절 파일 하나에서 특징이 동작에 맞게 변하는지, 역재생하면 어떻게 바뀌는지 그래프로 본다.

예) 앉기 영상이면
  - 골반 상대 높이, 뒷무릎 각도가 시간에 따라 줄어든다
  - 골반 높이 변화율(속도)이 음수 → 역재생하면 같은 크기의 양수
  - 거리, 각도는 역재생해도 값의 모양만 좌우로 뒤집힌다 (프레임마다 값은 같음)

실행:  python scripts/check_features.py cat_sit_01
결과:  docs/feature_check_<이름>.png
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from features import (ANGLE_TRIPLETS, angle, reverse_motion, velocity_features,
                      L_BACK_KNEE, L_BACK_PAW, L_BACK_THIGH, NECK, NOSE, TAIL_BASE)
from p2_create_dataset import load_keypoints, preprocess_motion

ROOT = Path(__file__).resolve().parent.parent


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "cat_sit_01"
    path = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "data" / "keypoints" / f"{name}.npz"
    xyz, conf, fps = load_keypoints(path)
    motion = preprocess_motion(xyz, conf, fps)
    rev = reverse_motion(motion)
    t = np.arange(len(motion)) / fps

    rows = [
        ("Hip height (back thigh - back paw)", lambda m: velocity_features(m, fps)[:, 1]),
        ("Hip height velocity (/s, signed)", lambda m: velocity_features(m, fps)[:, 3]),
        ("Head height (nose - shoulders)", lambda m: velocity_features(m, fps)[:, 0]),
        ("Head height velocity (/s, signed)", lambda m: velocity_features(m, fps)[:, 2]),
        ("Left back knee angle (deg)", lambda m: np.degrees(angle(m, L_BACK_THIGH, L_BACK_KNEE, L_BACK_PAW))),
        ("Nose-neck-tail angle (deg)", lambda m: np.degrees(angle(m, NOSE, NECK, TAIL_BASE))),
    ]
    fig, axes = plt.subplots(len(rows), 1, figsize=(8, 2.0 * len(rows)), sharex=True)
    print(f"{name}: {len(motion)} frames, {fps:.0f} fps")
    print(f"{'feature':38s} {'original: start→end (mean)':>30s} {'reversed: start→end (mean)':>30s}")
    for ax, (label, fn) in zip(axes, rows):
        a, b = fn(motion), fn(rev)
        ax.plot(t, a, label="original", color="tab:blue")
        ax.plot(t, b, label="reversed", color="tab:orange", ls="--")
        ax.axhline(0, color="gray", lw=0.5)
        ax.set_ylabel(label, fontsize=8)
        ax.grid(alpha=0.3)
        print(f"{label:38s} {a[0]:8.3f} → {a[-1]:8.3f} ({a.mean():7.3f})   {b[0]:8.3f} → {b[-1]:8.3f} ({b.mean():7.3f})")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(f"Feature check: {name} (original vs time-reversed)")
    fig.tight_layout()
    out = ROOT / "docs" / f"feature_check_{name}.png"
    fig.savefig(out, dpi=130)
    print("saved:", out)


if __name__ == "__main__":
    main()
