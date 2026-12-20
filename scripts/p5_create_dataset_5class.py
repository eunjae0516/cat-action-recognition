"""
p5. 5클래스 데이터셋 만들기 (p2를 바탕으로, 파생 클래스와 추가 특징을 더함)

[p2와 같은 점]  후처리(신뢰도 마스킹 → 보간 → 3Hz 스무딩 → 몸길이 정규화), 30프레임 window, 15프레임 간격

[p2에서 더한 것]
1. 동작 구간: labels_5class.csv의 start, end 프레임만 잘라 쓴다 (영상 앞뒤의 가만히 있는 구간 제외)
   → 스무딩은 영상 전체에 먼저 걸고 나서 자른다 (구간 경계에서 필터가 흔들리지 않도록)
2. 파생 클래스 (교수님 허용)
   - 역재생: 앉기 → 일어서기 (시간 순서를 뒤집음)
   - 속도 변경: 걷기 → 빠른 걷기 (SPEED_FACTOR배 빠르게. features.speed_change)
     실제 달리기가 아니라 걷기를 빠르게 재생한 합성 동작이라서 이름을 fast_walking으로 한다
   - 파생본은 원본 영상과 같은 fold·분할에 들어간다 → 원본과 파생본이 학습과 검증(또는 테스트)으로 갈라지지 않음
   - window_index.csv의 source 열에 real / reversed / sped_up을 적어, 결과를 나눠 볼 수 있게 한다
3. 특징: features.py로 xyz, 거리, 각도, 법선, 속도 중 고른 묶음을 계산해 이어 붙인다
   - 순서: 후처리 → (역재생 / 속도 변경) → 특징 계산 → window.
     속도 특징은 파생 '뒤에' 계산하므로 역재생이면 부호가, 속도 변경이면 크기가 맞게 바뀐다
   - 표준화(평균 0, 표준편차 1)는 여기서 하지 않는다. p6에서 그때그때의 학습 데이터 통계로만 한다
4. 교차 검증을 위해 분할별로 파일을 나누지 않고, **모든 window를 한 파일**(X.npy, y.npy)에 저장한다.
   window마다 영상 이름, split(trainval / test / test2), fold 번호를 window_index.csv에 적어 두고,
   p6가 fold 번호를 보고 학습용과 검증용을 고른다.

실행:  python scripts/p5_create_dataset_5class.py --exp xyz
       python scripts/p5_create_dataset_5class.py --exp xyz+vel
       python scripts/p5_create_dataset_5class.py --exp xyz --no-reverse     (3클래스: 파생 클래스 없이)
결과:  experiments/5class/datasets/<exp>/X.npy, y.npy, labels.json, window_index.csv, info.json
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from features import compute_features, feature_names, resolve_groups, reverse_motion, speed_change
from p2_create_dataset import SEQ_LENGTH, STRIDE, load_keypoints, preprocess_motion, read_csv

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_KEYPOINTS = ROOT / "data" / "keypoints"
DEFAULT_LABELS = ROOT / "data" / "labels_5class.csv"
DEFAULT_SPLIT = ROOT / "data" / "split_5class.csv"
DEFAULT_OUT = ROOT / "experiments" / "5class" / "datasets"

# 역재생으로 만드는 클래스: 원본 클래스 → 새 클래스
REVERSE_MAP = {"sit_down": "stand_up"}
# 속도를 바꿔 만드는 클래스: 원본 클래스 → 새 클래스
SPEED_MAP = {"walking": "fast_walking"}
SPEED_FACTOR = 2.0          # 2배 빠르게 (프레임 수는 절반)
# 클래스 번호 순서를 고정한다 (혼동 행렬에서 짝이 되는 동작이 나란히 오도록)
CLASS_ORDER = ["walking", "fast_walking", "sit_down", "stand_up", "head_nod"]
# 분할 이름: 학습·검증 / 테스트 1(떼어 둔 영상) / 테스트 2(test_ 영상, 다른 장소·각도)
SPLITS = ("trainval", "test", "test2")


def windows(feats):
    """(T, F) → (N, 30, F)  p2와 같은 Sliding Window."""
    return [feats[s:s + SEQ_LENGTH] for s in range(0, len(feats) - SEQ_LENGTH + 1, STRIDE)]


def load_segment(keypoint_dir, row):
    """관절 파일을 읽어 후처리한 뒤, 라벨에 적힌 동작 구간 [start, end]만 잘라 돌려준다."""
    xyz, conf, fps = load_keypoints(Path(keypoint_dir) / f"{row['video']}.npz")
    motion = preprocess_motion(xyz, conf, fps)           # 영상 전체에 스무딩
    start = int(row["start"]) if row.get("start") not in (None, "") else 0
    end = int(row["end"]) if row.get("end") not in (None, "") else len(motion) - 1
    end = min(end, len(motion) - 1)
    return motion[start:end + 1], fps, start


def original_frames(source, seg_start, seg_len, w_start):
    """window가 원본 영상의 몇 번째 프레임에 해당하는지 (오분류 영상을 다시 볼 때 쓴다)."""
    w_end = w_start + SEQ_LENGTH - 1
    if source == "reversed":                      # 뒤집었으므로 끝에서부터 센다
        return seg_start + seg_len - 1 - w_end, seg_start + seg_len - 1 - w_start
    if source == "sped_up":                       # 새 프레임 j = 원래 j × factor번째 순간
        return seg_start + int(round(w_start * SPEED_FACTOR)), seg_start + int(round(w_end * SPEED_FACTOR))
    return seg_start + w_start, seg_start + w_end


def build_dataset(exp, labels_csv=DEFAULT_LABELS, split_csv=DEFAULT_SPLIT,
                  keypoint_dir=DEFAULT_KEYPOINTS, out_root=DEFAULT_OUT, reverse=True, verbose=True):
    groups = resolve_groups(exp)
    out_dir = Path(out_root) / exp
    out_dir.mkdir(parents=True, exist_ok=True)

    label_rows = {r["video"]: r for r in read_csv(labels_csv)}
    split_rows = {r["video"]: r for r in read_csv(split_csv)}

    # 실제로 쓰는 클래스만 고정 순서대로 번호를 붙인다
    used = {label_rows[v]["label"] for v in split_rows}
    if reverse:
        used |= {REVERSE_MAP[c] for c in used if c in REVERSE_MAP} | {SPEED_MAP[c] for c in used if c in SPEED_MAP}
    unknown = used - set(CLASS_ORDER)
    if unknown:
        raise ValueError(f"Unknown labels: {unknown}. Use one of {CLASS_ORDER}")
    class_names = [c for c in CLASS_ORDER if c in used]
    labels = {c: i for i, c in enumerate(class_names)}

    X_all, y_all, index_rows = [], [], []

    def add(video, split, fold, cat, source, label_name, motion, fps, seg_start):
        feats = compute_features(motion, fps, groups)
        wins = windows(feats)
        for k, w in enumerate(wins):
            f0, f1 = original_frames(source, seg_start, len(motion), k * STRIDE)
            index_rows.append({"row": len(X_all), "video": video, "split": split, "fold": fold, "cat": cat,
                               "source": source, "label": label_name, "window_start": k * STRIDE,
                               "orig_frame_start": f0, "orig_frame_end": f1})
            X_all.append(w)
            y_all.append(labels[label_name])
        return len(wins)

    for video, srow in split_rows.items():
        split, fold = srow["split"].strip(), srow.get("fold", "").strip()
        if split not in SPLITS:
            raise ValueError(f"{video}: split must be one of {SPLITS}, got {split!r}")
        row = label_rows[video]
        motion, fps, seg_start = load_segment(keypoint_dir, row)
        if len(motion) < SEQ_LENGTH:
            print(f"  Skipped (segment shorter than {SEQ_LENGTH} frames): {video}")
            continue
        common = (video, split, fold, row.get("cat", ""))

        n = add(*common, "real", row["label"], motion, fps, seg_start)
        msg = f"{split:8s} fold {fold or '-':>2s} | {video:26s} | {row['label']:9s} | {len(motion):4d} frames → {n:2d} windows"
        if reverse and row["label"] in REVERSE_MAP:
            n_rev = add(*common, "reversed", REVERSE_MAP[row["label"]], reverse_motion(motion), fps, seg_start)
            msg += f"  (+ reversed {REVERSE_MAP[row['label']]}: {n_rev})"
        if reverse and row["label"] in SPEED_MAP:
            fast = speed_change(motion, SPEED_FACTOR)
            if len(fast) < SEQ_LENGTH:
                msg += f"  (sped-up segment {len(fast)} frames < {SEQ_LENGTH}: skipped)"
            else:
                n_fast = add(*common, "sped_up", SPEED_MAP[row["label"]], fast, fps, seg_start)
                msg += f"  (+ x{SPEED_FACTOR:g} {SPEED_MAP[row['label']]}: {n_fast})"
        if verbose:
            print(msg)

    if not X_all:
        raise RuntimeError("No windows were created.")
    X = np.asarray(X_all, dtype=np.float32)
    y = np.asarray(y_all, dtype=np.int64)
    np.save(out_dir / "X.npy", X)
    np.save(out_dir / "y.npy", y)
    with open(out_dir / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)
    with open(out_dir / "window_index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(index_rows[0].keys()))
        w.writeheader()
        w.writerows(index_rows)

    split_arr = np.array([r["split"] for r in index_rows])
    counts = {s: {c: int(np.sum((y == i) & (split_arr == s))) for c, i in labels.items()} for s in SPLITS}
    folds = sorted({int(r["fold"]) for r in index_rows if r["split"] == "trainval"})
    info = {"experiment": exp, "feature_groups": groups, "features_per_frame": int(X.shape[2]),
            "feature_names": feature_names(groups), "seq_length": SEQ_LENGTH, "stride": STRIDE,
            "reverse": reverse, "reverse_map": REVERSE_MAP if reverse else {},
            "speed_map": SPEED_MAP if reverse else {}, "speed_factor": SPEED_FACTOR,
            "folds": folds, "windows_per_class": counts}
    with open(out_dir / "info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    if verbose:
        print(f"\n[{exp}] features per frame: {X.shape[2]}  ({' + '.join(groups)}), folds: {len(folds)}")
        for s in SPLITS:
            print(f"  {s:8s}: {counts[s]}")
        print(f"  saved: {out_dir}")
    return out_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="xyz", help='특징 묶음을 +로 이은 이름. 예: xyz, xyz+vel, xyz+angle+vel')
    ap.add_argument("--labels", default=DEFAULT_LABELS)
    ap.add_argument("--split", default=DEFAULT_SPLIT)
    ap.add_argument("--keypoints", default=DEFAULT_KEYPOINTS)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--no-reverse", action="store_true", help="역재생·속도 변경 클래스를 만들지 않는다 (3클래스 실험)")
    a = ap.parse_args()
    build_dataset(a.exp, a.labels, a.split, a.keypoints, a.out, reverse=not a.no_reverse)


if __name__ == "__main__":
    main()
