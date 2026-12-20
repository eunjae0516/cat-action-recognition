"""
촬영 영상의 관절 파일(.npz) → labels_5class.csv, split_5class.csv 자동 생성 (촬영 후 바로 실행하려고 미리 만든 도구)

[하는 일]
1. (선택) Colab 결과 폴더에서 .npz만 골라 data/keypoints/로 복사한다   --import-from <폴더>
2. 파일 이름에서 클래스, 고양이, 방향을 읽는다 (두 형식 모두 가능)
     catA_sit_left_1.npz →  sit_down, 고양이 A, 왼쪽(L), 1번   (실제 촬영 파일 형식)
     sitdown_A_L_01.npz  →  sit_down, 고양이 A, 왼쪽(L), 1번
     walking_B_R_03.npz  →  walking,  고양이 B, 오른쪽(R), 3번
     catA_head_down_left_1.npz → head_nod (고개 끄덕이기)
   (일어서기는 앉기를 역재생, 뛰기는 걷기를 빠르게 해서 p5가 만들므로 찍지 않는다)
3. 동작 구간(start, end) 제안: 관절이 많이 움직이는 구간을 찾아, 앞뒤로 가만히 있는 부분을 뺀다
   - 움직임 크기 = 프레임마다 26관절이 이동한 거리의 평균 (몸길이 단위)
   - 기준선 = 움직임의 중앙값(가만히 있을 때의 떨림 수준)
     문턱 = 기준선 + 25% × (최대 - 기준선). 문턱을 넘는 첫 프레임 ~ 마지막 프레임, 앞뒤로 10프레임 여유
   - 구간이 2초(60프레임)보다 짧으면 가운데를 기준으로 2초까지 넓힌다
   - 영상 맨 앞뒤 5프레임은 스무딩 필터 때문에 값이 튀므로 판단에서 뺀다
   - 확인용 그래프: experiments/5class/segment_check/<영상>.png  (이상하면 csv에서 숫자를 고친다)
4. 영상 단위 분할 (교수님 최종 기준: 학습·검증은 영상 단위로 나누고, 테스트는 둘 모두에 쓰지 않은 별도 영상)
   - 테스트 1 (split = test): 촬영한 11개 중 클래스당 1개를 시드 고정 무작위로 떼어 둔 영상 (pick_holdout)
   - 테스트 2 (split = test2): 파일 이름이 test_로 시작하는 영상 (예: test_catB_sit_right_1.npz).
     다른 장소·각도에서 따로 찍은 영상. 추가해도 테스트 1과 학습 데이터는 바뀌지 않는다.
     두 테스트 모두 학습, 검증, 모델 선택 어디에도 쓰지 않고 최종 모델을 마지막에 한 번만 평가한다.
   - 나머지(클래스당 10개)는 학습·검증용(trainval)이다. 10겹 교차 검증을 위해 fold 번호 0~9를 붙인다.
     클래스마다 고양이 A, B를 번갈아 늘어놓고 차례로 0, 1, 2, ...를 붙이므로, fold k에는 클래스마다 영상이 1개씩 있다.
     fold k를 돌릴 때: fold 번호가 k인 영상 = 검증 1개(클래스마다), 나머지 9개 = 학습
   - 영상 단위로 나누므로 같은 영상의 window가 학습과 검증에 동시에 들어가지 않는다
   - 시드를 고정해서 누가 돌려도 같은 분할이 나온다
   - 역재생본(일어서기)과 빠르게 한 것(빠른 걷기)은 p5에서 원본과 같은 fold·분할에 자동으로 들어간다

실행:  python scripts/make_labels_5class.py --import-from "C:/.../outputs_colab"
       python scripts/make_labels_5class.py              (data/keypoints에 이미 npz가 있을 때)
       --force 를 붙이면 기존 csv를 덮어쓴다 (기본은 덮어쓰지 않음 → 손으로 고친 내용 보호)
       python scripts/make_labels_5class.py --import-from <압축 푼 폴더> --add-new   (새 test_ 영상만 추가)
       python scripts/make_labels_5class.py --split-only   (구간은 그대로, split만 다시)
"""

import argparse
import csv
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from p2_create_dataset import SEQ_LENGTH, load_keypoints, preprocess_motion

ROOT = Path(__file__).resolve().parent.parent
KEYPOINT_DIR = ROOT / "data" / "keypoints"
LABELS_CSV = ROOT / "data" / "labels_5class.csv"
SPLIT_CSV = ROOT / "data" / "split_5class.csv"
CHECK_DIR = ROOT / "experiments" / "5class" / "segment_check"

# 파일 이름의 클래스 부분 (밑줄과 대소문자 무시) → 라벨
CLASS_ALIASES = {
    "sitdown": "sit_down", "sit": "sit_down",
    "walking": "walking", "walk": "walking",
    "headdown": "head_nod", "headnod": "head_nod", "nod": "head_nod",   # 고개 끄덕이기 (파일 이름은 head_down)
    "standup": "stand_up", "stand": "stand_up",
}
# 이름 형식 두 가지를 받는다
#   형식 1: sitdown_A_L_01      (클래스_고양이_방향_번호)
#   형식 2: catA_sit_left_1     (cat고양이_클래스_방향_번호)  ← 실제 촬영 파일 이름
NAME_RES = [
    re.compile(r"^(?P<cls>.+?)_(?P<cat>[A-Za-z])_(?P<dir>[LRlr])_(?P<num>\d+)$"),
    re.compile(r"^cat(?P<cat>[A-Za-z])_(?P<cls>.+?)_(?P<dir>left|right|[LRlr])_(?P<num>\d+)$", re.IGNORECASE),
]

TEST_PREFIX = "test_"                       # 이 이름으로 시작하는 영상 = 별도 테스트 영상
SPLIT_SEED = 42
# 추가 촬영을 하지 못해서(2026-12-07 사용자 결정) 찍은 영상 중 클래스당 1개를 테스트로 떼어 둔다.
# test_ 영상이 있는 클래스는 그 영상을 쓰고, 없는 클래스만 여기서 고른다.
HOLDOUT_PER_CLASS = 1
# 테스트 후보에서 빼는 영상: PoC에서 전처리 설정(3Hz 필터 등)을 정할 때 들여다본 영상
NOT_FOR_TEST = {"catA_sit_left_1", "catA_sit_left_2"}
ACTIVE_RATIO, PAD, EDGE = 0.25, 10, 5
MIN_SEGMENT = 60                           # 최소 구간 2초 (30fps) → window 3개 이상


def parse_name(stem):
    is_test = stem.lower().startswith(TEST_PREFIX)
    if is_test:
        stem = stem[len(TEST_PREFIX):]
    for pattern in NAME_RES:
        m = pattern.match(stem)
        if m:
            break
    else:
        return None
    label = CLASS_ALIASES.get(m["cls"].replace("_", "").lower())
    if label is None:                      # 예: turn은 5클래스에 없으므로 건너뜀
        return None
    return {"label": label, "cat": m["cat"].upper(), "direction": m["dir"][0].upper(), "num": int(m["num"]),
            "is_test": is_test}


def import_npz(src, dst=KEYPOINT_DIR):
    """Colab 결과 폴더(하위 폴더 포함)에서 <이름>.npz를 찾아 data/keypoints/로 복사."""
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted(Path(src).rglob("*.npz")):
        if parse_name(p.stem) is None:
            print(f"  skip (name format): {p.name}")
            continue
        shutil.copy2(p, dst / p.name)
        n += 1
    print(f"imported {n} npz files → {dst}")


def propose_segment(motion, fps, video, check_dir=CHECK_DIR):
    """움직임이 큰 구간 [start, end]를 제안하고 확인 그래프를 저장한다."""
    T = len(motion)
    speed = np.r_[0.0, np.linalg.norm(np.diff(motion, axis=0), axis=2).mean(axis=1)] * fps  # 몸길이/초
    inner = speed.copy()
    inner[:EDGE], inner[-EDGE:] = np.median(speed), np.median(speed)    # 필터 가장자리 튐 제외
    base = np.median(inner)
    threshold = base + ACTIVE_RATIO * (inner.max() - base)
    active = np.where(inner > threshold)[0]
    if len(active) == 0:
        start, end = 0, T - 1
    else:
        start, end = max(0, active[0] - PAD), min(T - 1, active[-1] + PAD)
    min_len = min(T, MIN_SEGMENT)                    # 너무 짧으면 가운데를 기준으로 2초까지 넓힌다
    if end - start + 1 < min_len:
        mid = (start + end) // 2
        start = max(0, min(mid - min_len // 2, T - min_len))
        end = start + min_len - 1

    check_dir = Path(check_dir)
    check_dir.mkdir(parents=True, exist_ok=True)
    t = np.arange(T)
    plt.figure(figsize=(7, 2.6))
    plt.plot(t, speed, color="#257de0", lw=2, label="mean joint speed")
    plt.axhline(threshold, color="gray", ls=":", lw=1, label="threshold")
    plt.axvspan(start, end, color="#f47230", alpha=0.15, label=f"proposed {start}-{end}")
    plt.xlabel("Frame")
    plt.ylabel("body lengths / s")
    plt.title(f"{video}: {T} frames, proposed segment {start}-{end} ({(end - start + 1) / fps:.1f} s)")
    plt.legend(fontsize=7, loc="upper right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(check_dir / f"{video}.png", dpi=110)
    plt.close()
    return start, end


def pick_holdout(items, n=HOLDOUT_PER_CLASS):
    """클래스마다 n개를 무작위(시드 고정)로 골라 '테스트 1'(holdout)로 표시한다.
    사람이 고르면 쉬운 영상을 고를 수 있으므로, 시드로 정해진 무작위 선택을 쓴다.
    test_ 영상(테스트 2)은 후보에서 빼므로, 나중에 test_ 영상을 추가해도 같은 영상이 뽑힌다
    (= 이미 고른 최종 모델의 학습 데이터가 바뀌지 않는다)."""
    for label in sorted({it["label"] for it in items}):
        cands = sorted((it for it in items if it["label"] == label and not it["is_test"]
                        and it["video"] not in NOT_FOR_TEST), key=lambda v: v["video"])
        if n <= 0 or len(cands) <= n:
            continue
        for it in random.Random(f"{SPLIT_SEED}-test-{label}").sample(cands, n):
            it["holdout"] = True


def assign_folds(items):
    """분할을 정한다.
    - test_ 로 시작하는 영상 → ("test2", 빈칸): 다른 장소·각도에서 따로 찍은 '테스트 2'
    - 떼어 둔 영상(pick_holdout) → ("test", 빈칸): 같은 촬영 세션의 '테스트 1'
    - 나머지 → ("trainval", fold): 클래스별로 고양이를 번갈아 늘어놓고 fold 0, 1, 2, ...를 붙인다."""
    pick_holdout(items)
    by_class = defaultdict(list)
    split_of = {}
    for it in items:
        if it["is_test"]:
            split_of[it["video"]] = ("test2", "")
        elif it.get("holdout"):
            split_of[it["video"]] = ("test", "")
        else:
            by_class[it["label"]].append(it)
    for label, vids in sorted(by_class.items()):
        rng = random.Random(f"{SPLIT_SEED}-{label}")
        by_cat = defaultdict(list)
        for v in sorted(vids, key=lambda v: v["video"]):
            by_cat[v["cat"]].append(v)
        for lst in by_cat.values():
            rng.shuffle(lst)
        order = []                                   # A, B, A, B, ... 번갈아
        while any(by_cat.values()):
            for cat in sorted(by_cat):
                if by_cat[cat]:
                    order.append(by_cat[cat].pop())
        for fold, v in enumerate(order):
            split_of[v["video"]] = ("trainval", fold)
    return split_of


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--import-from", default=None, help="Colab 결과(압축 푼 폴더). 그 안의 npz를 data/keypoints로 복사")
    ap.add_argument("--keypoints", default=KEYPOINT_DIR)
    ap.add_argument("--labels", default=LABELS_CSV)
    ap.add_argument("--split", default=SPLIT_CSV)
    ap.add_argument("--check-dir", default=CHECK_DIR, help="구간 확인 그래프 폴더")
    ap.add_argument("--force", action="store_true", help="기존 labels/split csv를 덮어쓴다")
    ap.add_argument("--split-only", action="store_true",
                    help="labels csv(손으로 고친 구간 포함)는 그대로 두고 split csv만 다시 만든다")
    ap.add_argument("--add-new", action="store_true",
                    help="labels csv에 없는 새 npz(예: test_ 영상)만 구간을 제안해 추가하고 split을 다시 만든다. "
                         "기존 줄(손으로 고친 구간)은 그대로 둔다")
    a = ap.parse_args()

    if a.import_from:
        import_npz(a.import_from, a.keypoints)

    if a.add_new:
        with open(a.labels, encoding="utf-8") as f:
            old_rows = list(csv.DictReader(f))
        known = {r["video"] for r in old_rows}
        new_items = []
        for p in sorted(Path(a.keypoints).glob("*.npz")):
            info = parse_name(p.stem)
            if info is None or p.stem in known:
                continue
            xyz, conf, fps = load_keypoints(p)
            motion = preprocess_motion(xyz, conf, fps)
            start, end = propose_segment(motion, fps, p.stem, a.check_dir)
            new_items.append({"video": p.stem, **info, "frames": len(motion), "start": start, "end": end,
                              "low_conf_ratio": round(float(np.mean(conf < 0.5)), 3), "note": "add-new 자동 구간"})
        fields = list(old_rows[0].keys())
        with open(a.labels, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(old_rows)
            for it in new_items:
                w.writerow({k: it.get(k, "") for k in fields})
        print(f"added {len(new_items)} new videos:", ", ".join(it["video"] for it in new_items) or "없음")
        print(f"구간 확인 그래프: {a.check_dir}  (이상하면 labels_5class.csv의 start/end를 고친다)")
        a.split_only = True                          # 이어서 split만 다시 만든다

    if a.split_only:
        with open(a.labels, encoding="utf-8") as f:
            items = [{**r, **parse_name(r["video"])} for r in csv.DictReader(f)]
        split_of = assign_folds(items)
        write_split(Path(a.split), items, split_of)
        print_summary(items, split_of)
        print(f"\nsaved: {a.split}  (labels는 그대로)")
        return

    labels_path, split_path = Path(a.labels), Path(a.split)
    if (labels_path.exists() or split_path.exists()) and not a.force:
        raise SystemExit(f"{labels_path.name} 또는 {split_path.name}이 이미 있습니다. 덮어쓰려면 --force")

    items = []
    for p in sorted(Path(a.keypoints).glob("*.npz")):
        info = parse_name(p.stem)
        if info is None:
            continue                                  # 이름 형식이 다른 파일(예: 2클래스용 cat_sit_01)은 건너뜀
        xyz, conf, fps = load_keypoints(p)
        motion = preprocess_motion(xyz, conf, fps)
        start, end = propose_segment(motion, fps, p.stem, a.check_dir)
        low_conf = float(np.mean(conf < 0.5))
        items.append({"video": p.stem, **info, "frames": len(motion), "start": start, "end": end,
                      "low_conf_ratio": round(low_conf, 3)})
    if not items:
        raise SystemExit("이름 형식(예: catA_sit_left_1.npz)에 맞는 npz가 없습니다.")

    split_of = assign_folds(items)
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    with open(labels_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video", "label", "cat", "direction", "frames", "start", "end",
                                          "low_conf_ratio", "note"])
        w.writeheader()
        for it in items:
            w.writerow({k: it.get(k, "") for k in w.fieldnames})
    write_split(split_path, items, split_of)
    print_summary(items, split_of)
    finish_main(items, labels_path, split_path, a.check_dir)


def write_split(path, items, split_of):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video", "split", "fold"])
        for it in items:
            w.writerow([it["video"], *split_of[it["video"]]])


def print_summary(items, split_of):
    """요약표: 클래스별 학습·검증용 / 테스트 영상 수 (고양이 A/B)"""
    print(f"\n{'class':14s} {'trainval (A/B)':>15s} {'test (A/B)':>12s} {'test2 (A/B)':>12s}  folds")
    for label in sorted({it["label"] for it in items}):
        cells = []
        for sp in ("trainval", "test", "test2"):
            vs = [it for it in items if it["label"] == label and split_of[it["video"]][0] == sp]
            cells.append(f"{len(vs)} ({sum(v['cat'] == 'A' for v in vs)}/{sum(v['cat'] == 'B' for v in vs)})")
        n_fold = len([it for it in items if it["label"] == label and split_of[it["video"]][0] == "trainval"])
        print(f"{label:14s} {cells[0]:>15s} {cells[1]:>12s} {cells[2]:>12s}  0~{n_fold - 1}")
    for sp, name in (("test", "test videos (테스트 1, 떼어 둔 영상)"), ("test2", "test2 videos (테스트 2, test_ 영상)")):
        print(f"{name}:", ", ".join(it["video"] for it in items if split_of[it["video"]][0] == sp) or "없음")


def finish_main(items, labels_path, split_path, check_dir):
    bad = [it for it in items if it["low_conf_ratio"] > 0.4]
    if bad:
        print("\n주의: 신뢰도 0.5 미만 관절이 40%를 넘는 영상 (추출 품질 확인 필요):")
        for it in bad:
            print(f"  {it['video']}: {it['low_conf_ratio']:.0%}")
    print(f"\nsaved: {labels_path}, {split_path}")
    print(f"구간 확인 그래프: {check_dir}  (이상하면 labels_5class.csv의 start/end를 고친다)")


if __name__ == "__main__":
    main()
