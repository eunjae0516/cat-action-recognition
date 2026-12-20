"""
p9. 데모 영상 만들기: 테스트 영상 위에 최종 모델의 예측 라벨과 확신도를 그려 MP4로 저장한다

[교수님 데모 조건 (최종 안내 5장)]
  - 1~3분, 학습·검증에 사용하지 않은 입력 → split csv에서 test(테스트 1)와 test2(테스트 2, test_ 영상)만 쓴다
  - 영상 위에 예측 행동 라벨, 모든 클래스 최소 한 번, 실제 실패 장면 최소 한 개
  - 모델 설명은 넣지 않는다 (처음에 클래스 이름 자막 정도만)

[예측 방법]  (학습과 같은 처리 순서)
  관절 파일(npz) 전체 → 후처리(p2) → (일어서기 장면이면 역재생 / 빠른 걷기 장면이면 2배속)
  → 특징 계산(features.py) → 프레임마다 그 프레임을 가운데로 하는 30프레임 window(1초)를 만들어
  → 학습 때 저장한 평균·표준편차로 표준화 → 최종 MLP → 5개 클래스 확률
  영상 앞뒤 15프레임은 window를 영상 안쪽으로 밀어서 만든다.
  학습 구간(labels_5class.csv의 start~end)뿐 아니라 영상 전체를 예측한다
  → 고양이가 화면에 들어오는 순간, 앉기 직전에 걷는 순간처럼 학습하지 않은 장면에서 실패가 드러난다.

[화면 표시]
  고양이 위: 2D 관절 26개와 뼈대 (Colab 관절 추출 때 저장한 DLC 2D 좌표 json, 원본 영상 픽셀 좌표)
    3D 관절(viser)은 카메라 정보가 없는 공간 좌표라 영상 위치에 그대로 맞출 수 없어서 2D를 쓴다.
    뼈대 연결은 visualize_viser.py와 같다. 신뢰도 0.5 미만 관절은 그리지 않는다 (--no-skeleton 으로 끔).
  왼쪽 위: 예측 라벨과 확신도, 정답, 5개 클래스 확률 막대
    초록 = 학습 구간 안에서 정답, 빨강 = 학습 구간 안에서 오답, 회색 = 학습 구간 밖(정답을 정하지 않은 프레임)
  아래: 영상 이름·장면 종류·프레임 번호, 프레임별 예측 색 띠(흰 테두리 = 학습 구간)

[출력]  (원본 영상이 들어가므로 GitHub에 올리지 않는다 → demo_output/은 .gitignore)
  demo_output/demo.mp4          데모 영상
  demo_output/demo_frames.csv   프레임별 예측 (실패 장면을 찾을 때 쓴다)
  demo_output/demo_summary.txt  장면별 요약 (학습 구간 정확도, 구간 밖 오답 프레임 수, 최종 판정)
  클립마다 끝에 결과 카드: 최종 판정(학습 구간 프레임의 확률 평균이 가장 큰 클래스), 구간 안 프레임 정확도,
  평균 확신도, 클래스별 평균 확률. 마지막에 전체 요약 카드

실행:  python scripts/p9_demo_video.py
       python scripts/p9_demo_video.py --splits test2 --slow 1     (금요일 촬영 영상만, 원래 속도)
       --exp dist+angle+normal+vel --seed 42 로 모델을 고른다 (p7 --final 로 만든 모델)
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from features import compute_features, resolve_groups, reverse_motion, speed_change
from p2_create_dataset import SEQ_LENGTH, load_keypoints, preprocess_motion
from p3_train_mlp import ActionMLP
from p5_create_dataset_5class import CLASS_ORDER, REVERSE_MAP, SPEED_FACTOR, SPEED_MAP
from visualize_viser import CAT_CONNECTIONS

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_VIDEO_DIR = Path("G:/내 드라이브/AIML_cat_video")   # 원본 영상 (로컬 드라이브에서만 읽는다)
DEFAULT_POSE2D_DIR = Path("G:/내 드라이브/cat_poc_colab/outputs")  # Colab 추출 결과 (<영상>/<영상>_DLC_fmpose3d_animals.json)
SKEL_CONF = 0.5                                              # 이보다 신뢰도가 낮은 관절은 그리지 않는다
SKEL_COLOR = (40, 150, 255)                                  # 뼈대 색 (BGR 주황, viser 원본 뼈대와 같은 색 계열)
W, H = 1280, 720                                             # 출력 영상 크기
CLASS_COLORS = {                                             # 클래스마다 색 (BGR)
    "walking": (235, 160, 40), "fast_walking": (40, 120, 245), "sit_down": (60, 190, 60),
    "stand_up": (200, 80, 200), "head_nod": (40, 210, 230),
}
GREEN, RED, GRAY, WHITE = (60, 200, 60), (50, 50, 230), (170, 170, 170), (255, 255, 255)


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_model(run_dir):
    """p7 --final 로 저장한 모델, 표준화 통계, 클래스 이름을 읽는다."""
    with open(run_dir / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    class_names = [c for c, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    stats = np.load(run_dir / "norm_stats.npz")
    return run_dir, class_names, stats


def frame_probs(motion, fps, groups, run_dir, class_names, stats):
    """프레임마다 그 프레임을 가운데로 하는 30프레임 window의 클래스 확률. 결과 (T, 클래스 수)."""
    feats = compute_features(motion, fps, groups)                       # (T, 특징 수)
    T = len(feats)
    starts = np.arange(T - SEQ_LENGTH + 1)                              # 가능한 window 시작점 전부 (간격 1)
    X = np.stack([feats[s:s + SEQ_LENGTH] for s in starts]).astype(np.float32)
    X = (X - stats["mean"]) / stats["std"]
    model = ActionMLP(input_size=SEQ_LENGTH * X.shape[2], num_classes=len(class_names))
    model.load_state_dict(torch.load(run_dir / "model.pth", map_location="cpu", weights_only=True))
    model.eval()
    with torch.no_grad():
        win_prob = torch.softmax(model(torch.from_numpy(X)), dim=1).numpy()
    # 프레임 f → window 시작 = f - 15 (영상 앞뒤에서는 안쪽으로 민다)
    idx = np.clip(np.arange(T) - SEQ_LENGTH // 2, 0, T - SEQ_LENGTH)
    return win_prob[idx]


def load_pose2d(pose_dir, video):
    """Colab에서 저장한 DLC 2D 관절 json → (T, 26, 3) 배열 [픽셀 x, 픽셀 y, 신뢰도].
    json의 i번 관절 = Animal3D i번 관절 (convert_to_npz.py 설명과 같은 순서)."""
    path = Path(pose_dir) / video / f"{video}_DLC_fmpose3d_animals.json"
    if not path.exists():
        raise SystemExit(f"2D 관절 파일이 없습니다: {path}  (--no-skeleton 으로 뼈대 없이 만들 수 있음)")
    with open(path, encoding="utf-8") as fp:
        return np.array([fr["bodyparts"][0] for fr in json.load(fp)], dtype=float)


def draw_skeleton(img, kp):
    """원본 크기 프레임 위에 뼈대(선)와 관절(흰 점)을 그린다. 신뢰도 낮은 관절과 그 선은 생략."""
    ok = kp[:, 2] >= SKEL_CONF
    pt = [(int(round(x)), int(round(y))) for x, y, _ in kp]
    th = max(2, round(img.shape[1] / 400))                    # 1920 폭 기준 선 굵기 5
    for i, j in CAT_CONNECTIONS:
        if ok[i] and ok[j]:
            cv2.line(img, pt[i], pt[j], SKEL_COLOR, th, cv2.LINE_AA)
    for k in np.flatnonzero(ok):
        cv2.circle(img, pt[k], th + 3, WHITE, -1, cv2.LINE_AA)
        cv2.circle(img, pt[k], th + 3, SKEL_COLOR, 2, cv2.LINE_AA)


def read_video(path, pose2d=None):
    """영상을 읽어 출력 크기로 줄인다. pose2d가 있으면 줄이기 전에 원본 좌표 그대로 뼈대를 그린다."""
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if pose2d is not None and len(frames) < len(pose2d):
            draw_skeleton(f, pose2d[len(frames)])
        frames.append(cv2.resize(f, (W, H)))
    cap.release()
    return frames


def make_clips(video, label_row, kind):
    """장면 종류에 따라 (정답 라벨, 학습 구간을 바꾸는 함수, 관절 변환, 영상 프레임 변환)을 정한다."""
    s, e = int(label_row["start"]), int(label_row["end"])
    if kind == "real":
        return label_row["label"], (s, e), (lambda m: m), (lambda fr: fr)
    if kind == "reversed":
        def seg(T):
            return T - 1 - e, T - 1 - s
        return REVERSE_MAP[label_row["label"]], seg, reverse_motion, (lambda fr: fr[::-1])
    # 2배속: 관절은 features.speed_change, 영상은 같은 순간(0, 2, 4, ...번째) 프레임을 고른다
    def seg2(T):
        return int(np.ceil(s / SPEED_FACTOR)), int(np.floor(e / SPEED_FACTOR))
    pick = (lambda fr: [fr[int(round(t))] for t in np.arange(0, len(fr) - 1 + 1e-9, SPEED_FACTOR)])
    return SPEED_MAP[label_row["label"]], seg2, (lambda m: speed_change(m, SPEED_FACTOR)), pick


# ---------------------------------------------------------------- 글씨 (Noto Sans KR, 한글 + 영어 병기)
# OpenCV 기본 글꼴은 한글을 못 그려서 PIL로 그린다. 색은 BGR 그대로 쓴다 (PIL은 채널 의미를 따지지 않음).
FONT_PATH = "C:/Windows/Fonts/NotoSansKR-VF.ttf"
_FONTS = {}


def font(size, weight="Regular"):
    key = (size, weight)
    if key not in _FONTS:
        f = ImageFont.truetype(FONT_PATH, size)
        f.set_variation_by_name(weight)
        _FONTS[key] = f
    return _FONTS[key]


def put(draw, xy, text, size, color, weight="Regular", anchor="la"):
    draw.text(xy, text, font=font(size, weight), fill=tuple(int(c) for c in color), anchor=anchor)


def text_w(text, size, weight="Regular"):
    return draw_dummy.textlength(text, font=font(size, weight))


draw_dummy = ImageDraw.Draw(Image.new("RGB", (1, 1)))
CLASS_KO = {"walking": "걷기", "fast_walking": "빠른 걷기", "sit_down": "앉기", "stand_up": "일어서기",
            "head_nod": "고개 끄덕이기"}
KIND_TEXT = {"real": "원본 original", "reversed": "역재생 reversed", "sped_up": f"{SPEED_FACTOR:g}배속 x{SPEED_FACTOR:g}"}
SPLIT_TEXT = {"test": "테스트 1  Test 1", "test2": "테스트 2  Test 2 · 새 장소"}


def ko(c):
    return f"{CLASS_KO[c]} {c}"


def title_card(lines, seconds, fps):
    """lines = [(글자, 크기, 색, 굵기)] → 가운데 정렬 카드"""
    pil = Image.new("RGB", (W, H))
    d = ImageDraw.Draw(pil)
    total = sum(int(sz * 1.9) for _, sz, _, _ in lines)
    y = (H - total) // 2
    for text, sz, color, wt in lines:
        put(d, (W // 2, y), text, sz, color, wt, anchor="ma")
        y += int(sz * 1.9)
    img = np.array(pil)
    return [img] * int(seconds * fps)


def draw_overlay(img, prob, class_names, true_label, in_seg, info_text, timeline):
    out = img.copy()
    pred = class_names[int(prob.argmax())]
    conf = float(prob.max())
    color = (GREEN if pred == true_label else RED) if in_seg else GRAY

    # 왼쪽 위 반투명 패널 + 테두리, 아래 정보 띠 (도형은 OpenCV)
    x0, y0, x1, y1 = 10, 10, 540, 262
    out[y0:y1, x0:x1] = (out[y0:y1, x0:x1] * 0.3).astype(np.uint8)
    cv2.rectangle(out, (x0, y0), (x1, y1), color, 3)
    BX, BW = 235, 230                                     # 확률 막대 시작 x, 최대 길이
    for k, p in enumerate(prob):
        y = 140 + k * 24
        cv2.rectangle(out, (BX, y + 4), (BX + max(1, int(BW * p)), y + 20), CLASS_COLORS[class_names[k]], -1)
    out[H - 70:H] = (out[H - 70:H] * 0.3).astype(np.uint8)
    out[H - 30:H - 12, 20:W - 20] = timeline

    # 글씨 (PIL)
    pil = Image.fromarray(out)
    d = ImageDraw.Draw(pil)
    put(d, (26, 18), "예측 Pred", 16, GRAY, "Medium")
    put(d, (26, 38), f"{ko(pred)}  {conf:.2f}", 28, color, "Bold")
    gt = ko(true_label) if in_seg else "– 동작 구간 밖 outside"
    put(d, (26, 88), f"정답 GT   {gt}", 18, WHITE, "Medium")
    for k, (c, p) in enumerate(zip(class_names, prob)):
        y = 140 + k * 24
        put(d, (26, y), ko(c), 15, WHITE)
        put(d, (BX + max(1, int(BW * p)) + 6, y), f"{p:.2f}", 15, WHITE)
    put(d, (20, H - 64), info_text, 18, WHITE, "Medium")
    return np.array(pil)


def result_card(n, n_clips, video, kind_text, true_label, class_names, probs, seg, timeline_full):
    """클립이 끝난 뒤 보여 주는 결과 카드 (한 장).
    최종 판정 = 학습 구간 안 프레임들의 클래스 확률 평균 → 가장 큰 클래스."""
    s, e = seg
    seg_probs = probs[s:e + 1]
    mean_p = seg_probs.mean(axis=0)
    verdict = class_names[int(mean_p.argmax())]
    ok = verdict == true_label
    frame_pred = seg_probs.argmax(axis=1)
    n_ok = int((frame_pred == class_names.index(true_label)).sum())
    n_seg = len(seg_probs)
    T = len(probs)
    out_idx = [f for f in range(T) if not (s <= f <= e)]
    n_out_wrong = sum(1 for f in out_idx if class_names[int(probs[f].argmax())] != true_label)

    img = np.zeros((H, W, 3), np.uint8)
    BX, BW = 300, 520
    for k, pr in enumerate(mean_p):
        y = 470 + k * 34
        cv2.rectangle(img, (BX, y + 6), (BX + max(1, int(BW * pr)), y + 28), CLASS_COLORS[class_names[k]], -1)
    img[H - 30:H - 12, 20:W - 20] = timeline_full

    pil = Image.fromarray(img)
    d = ImageDraw.Draw(pil)
    col = GREEN if ok else RED
    put(d, (60, 40), f"결과 Result · 클립 Clip {n}/{n_clips}", 22, GRAY, "Medium")
    put(d, (60, 76), f"{video} · {kind_text}", 24, WHITE, "Medium")
    put(d, (60, 130), f"판정 Verdict   {ko(verdict)}", 40, col, "Bold")
    put(d, (60 + text_w(f"판정 Verdict   {ko(verdict)}", 40, "Bold") + 30, 130),
        "맞음 CORRECT" if ok else "틀림 WRONG", 40, col, "Bold")
    put(d, (60, 196), f"정답 GT   {ko(true_label)}", 24, CLASS_COLORS[true_label], "Medium")
    stats_ = [("구간 프레임 정확도 Frame acc", f"{n_ok}/{n_seg}  ({n_ok / max(n_seg, 1):.0%})"),
              ("평균 확신도 Mean conf", f"{seg_probs.max(axis=1).mean():.2f}")]
    for k, (lab, val) in enumerate(stats_):
        y = 262 + k * 40
        put(d, (60, y), lab, 22, GRAY)
        put(d, (440, y), val, 22, WHITE, "Bold")
    put(d, (60, 430), "평균 확률 Mean prob (동작 구간)", 18, GRAY, "Medium")
    for k, (c, pr) in enumerate(zip(class_names, mean_p)):
        y = 470 + k * 34
        put(d, (60, y + 2), ko(c), 18, WHITE)
        put(d, (BX + max(1, int(BW * pr)) + 10, y + 2), f"{pr:.2f}", 18, WHITE, "Medium")
    put(d, (20, H - 60), "프레임별 예측 Per-frame · 흰 테두리 = 동작 구간", 15, GRAY)
    return np.array(pil), verdict, ok, n_ok, n_seg


def build_timeline(probs, class_names, seg, cur):
    """프레임별 예측 클래스 색 띠. 흰 테두리 = 학습 구간, 노란 선 = 지금 프레임."""
    T = len(probs)
    width = W - 40
    bar = np.zeros((18, width, 3), np.uint8)
    for f in range(T):
        x0, x1 = int(f / T * width), int((f + 1) / T * width)
        bar[:, x0:max(x1, x0 + 1)] = CLASS_COLORS[class_names[int(probs[f].argmax())]]
    s, e = seg
    cv2.rectangle(bar, (int(s / T * width), 0), (min(int((e + 1) / T * width), width - 1), 17), WHITE, 2)
    x = int((cur + 0.5) / T * width)
    cv2.line(bar, (x, 0), (x, 17), (0, 255, 255), 3)
    return bar


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="dist+angle+normal+vel", help="최종 모델 이름 (p7 --final 에 준 이름)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--root", default=ROOT / "experiments" / "5class_E3_sitseg", help="p7 결과 최상위 폴더")
    ap.add_argument("--labels", default=ROOT / "data" / "labels_5class.csv")
    ap.add_argument("--split", default=ROOT / "data" / "split_5class.csv")
    ap.add_argument("--keypoints", default=ROOT / "data" / "keypoints")
    ap.add_argument("--video-dir", default=DEFAULT_VIDEO_DIR, help="원본 mp4 폴더")
    ap.add_argument("--pose2d-dir", default=DEFAULT_POSE2D_DIR, help="DLC 2D 관절 json 폴더 (뼈대 표시용)")
    ap.add_argument("--no-skeleton", action="store_true", help="영상 위에 관절·뼈대를 그리지 않는다")
    ap.add_argument("--splits", default="test,test2", help="데모에 쓸 분할 (학습·검증 영상은 쓰지 않는다)")
    ap.add_argument("--videos", default="", help="쉼표로 구분한 영상 이름만 데모에 넣는다 (비우면 분할의 영상 전부). 3분 안에 맞출 때 사용")
    ap.add_argument("--card-sec", type=float, default=2.5, help="클립마다 끝에 보여 주는 결과 카드 길이(초)")
    ap.add_argument("--slow", type=int, default=1, help="각 프레임을 몇 번 쓸지 (1 = 원래 속도, 2 = 0.5배속)")
    ap.add_argument("--out", default=ROOT / "demo_output" / "demo.mp4")
    a = ap.parse_args()

    splits = [s.strip() for s in a.splits.split(",")]
    if "trainval" in splits:
        raise SystemExit("데모는 학습·검증에 쓰지 않은 영상만 써야 합니다 (trainval 제외).")
    run_dir, class_names, stats = load_model(Path(a.root) / "final" / a.exp / f"seed{a.seed}")
    groups = resolve_groups(a.exp)
    labels = {r["video"]: r for r in read_csv(a.labels)}
    videos = [r for r in read_csv(a.split) if r["split"] in splits]
    if a.videos:
        keep = {v.strip() for v in a.videos.split(",") if v.strip()}
        missing = keep - {r["video"] for r in videos}
        if missing:
            raise SystemExit(f"선택한 분할에 없는 영상: {sorted(missing)}")
        videos = [r for r in videos if r["video"] in keep]
    if not videos:
        raise SystemExit(f"split {splits} 영상이 없습니다.")
    order = {c: i for i, c in enumerate(CLASS_ORDER)}

    # 장면 목록: 영상마다 원본 + (앉기면 역재생, 걷기면 2배속)
    clips = []
    for r in videos:
        row = labels[r["video"]]
        kinds = ["real"] + (["reversed"] if row["label"] in REVERSE_MAP else []) \
                         + (["sped_up"] if row["label"] in SPEED_MAP else [])
        for kind in kinds:
            clips.append((r["split"], r["video"], row, kind))
    clips.sort(key=lambda c: (c[0], order[make_clips(c[1], c[2], c[3])[0]], c[1]))

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fps_out = 30
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (W, H))
    for img in title_card([("20255736 김은재", 30, WHITE, "Medium"),
                           ("고양이 동작 인식  Cat Action Recognition", 44, WHITE, "Bold"),
                           ("걷기 · 빠른 걷기 · 앉기 · 일어서기 · 고개 끄덕이기", 26, WHITE, "Medium"),
                           ("walking · fast_walking · sit_down · stand_up · head_nod", 20, GRAY, "Regular"),
                           ("테스트 영상만  Test only · 학습/검증 미사용", 20, GRAY, "Regular")], 3, fps_out):
        writer.write(img)

    frame_rows, summary, verdicts = [], [], []
    for n, (split, video, row, kind) in enumerate(clips, 1):
        true_label, seg_fn, motion_fn, frame_fn = make_clips(video, row, kind)
        xyz, conf, fps = load_keypoints(Path(a.keypoints) / f"{video}.npz")
        motion = motion_fn(preprocess_motion(xyz, conf, fps))
        pose2d = None if a.no_skeleton else load_pose2d(a.pose2d_dir, video)
        frames = frame_fn(read_video(Path(a.video_dir) / f"{video}.mp4", pose2d))
        T = min(len(motion), len(frames))
        if T < SEQ_LENGTH:
            print(f"skip {video} ({kind}): {T} frames < {SEQ_LENGTH}")
            continue
        motion, frames = motion[:T], frames[:T]
        seg = seg_fn(T) if callable(seg_fn) else seg_fn
        seg = (max(0, seg[0]), min(T - 1, seg[1]))
        probs = frame_probs(motion, fps, groups, run_dir, class_names, stats)

        kind_text = KIND_TEXT[kind]
        for img in title_card([(f"클립 Clip {n}/{len(clips)} · {SPLIT_TEXT[split]}", 22, GRAY, "Medium"),
                               (f"{video} · {kind_text}", 28, WHITE, "Medium"),
                               (f"정답 GT   {ko(true_label)}", 36, CLASS_COLORS[true_label], "Bold")], 1.5, fps_out):
            writer.write(img)

        correct_in, n_in, wrong_out = 0, 0, 0
        for f in range(T):
            in_seg = seg[0] <= f <= seg[1]
            pred = class_names[int(probs[f].argmax())]
            n_in += in_seg
            correct_in += in_seg and pred == true_label
            wrong_out += (not in_seg) and pred != true_label
            frame_rows.append({"clip": n, "split": split, "video": video, "kind": kind, "frame": f,
                               "in_labeled_segment": int(in_seg), "true": true_label, "pred": pred,
                               "conf": round(float(probs[f].max()), 4),
                               **{f"p_{c}": round(float(p), 4) for c, p in zip(class_names, probs[f])}})
            info = f"{video} · {kind_text} · 프레임 frame {f + 1}/{T}"
            img = draw_overlay(frames[f], probs[f], class_names, true_label, in_seg, info,
                               build_timeline(probs, class_names, seg, f))
            for _ in range(a.slow):
                writer.write(img)
        # 클립 끝: 결과 카드 (최종 판정과 세부 수치)
        tl = build_timeline(probs, class_names, seg, -10)
        card, verdict, ok, _, _ = result_card(n, len(clips), video, kind_text, true_label, class_names, probs, seg, tl)
        for _ in range(int(a.card_sec * fps_out)):
            writer.write(card)
        verdicts.append((split, ok))
        summary.append(f"clip {n:2d} [{split}] {video:26s} {kind:9s} true={true_label:13s} "
                       f"labeled segment acc {correct_in}/{n_in} ({correct_in / max(n_in, 1):.2f}), "
                       f"outside-segment frames predicted != true: {wrong_out}/{T - n_in}, "
                       f"verdict={verdict} ({'ok' if ok else 'WRONG'})")
        print(summary[-1])
    # 마지막: 전체 요약 카드
    lines = [("요약 Summary · 클립 판정 Clip verdict", 36, WHITE, "Bold")]
    for sp in ("test", "test2"):
        v = [ok for s_, ok in verdicts if s_ == sp]
        if v:
            lines.append((f"{SPLIT_TEXT[sp]}   {sum(v)}/{len(v)} 맞음 correct", 28, GREEN if all(v) else WHITE, "Medium"))
    lines.append(("판정 = 동작 구간 프레임의 평균 확률  (verdict = mean prob)", 18, GRAY, "Regular"))
    lines.append(("데모: 매 프레임 예측 · 보고서 수치: 15프레임 간격 1초 window", 18, GRAY, "Regular"))
    for img in title_card(lines, a.card_sec + 1, fps_out):
        writer.write(img)
    writer.release()

    with open(out_path.with_name("demo_frames.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(frame_rows[0].keys()))
        w.writeheader()
        w.writerows(frame_rows)
    total = sum(1 for _ in frame_rows) * a.slow / fps_out + 3 + (1.5 + a.card_sec) * len(clips) + a.card_sec + 1
    with open(out_path.with_name("demo_summary.txt"), "w", encoding="utf-8") as f:
        f.write(f"model: {a.exp} seed {a.seed} | splits: {splits} | slow x{a.slow} | length ≈ {total:.0f} s\n")
        f.write("\n".join(summary) + "\n")
    print(f"\nsaved: {out_path}  (약 {total:.0f}초)")


if __name__ == "__main__":
    main()
