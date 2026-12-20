"""보고서(PPT)용 그림 만들기.

- 원본 영상 프레임이 들어가는 그림은 report_output/에 저장한다 (.gitignore, GitHub에 올리지 않음).
- 실행: python scripts/make_report_figures.py [--video-dir "G:/내 드라이브/AIML_cat_video"]

만드는 것
  sit_frames.png      앉기 구간 수정(E3) 전후: catA_sit_left_4 프레임 모음
  catB_nod_frames.png 오분류 영상 catB_head_down_right_1 프레임 모음
  paw_speed.csv       영상별 평균 발 속력 (walking vs fast_walking, E4 원인 분석)
  demo_sheet.png      데모 영상 1초 간격 모음 (캡처 고르기용)
  demo_XXs.png        데모 영상 캡처 (--demo-times로 지정)
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report_output"


def read_frame(video, idx):
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"{video} 프레임 {idx}를 읽지 못함")
    return img


def put_label(img, text, ok_color=(255, 255, 255)):
    """프레임 위쪽에 검은 띠 + 흰 글씨. 한글은 OpenCV가 못 그리므로 PIL 사용."""
    from PIL import Image, ImageDraw, ImageFont
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    font = ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf", max(18, img.shape[1] // 22))
    h = int(font.size * 1.6)
    d.rectangle([0, 0, pil.width, h], fill=(0, 0, 0))
    d.text((12, (h - font.size) // 2 - 2), text, font=font, fill=ok_color)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def grid(video, items, cols, width=640):
    """items = [(프레임 번호, 라벨, 색)] → 한 장의 격자 그림"""
    tiles = []
    for idx, text, color in items:
        img = read_frame(video, idx)
        h = int(img.shape[0] * width / img.shape[1])
        img = cv2.resize(img, (width, h))
        tiles.append(put_label(img, text, color))
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    return np.vstack(rows)


def paw_speed():
    """E4 원인 분석: 영상별 평균 발 속력 (xyz+vel 데이터셋의 마지막 열 = paw_speed, 표준화 전 값)"""
    ds = ROOT / "experiments/5class_E3_sitseg/datasets/xyz+vel"
    X = np.load(ds / "X.npy")
    rows = list(csv.DictReader(open(ds / "window_index.csv", encoding="utf-8")))
    out = {}
    for r, x in zip(rows, X):
        if r["label"] in ("walking", "fast_walking"):
            out.setdefault((r["video"], r["label"], r["split"]), []).append(x[:, -1].mean())
    with open(OUT / "paw_speed.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video", "label", "split", "n_windows", "mean_paw_speed"])
        for (v, lab, sp), vals in sorted(out.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            w.writerow([v, lab, sp, len(vals), round(float(np.mean(vals)), 3)])
    for lab in ("walking", "fast_walking"):
        vals = [np.mean(v) for k, v in out.items() if k[1] == lab and k[2] == "trainval"]
        print(f"paw speed {lab}: {min(vals):.2f} ~ {max(vals):.2f} (trainval {len(vals)}개 영상)")


def demo(times):
    video = ROOT / "demo_output/demo.mp4"
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    # 1초 간격 모음 (캡처 고르기용)
    thumbs = []
    for s in range(int(n / fps)):
        img = cv2.resize(read_frame(video, int(s * fps)), (480, 270))
        cv2.putText(img, f"{s}s", (8, 262), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        thumbs.append(img)
    while len(thumbs) % 6:
        thumbs.append(np.zeros_like(thumbs[0]))
    sheet = np.vstack([np.hstack(thumbs[i:i + 6]) for i in range(0, len(thumbs), 6)])
    cv2.imwrite(str(OUT / "demo_sheet.png"), sheet)
    for t in times:
        cv2.imwrite(str(OUT / f"demo_{t:05.1f}s.png"), read_frame(video, int(t * fps)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video-dir", default="G:/내 드라이브/AIML_cat_video")
    ap.add_argument("--demo-times", default="", help="데모 캡처 시각(초), 쉼표로 구분")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    vd = Path(args.video_dir)
    white, green, gray = (255, 255, 255), (120, 230, 120), (200, 200, 200)

    # E3: 앉기 구간 수정 전(4~106) vs 후(15~50) — data/labels_5class.csv, experiments/5class/labels_5class_E1E2.csv
    img = grid(vd / "catA_sit_left_4.mp4", [
        (4, "4: 이전 구간 시작 (걷는 중)", gray),
        (15, "15: 새 구간 시작", green),
        (32, "32: 앉는 중", green),
        (50, "50: 새 구간 끝 (앉아 멈춤+5)", green),
        (78, "78: 이전 구간 (앉은 뒤)", gray),
        (106, "106: 이전 구간 끝", gray),
    ], cols=3)
    cv2.imwrite(str(OUT / "sit_frames.png"), img)

    # 오분류: catB_head_down_right_1 (라벨 구간 0~109)
    img = grid(vd / "catB_head_down_right_1.mp4", [
        (0, "0: 끄덕이기 전 (두리번)", gray), (22, "22: 끄덕이기 전 (두리번)", gray),
        (44, "44: 끄덕이기 전 (두리번)", gray), (60, "60: 끄덕이기", green),
        (80, "80: 끄덕이기", green), (100, "100: 끄덕이기", green),
    ], cols=3)
    cv2.imwrite(str(OUT / "catB_nod_frames.png"), img)

    paw_speed()
    demo([float(t) for t in args.demo_times.split(",") if t])
    print("saved →", OUT)


if __name__ == "__main__":
    main()
