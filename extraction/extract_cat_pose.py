"""
고양이 관절 추출 (PoC 1단계)

[무엇을 하나]
videos/ 폴더의 고양이 영상마다 DeepLabCut의 FMPose3D 경로를 실행한다.
  1) 2D: SuperAnimal-Quadruped 모델이 영상의 각 프레임에서 26개 관절의 (x, y) 픽셀 좌표와 신뢰도를 찾는다.
  2) 3D: FMPose3D가 그 2D 좌표를 3D 좌표 (x, y, z)로 "들어 올린다"(lifting).
     카메라 한 대로 찍은 영상이라 깊이(z)는 직접 측정한 값이 아니라 모델이 추정한 값이다.

[실행 환경]
conda 환경 cat_pose (deeplabcut 3.0.2, fmpose3d 0.0.10, torch 2.10 CPU)
    conda activate cat_pose
    python extract_cat_pose.py                     # videos/ 안의 모든 영상
    python extract_cat_pose.py cat_walking_01.mp4  # 특정 영상만
    python extract_cat_pose.py cat_lying_01.mp4 --seconds 8   # 앞 8초만 (CPU라 오래 걸려서)
    python extract_cat_pose.py --fps 15                       # 2장마다 1장만 → 시간 절반

[왜 느린가 (실측)]
한 프레임에 약 4.7초. 그중 약 70%(3.3초)가 고양이 위치를 찾는 검출기(Faster R-CNN ResNet50)이고,
3D 변환은 0.1초뿐이다. 모델이 내부에서 이미지를 줄여 쓰므로 영상 해상도를 낮춰도 빨라지지 않는다.
→ 처리할 프레임 수 자체를 줄이는 것(--fps, --seconds)이 가장 확실하다.

[결과] outputs/<영상이름>/ 에 저장
  <영상이름>_DLC_fmpose3d_animals.h5 / .json      : 2D 좌표 + 신뢰도
  <영상이름>_DLC_fmpose3d_animals_3d.h5 / _3d.json : 3D 좌표
  <영상이름>_DLC_fmpose3d_animals_labeled.mp4      : 관절점을 그린 영상
"""

import argparse
from pathlib import Path

import cv2
import deeplabcut

# 경로는 이 파일 위치 기준(상대경로)이다. 그래서 프로젝트 폴더를 다른 컴퓨터로 옮겨도 그대로 동작한다.
BASE_DIR = Path(__file__).resolve().parent
VIDEO_DIR = BASE_DIR / "videos"
OUTPUT_DIR = BASE_DIR / "outputs"
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}

MODEL_NAME = "fmpose3d_animals"  # 3D 26관절(Animal3D 형식) 모델
BATCH_SIZE = 8                   # 한 번에 처리할 프레임 수. 메모리가 부족하면 줄인다.


def find_videos(names):
    """실행 인자로 영상 이름을 주면 그 영상만, 없으면 videos/ 안의 모든 영상을 고른다."""
    if names:
        return [VIDEO_DIR / n for n in names]
    return sorted(p for p in VIDEO_DIR.iterdir() if p.suffix.lower() in VIDEO_EXTS)


def prepare_video(src, dest_dir, seconds=None, target_fps=None):
    """처리 시간을 줄이려고 영상을 줄인 사본을 dest_dir에 만든다. 원본은 건드리지 않는다.

    seconds   : 앞에서부터 몇 초만 쓸지 (None이면 전체)
    target_fps: 초당 몇 프레임만 쓸지. 예) 30fps 원본에 15를 주면 2장마다 1장만 남긴다 (None이면 그대로)
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    out_path = dest_dir / src.name
    cap = cv2.VideoCapture(str(src))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    step = max(1, int(round(src_fps / target_fps))) if target_fps else 1  # 몇 장마다 1장 남길지
    out_fps = src_fps / step
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, size)
    n_read_max = int(round(seconds * src_fps)) if seconds else None
    i = kept = 0
    while n_read_max is None or i < n_read_max:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            writer.write(frame)
            kept += 1
        i += 1
    cap.release()
    writer.release()
    print(f"원본 {i}프레임 중 {kept}프레임 사용 ({out_fps:.0f}fps): {out_path}")
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("videos", nargs="*", help="videos/ 안의 영상 파일 이름 (없으면 전부)")
    parser.add_argument("--seconds", type=float, default=None, help="앞에서부터 몇 초만 쓸지 (없으면 전체)")
    parser.add_argument("--fps", type=float, default=None, help="초당 몇 프레임만 쓸지, 예) 15 (없으면 원본 그대로)")
    args = parser.parse_args()

    videos = find_videos(args.videos)
    if not videos:
        print(f"영상이 없습니다. {VIDEO_DIR} 에 영상을 넣어 주세요.")
        return

    for video in videos:
        if not video.exists():
            print(f"[건너뜀] 파일이 없습니다: {video}")
            continue
        dest = OUTPUT_DIR / video.stem  # 영상마다 결과 폴더를 따로 둔다
        print(f"\n=== {video.name} → {dest} ===")
        if args.seconds or args.fps:
            video = prepare_video(video, dest / "trimmed", args.seconds, args.fps)
        deeplabcut.video_inference_superanimal(
            videos=[str(video)],
            superanimal_name="superanimal_quadruped",
            model_name=MODEL_NAME,
            batch_size=BATCH_SIZE,
            dest_folder=str(dest),
            device="cpu",                # 이 노트북에는 NVIDIA GPU가 없다
            create_labeled_video=True,   # 관절점을 그린 확인용 영상도 만든다
            fmpose_return_3d=True,
        )


if __name__ == "__main__":
    main()
