"""
DLC 출력(h5) → 교수님 코드 형식(.npz / .npy / .csv)으로 변환 + 추출 품질 요약 (PoC 2단계)

[무엇을 하나]
outputs/<영상이름>/ 안의 2D h5(좌표 + 신뢰도)와 3D h5(x, y, z)를 읽어서
  - <영상이름>.npz : 교수님 p1과 같은 형식. data 배열의 각 행이 [frame, landmark, x, y, z, confidence]
  - <영상이름>.npy : (T, 26, 3) 3D 좌표 배열 (T = 프레임 수)
  - <영상이름>_3d.csv : 사람이 엑셀로 열어 볼 수 있는 프레임별 좌표 표
를 만들고, 관절 추출이 잘 됐는지 숫자로 요약해 출력한다.

[주의]
- 3D 변환이 실패한 프레임은 NaN(빈 값)으로 남긴다. 빈칸 채우기(보간)는 다음 단계의 전처리에서 한다.
- ★ DLC 3.0.2가 h5에 붙이는 관절 이름표(DLC_NAMES)는 틀렸다. 모델이 실제로 내보내는 순서는
  Animal3D 순서(JOINT_NAMES)이다. (fmpose3d 패키지의 configs/sa_finetune_hrnet_w32.yaml과
  models/graph_frames.py로 확인했고, 영상 위에 뼈대를 그려 맞는지도 확인했다.)
  그래서 h5의 i번째 이름표 열 = 실제로는 Animal3D i번 관절로 읽는다.
- DLC의 3D 표는 컬럼이 역순으로 쌓여 있어서, 위치가 아니라 이름표(DLC_NAMES[i])로 열을 고른다.

실행: python convert_to_npz.py   (cat_pose 환경. outputs/ 아래 모든 영상 결과를 변환)
"""

from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_TAG = "DLC_fmpose3d_animals"

# DLC가 h5에 붙이는 이름표 (deeplabcut/.../fmpose_3d/fmpose3d.py). 열을 찾는 데만 쓴다. 뜻은 틀렸다.
DLC_NAMES = [
    "left_eye", "right_eye", "nose", "neck", "root_of_tail",
    "left_shoulder", "left_elbow", "left_front_paw",
    "right_shoulder", "right_elbow", "right_front_paw",
    "left_hip", "left_knee", "left_back_paw",
    "right_hip", "right_knee", "right_back_paw",
    "withers", "throat", "left_ear", "right_ear", "mouth", "chin",
    "left_hock", "right_hock", "tail_tip",
]

# 실제 관절 의미 = Animal3D 26관절 순서 (fmpose3d/animals/models/graph_frames.py)
JOINT_NAMES = [
    "left_eye", "right_eye", "mouth_mid", "left_front_paw", "right_front_paw",          # 0-4
    "left_back_paw", "right_back_paw", "tail_base", "left_front_thigh", "right_front_thigh",  # 5-9
    "left_back_thigh", "right_back_thigh", "left_shoulder", "right_shoulder",            # 10-13
    "left_front_knee", "right_front_knee", "left_back_knee", "right_back_knee",          # 14-17
    "neck", "tail_end", "left_ear", "right_ear", "left_mouth", "right_mouth",            # 18-23
    "nose", "tail_mid",                                                                  # 24-25
]
N_JOINTS = len(JOINT_NAMES)  # 26
CONF_CUTOFF = 0.5  # 신뢰도가 이보다 낮으면 "불확실한 관절"로 센다 (품질 요약용 기준)


def first_individual(df):
    """여러 마리용 표(individuals 단계가 있음)면 첫 번째 개체만 남긴다."""
    if "individuals" in df.columns.names:
        first = df.columns.get_level_values("individuals")[0]
        df = df.xs(first, axis=1, level="individuals")
    return df


def table_to_array(df, coords):
    """표에서 coords 값을 뽑아 (T, 26, len(coords)) 배열로 만든다. 결과의 j번 = Animal3D j번 관절."""
    df = first_individual(df)
    df = df.droplevel("scorer", axis=1)  # 맨 위 'scorer' 단계는 모델 이름뿐이라 버린다
    arr = np.stack(
        [df[(name, c)].to_numpy(dtype=float) for name in DLC_NAMES for c in coords], axis=1
    )
    return arr.reshape(len(df), N_JOINTS, len(coords))


def read_fps(folder, stem):
    """실제로 추출에 쓴 영상의 fps. 줄인 사본(trimmed/)이 있으면 그것, 없으면 videos/의 원본."""
    import cv2
    for p in [folder / "trimmed" / f"{stem}.mp4", BASE_DIR / "videos" / f"{stem}.mp4"]:
        if p.exists():
            return float(cv2.VideoCapture(str(p)).get(cv2.CAP_PROP_FPS))
    return 30.0


def convert_one(folder):
    stem = folder.name
    df2 = pd.read_hdf(folder / f"{stem}_{MODEL_TAG}.h5")
    df3 = pd.read_hdf(folder / f"{stem}_{MODEL_TAG}_3d.h5")

    xy_conf = table_to_array(df2, ["x", "y", "likelihood"])  # (T, 26, 3): 픽셀 x, y, 신뢰도
    xyz = table_to_array(df3, ["x", "y", "z"])              # (T, 26, 3): 3D 좌표
    T = xyz.shape[0]
    conf = xy_conf[:, :, 2]

    # 1) 교수님 형식 .npz: 행마다 [frame, landmark, x, y, z, confidence]
    frame_idx = np.repeat(np.arange(T), N_JOINTS)
    joint_idx = np.tile(np.arange(N_JOINTS), T)
    rows = np.column_stack([frame_idx, joint_idx, xyz.reshape(-1, 3), conf.reshape(-1)])
    # fps도 같이 저장한다 (--fps 15로 추출했으면 15). 스무딩 필터와 재생 속도가 이 값을 쓴다.
    # 교수님 p2는 "data"만 읽으므로 키를 하나 더 넣어도 문제없다.
    np.savez(folder / f"{stem}.npz", data=rows, fps=read_fps(folder, stem))

    # 2) (T, 26, 3) 배열 .npy, 3) 확인용 CSV
    np.save(folder / f"{stem}.npy", xyz)
    cols = [f"{n}_{c}" for n in JOINT_NAMES for c in ("x", "y", "z")]
    pd.DataFrame(xyz.reshape(T, -1), columns=cols).rename_axis("frame").to_csv(folder / f"{stem}_3d.csv")

    # 품질 요약 -----------------------------------------------------------
    nan_frames = np.isnan(xyz).any(axis=(1, 2)).mean()          # 3D가 비어 있는 프레임 비율
    low_conf = (conf < CONF_CUTOFF).mean()                        # 신뢰도 낮은 관절 비율

    # (1) 2D 떨림: 신뢰도 높은 관절이 한 프레임 사이에 몇 픽셀 움직였나 (작을수록 안정적)
    xy = xy_conf[:, :, :2]
    step2d = np.linalg.norm(np.diff(xy, axis=0), axis=2)          # (T-1, 26)
    sure = (conf[1:] >= CONF_CUTOFF) & (conf[:-1] >= CONF_CUTOFF)
    jitter2d = np.median(step2d[sure]) if sure.any() else np.nan

    # (2) 3D 안정성: 실제 뼈는 길이가 변하지 않는다. 그래서 프레임마다 뼈 길이가 얼마나 달라지는지
    #     (변동계수 = 표준편차 / 평균)를 본다. 0에 가까울수록 3D가 안정적이다.
    # 다리 뼈들: 앞다리 어깨-허벅지-무릎-발, 뒷다리 허벅지-무릎-발 (Animal3D 번호)
    bones = [(12, 8), (8, 14), (14, 3), (13, 9), (9, 15), (15, 4), (10, 16), (16, 5), (11, 17), (17, 6)]
    cvs = []
    for a, b in bones:
        L = np.linalg.norm(xyz[:, a] - xyz[:, b], axis=1)
        cvs.append(np.nanstd(L) / np.nanmean(L))
    bone_cv = float(np.mean(cvs))

    print(f"\n=== {stem}: {T} 프레임 ({read_fps(folder, stem):.0f}fps) ===")
    print(f"  3D 좌표 범위  x[{np.nanmin(xyz[...,0]):.3f}, {np.nanmax(xyz[...,0]):.3f}] "
          f"y[{np.nanmin(xyz[...,1]):.3f}, {np.nanmax(xyz[...,1]):.3f}] "
          f"z[{np.nanmin(xyz[...,2]):.3f}, {np.nanmax(xyz[...,2]):.3f}]")
    print(f"  3D 빈 프레임 {nan_frames:.1%} | 신뢰도<{CONF_CUTOFF} 관절 {low_conf:.1%}")
    print(f"  2D 떨림(신뢰도 높은 관절, 프레임당 이동) 중앙값 {jitter2d:.1f}px | 3D 다리 뼈 길이 변동 {bone_cv:.0%}")
    print("  관절별 평균 신뢰도 (낮은 순 5개):")
    mean_conf = np.nanmean(conf, axis=0)
    for j in np.argsort(mean_conf)[:5]:
        print(f"    {JOINT_NAMES[j]:16s} {mean_conf[j]:.2f}")


def main():
    folders = sorted(p for p in OUTPUT_DIR.iterdir() if (p / f"{p.name}_{MODEL_TAG}_3d.h5").exists())
    if not folders:
        print("변환할 결과가 없습니다. 먼저 extract_cat_pose.py를 실행하세요.")
    for f in folders:
        convert_one(f)


if __name__ == "__main__":
    main()
