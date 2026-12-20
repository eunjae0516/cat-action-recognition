"""
고양이 3D 관절을 viser(웹 브라우저 3D 뷰어)로 재생한다 (PoC 3단계)

[무엇을 하나]
data/keypoints/<영상이름>.npz 를 읽어서
26개 관절(점)과 뼈대(선)를 3D로 보여 준다. 왼쪽은 원본, 오른쪽은 떨림을 줄인(스무딩) 결과다.
  - 점 색깔 = 2D 신뢰도. 초록에 가까울수록 확실하고, 빨강에 가까울수록 불확실한 관절이다.
  - 화면 오른쪽 패널: 영상 선택, 재생/정지, 프레임 슬라이더, 위쪽 방향 선택
  - 재생 방식: 원본 / 역재생(= 일어서기 데이터) / 2배속(= 빠른 걷기 데이터)
    역재생본과 2배속본은 파일로 저장하지 않고 학습 데이터를 만들 때(p5) 원본에서 계산한다.
    여기서도 같은 함수(features.reverse_motion, speed_change)로 만들어 보여 준다.
  - "학습 구간만": labels_5class.csv의 start~end만 보여 준다 (p5와 같은 순서: 구간 자르기 → 역재생/배속)

[실행 환경]
viser가 설치된 기존 환경 cau_AIML에서 실행한다 (numpy, viser만 쓴다)
    conda activate cau_AIML
    python scripts/visualize_viser.py
브라우저에서 http://localhost:8080 을 연다.
"""

import csv
import time
from pathlib import Path

import numpy as np
import viser

from features import reverse_motion, speed_change  # 학습 데이터 만들 때와 같은 함수
from preprocess import clean, fill_nan  # 같은 폴더의 전처리 코드

BASE_DIR = Path(__file__).resolve().parent
KEYPOINT_DIR = BASE_DIR.parent / "data" / "keypoints"  # 이 저장소의 관절 데이터 폴더
LABELS_CSV = BASE_DIR.parent / "data" / "labels_5class.csv"  # 학습 구간(start, end)
MODES = ["원본", "역재생 (일어서기)", "2배속 (빠른 걷기)"]
FPS = 30

# 관절 번호 = Animal3D 26관절 순서 (convert_to_npz.py의 JOINT_NAMES와 같다)
L_EYE, R_EYE, MOUTH_MID, L_FPAW, R_FPAW = 0, 1, 2, 3, 4
L_BPAW, R_BPAW, TAIL_BASE, L_FTHIGH, R_FTHIGH = 5, 6, 7, 8, 9
L_BTHIGH, R_BTHIGH, L_SHO, R_SHO = 10, 11, 12, 13
L_FKNEE, R_FKNEE, L_BKNEE, R_BKNEE = 14, 15, 16, 17
NECK, TAIL_END, L_EAR, R_EAR, L_MOUTH, R_MOUTH, NOSE, TAIL_MID = 18, 19, 20, 21, 22, 23, 24, 25

# 고양이 뼈대: 어떤 두 관절을 선으로 이을지. FMPose3D가 학습할 때 쓴 뼈대 그래프
# (fmpose3d/animals/models/graph_frames.py의 neighbour_base)를 그대로 옮겼다.
CAT_CONNECTIONS = [
    # 머리: 코 → 눈 → 귀, 코 → 입
    (NOSE, L_EYE), (NOSE, R_EYE), (L_EYE, L_EAR), (R_EYE, R_EAR),
    (NOSE, MOUTH_MID), (MOUTH_MID, L_MOUTH), (MOUTH_MID, R_MOUTH), (NOSE, NECK),
    # 앞다리: 목 → 어깨 → 허벅지 → 무릎 → 앞발
    (NECK, L_SHO), (L_SHO, L_FTHIGH), (L_FTHIGH, L_FKNEE), (L_FKNEE, L_FPAW),
    (NECK, R_SHO), (R_SHO, R_FTHIGH), (R_FTHIGH, R_FKNEE), (R_FKNEE, R_FPAW),
    # 등줄기와 뒷다리: 목 → 꼬리 시작 → 허벅지 → 무릎 → 뒷발
    (NECK, TAIL_BASE),
    (TAIL_BASE, L_BTHIGH), (L_BTHIGH, L_BKNEE), (L_BKNEE, L_BPAW),
    (TAIL_BASE, R_BTHIGH), (R_BTHIGH, R_BKNEE), (R_BKNEE, R_BPAW),
    # 꼬리: 시작 → 중간 → 끝
    (TAIL_BASE, TAIL_MID), (TAIL_MID, TAIL_END),
]
N_JOINTS = 26


OFFSET = 0.6  # 원본(왼쪽)과 스무딩(오른쪽)을 x축으로 벌려 놓는 거리


def load_sequence(npz_path):
    """npz([frame, landmark, x, y, z, conf] 행들) → 원본 좌표, 스무딩 좌표 (T,26,3), 신뢰도 (T,26)."""
    npz = np.load(npz_path)
    data = npz["data"]
    fps = float(npz["fps"]) if "fps" in npz.files else 30.0  # --fps로 줄여 추출했으면 그 값
    T = int(data[:, 0].max()) + 1
    raw = fill_nan(data[:, 2:5].reshape(T, N_JOINTS, 3))  # 빈 값(NaN)은 앞뒤 값으로 채운다
    conf = np.nan_to_num(data[:, 5].reshape(T, N_JOINTS), nan=0.0)
    smoothed = clean(raw, conf, fps=fps)  # 가려진 관절 정리 + 떨림 줄이기 (preprocess.py)

    # 보기 좋게 정리: 영상 전체의 중심을 원점으로 옮기고, 몸길이(목~꼬리 시작)가 약 0.5가 되게 크기를 맞춘다.
    # (전체 영상에 같은 값을 쓰므로 프레임 사이의 움직임은 그대로 보존된다)
    center = raw.reshape(-1, 3).mean(axis=0)
    body = np.median(np.linalg.norm(raw[:, NECK] - raw[:, TAIL_BASE], axis=1))
    scale = 0.5 / body if body > 1e-8 else 1.0
    raw = (raw - center) * scale
    smoothed = (smoothed - center) * scale
    return raw, smoothed, conf, fps


def load_segments():
    """labels_5class.csv → {영상 이름: (start, end, 라벨)}. 파일이 없으면 빈 dict."""
    if not LABELS_CSV.exists():
        return {}
    with open(LABELS_CSV, encoding="utf-8") as f:
        return {r["video"]: (int(r["start"]), int(r["end"]), r["label"]) for r in csv.DictReader(f)}


def make_view(seq, mode, segment):
    """원본 시퀀스 → 화면에 보여 줄 시퀀스. 구간 자르기 → 역재생 또는 2배속 (p5와 같은 순서)."""
    raw, smoothed, conf, fps = seq
    if segment is not None:
        s, e = segment
        raw, smoothed, conf = raw[s:e + 1], smoothed[s:e + 1], conf[s:e + 1]
    if mode == MODES[1]:
        raw, smoothed, conf = reverse_motion(raw), reverse_motion(smoothed), reverse_motion(conf)
    elif mode == MODES[2]:
        raw, smoothed, conf = speed_change(raw, 2.0), speed_change(smoothed, 2.0), speed_change(conf, 2.0)
    return raw, smoothed, conf, fps


def conf_to_color(conf):
    """신뢰도 0 → 빨강, 1 → 초록."""
    c = np.clip(conf, 0, 1)[:, None]
    return (1 - c) * np.array([1.0, 0.2, 0.2]) + c * np.array([0.2, 0.9, 0.3])


def main():
    npz_files = sorted(KEYPOINT_DIR.glob("*.npz"))
    if not npz_files:
        print("표시할 결과가 없습니다. data/keypoints/ 에 .npz 파일이 있는지 확인하세요.")
        return
    sequences = {p.stem: load_sequence(p) for p in npz_files}
    names = list(sequences)
    segments = load_segments()
    view = {"seq": sequences[names[0]]}   # 지금 화면에 보여 주는 시퀀스 (영상·재생 방식이 바뀌면 다시 만든다)

    server = viser.ViserServer(port=8080)
    print("브라우저에서 http://localhost:8080 을 여세요. (종료: Ctrl+C)")

    def set_up(direction):
        """위쪽 방향을 정하고, 그에 수직인 평면에 바닥 격자를 다시 그린다 (같은 이름이면 덮어쓴다)."""
        server.scene.set_up_direction(direction)
        plane = {"x": "yz", "y": "xz", "z": "xy"}[direction[1]]
        server.scene.add_grid("/grid", width=2.0, height=2.0, plane=plane, cell_size=0.1)

    def make_skeleton(name, bone_color):
        """관절 점과 뼈대 선을 처음에 한 번 만든다. 이후에는 매 프레임 좌표만 바꾼다."""
        pts = server.scene.add_point_cloud(
            f"/{name}/joints", points=np.zeros((N_JOINTS, 3)), colors=np.zeros((N_JOINTS, 3)), point_size=0.03
        )
        bones = server.scene.add_line_segments(
            f"/{name}/bones",
            points=np.zeros((len(CAT_CONNECTIONS), 2, 3)),
            colors=np.array(bone_color),
            thickness=3.0,
            thickness_units="screen",
        )
        return pts, bones

    raw_skel = make_skeleton("raw", [1.0, 0.6, 0.2])         # 왼쪽: 원본 (주황 뼈대)
    smooth_skel = make_skeleton("smooth", [0.3, 0.7, 1.0])   # 오른쪽: 스무딩 (파랑 뼈대)

    # 오른쪽 패널 GUI
    gui_video = server.gui.add_dropdown("영상", names, initial_value=names[0])
    gui_play = server.gui.add_checkbox("재생", True)
    gui_mode = server.gui.add_dropdown("재생 방식", MODES, initial_value=MODES[0])
    gui_seg = server.gui.add_checkbox("학습 구간만", False)
    gui_info = server.gui.add_markdown("")
    gui_frame = server.gui.add_slider("프레임", 0, len(sequences[names[0]][0]) - 1, 1, 0)
    gui_up = server.gui.add_dropdown("위쪽 방향", ["-y", "+y", "+z", "-z", "+x", "-x"], initial_value="-y")
    server.gui.add_markdown(
        "**왼쪽 주황 뼈대** = 원본 / **오른쪽 파랑 뼈대** = 전처리 "
        "(신뢰도 낮은 관절 정리 + 3Hz 스무딩)\n\n"
        "점 색: **초록** = 신뢰도 높음, **빨강** = 낮음"
    )

    def refresh(_=None):
        """영상, 재생 방식, 구간 선택이 바뀌면 보여 줄 시퀀스를 다시 만든다."""
        name = gui_video.value
        seg = segments.get(name)
        use_seg = gui_seg.value and seg is not None
        view["seq"] = make_view(sequences[name], gui_mode.value, seg[:2] if use_seg else None)
        n = len(view["seq"][0])
        label = seg[2] if seg else "라벨 없음"
        rng = f"{seg[0]}~{seg[1]}" if seg else "-"
        gui_info.content = (f"라벨: **{label}** / 학습 구간: {rng}프레임 / 지금 보이는 프레임 수: {n}"
                            + ("" if seg or not gui_seg.value else "\n\n(이 영상은 labels_5class.csv에 없어 전체를 보여 줌)"))
        gui_frame.max = n - 1
        gui_frame.value = 0

    gui_video.on_update(refresh)
    gui_mode.on_update(refresh)
    gui_seg.on_update(refresh)
    refresh()

    @gui_up.on_update
    def _(_):
        set_up(gui_up.value)

    set_up(gui_up.value)

    def draw_one(skel, pts, colors):
        joints, bones = skel
        joints.points = pts
        joints.colors = colors
        bones.points = np.array([[pts[a], pts[b]] for a, b in CAT_CONNECTIONS])

    def draw(t):
        raw, smoothed, conf, _ = view["seq"]
        colors = conf_to_color(conf[t])
        shift = np.array([OFFSET, 0.0, 0.0])
        draw_one(raw_skel, raw[t] - shift, colors)
        draw_one(smooth_skel, smoothed[t] + shift, colors)

    try:
        while True:
            if gui_play.value:
                gui_frame.value = (gui_frame.value + 1) % (gui_frame.max + 1)
            draw(min(int(gui_frame.value), len(view["seq"][0]) - 1))
            time.sleep(1 / view["seq"][3])  # 영상의 실제 fps 속도로 재생
    except KeyboardInterrupt:
        print("종료합니다.")


if __name__ == "__main__":
    main()
