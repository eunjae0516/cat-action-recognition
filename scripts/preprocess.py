"""
관절 좌표 전처리: 빈 값 채우기 + 떨림 줄이기 (스무딩)

[왜 떨리나]
FMPose3D는 프레임마다 3D를 "따로" 만든다. 게다가 매번 무작위 노이즈(torch.randn)에서 시작해서
조금씩 다듬어 가는 방식(flow matching)이라, 고양이가 가만히 있어도 프레임마다 결과가 조금씩 다르다.
→ 시간 순서로 보면 좌표가 부들부들 떤다.

[1단계: 가려진 관절 지우기 (mask_low_conf)]
몸에 가려진 관절(예: 웅크렸을 때 뒷다리)은 모델이 위치를 '추측'한다. 추측은 프레임마다 달라서 크게 튄다.
이런 위치는 2D 신뢰도가 낮게 나오므로, 신뢰도가 낮은 프레임의 값은 버리고 잘 보였던 앞뒤 값으로 잇는다.

[2단계: 저역통과 필터(Butterworth low-pass)]
고양이의 실제 움직임은 느리다(낮은 주파수). 프레임마다 생기는 떨림은 빠르다(높은 주파수).
그래서 "느린 변화는 통과시키고 빠른 변화는 깎아내는" 필터를 관절 좌표마다 시간 방향으로 건다.
filtfilt는 앞으로 한 번, 뒤로 한 번 필터를 걸어서 결과가 시간상으로 밀리지 않게 한다.

numpy와 scipy만 쓰므로 cat_pose, cau_AIML 두 환경 모두에서 돌아간다.
"""

import numpy as np
from scipy.signal import butter, filtfilt

FPS = 30
CUTOFF_HZ = 3.0  # 초당 3번보다 빠르게 흔들리는 성분은 떨림으로 보고 깎는다. 작을수록 더 매끈해진다.


def fill_nan(seq):
    """(T, J, 3) 좌표에서 빈 값(NaN)을 앞뒤 정상 값으로 직선 보간해 채운다."""
    seq = seq.copy()
    T = seq.shape[0]
    t = np.arange(T)
    flat = seq.reshape(T, -1)  # (T, J*3): 열 하나 = 관절 하나의 x, y, z 중 하나
    for k in range(flat.shape[1]):
        col = flat[:, k]
        ok = np.isfinite(col)
        if ok.all():
            continue
        flat[:, k] = np.interp(t, t[ok], col[ok]) if ok.any() else 0.0
    return flat.reshape(seq.shape)


CONF_THRESHOLD = 0.3   # 2D 신뢰도가 이보다 낮으면 그 프레임의 관절 위치를 믿지 않는다
MIN_VALID_RATIO = 0.2  # 영상 전체에서 이 비율 이상 잘 보인 관절만 보간한다


def mask_low_conf(seq, conf, threshold=CONF_THRESHOLD, min_valid_ratio=MIN_VALID_RATIO):
    """신뢰도가 낮은(=가려져서 모델이 추측한) 관절 위치를 NaN으로 지운다.

    지운 자리는 나중에 fill_nan이 앞뒤의 '잘 보였던' 프레임 위치로 이어서 채운다.
    단, 영상 내내 거의 안 보인 관절(잘 보인 프레임이 min_valid_ratio 미만)은
    이어 붙일 기준이 없으므로 지우지 않고 원래 값을 둔다(스무딩만 한다).
    """
    seq = seq.copy()
    low = conf < threshold                          # (T, J): True = 믿지 않을 위치
    valid_ratio = 1.0 - low.mean(axis=0)            # 관절별로 잘 보인 프레임 비율
    for j in np.where(valid_ratio >= min_valid_ratio)[0]:
        seq[low[:, j], j, :] = np.nan
    return seq


def clean(seq, conf, fps=FPS):
    """전처리 전체: 낮은 신뢰도 지우기 → 빈칸 채우기 → 스무딩. fps는 실제 데이터의 초당 프레임 수."""
    return smooth(mask_low_conf(seq, conf), fps=fps)


def smooth(seq, cutoff_hz=CUTOFF_HZ, fps=FPS, order=4):
    """(T, J, 3) 좌표를 시간 방향으로 Butterworth 저역통과 필터에 통과시킨다."""
    seq = fill_nan(seq)
    if seq.shape[0] < 3 * (order + 1):  # filtfilt는 너무 짧은 신호에는 걸 수 없다
        return seq
    b, a = butter(order, cutoff_hz / (fps / 2))  # 차단 주파수를 0~1(나이퀴스트 기준)로 바꿔 넣는다
    return filtfilt(b, a, seq, axis=0)


# 다리 뼈 (Animal3D 번호): 실제 뼈는 길이가 일정하므로, 길이 변동이 작을수록 3D가 안정적이다
LEG_BONES = [(12, 8), (8, 14), (14, 3), (13, 9), (9, 15), (15, 4), (10, 16), (16, 5), (11, 17), (17, 6)]


def bone_length_cv(seq):
    """다리 뼈 길이의 변동계수(표준편차/평균) 평균. 0에 가까울수록 안정적이다."""
    cvs = []
    for a, b in LEG_BONES:
        L = np.linalg.norm(seq[:, a] - seq[:, b], axis=1)
        cvs.append(np.nanstd(L) / np.nanmean(L))
    return float(np.mean(cvs))


def jitter(seq):
    """프레임 사이 관절 이동량의 중앙값. 가만히 있는 자세라면 작을수록 떨림이 적다."""
    return float(np.nanmedian(np.linalg.norm(np.diff(seq, axis=0), axis=2)))
