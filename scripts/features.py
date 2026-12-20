"""
관절 좌표에서 추가 특징 계산 + 역재생 (5클래스 실험용, NumPy만 사용)

[입력]  후처리를 마친 motion (T, 26, 3)  — p2의 preprocess_motion 결과 (몸길이 = 1로 정규화됨)
[출력]  프레임마다 특징을 이어 붙인 배열 (T, F)

[특징 묶음]  (관절 번호는 Animal3D 순서. README의 관절 표 참고)
  xyz    : 26관절 좌표 그대로 (78개)                      ← Baseline
  dist   : 관절 사이 거리 (6개)          |a - b|
  angle  : 관절 각도 (5개)               cosθ = (u·v) / (|u||v|)
  normal : 세 관절이 만드는 평면의 법선 (2평면 × 3 = 6개)  n = (b-a) × (c-a), 길이 1로 정규화
  vel    : 상대 높이와 그 변화 속도, 발 속력 (5개)          (h[t+1] - h[t-1]) / (2Δt)

[주의]
- FMPose3D 좌표는 꼬리 시작(7번)이 원점인 '상대 좌표'다. 그래서 "바닥에서 얼마나 높은가" 같은
  절대 높이는 알 수 없다. 대신 "뒷발보다 골반이 얼마나 위에 있나"처럼 관절끼리 비교한 높이를 쓴다.
- 위쪽 방향은 -y다 (머리가 -y 쪽). 그래서 높이 = -y.
"""

import numpy as np

EPS = 1e-8

# ── 관절 번호 (Animal3D) ─────────────────────────────────────────────
NOSE, NECK, TAIL_BASE = 24, 18, 7
L_SHOULDER, R_SHOULDER = 12, 13
L_EAR, R_EAR = 20, 21
L_FRONT_PAW, R_FRONT_PAW, L_BACK_PAW, R_BACK_PAW = 3, 4, 5, 6
L_FRONT_THIGH, R_FRONT_THIGH, L_BACK_THIGH, R_BACK_THIGH = 8, 9, 10, 11
L_FRONT_KNEE, R_FRONT_KNEE, L_BACK_KNEE, R_BACK_KNEE = 14, 15, 16, 17

# 거리: (관절 a, 관절 b, 설명)
DIST_PAIRS = [
    (L_FRONT_PAW, L_BACK_PAW, "왼 앞발-왼 뒷발 (보폭, 앉으면 가까워짐)"),
    (R_FRONT_PAW, R_BACK_PAW, "오른 앞발-오른 뒷발"),
    (NOSE, L_FRONT_PAW, "코-왼 앞발 (고개를 숙이면 가까워짐)"),
    (NOSE, R_FRONT_PAW, "코-오른 앞발"),
    (L_BACK_THIGH, L_BACK_PAW, "왼 뒤허벅지-왼 뒷발 (뒷다리가 접히면 가까워짐)"),
    (R_BACK_THIGH, R_BACK_PAW, "오른 뒤허벅지-오른 뒷발"),
]

# 각도: (a, 꼭짓점 b, c, 설명)  → 각 abc
ANGLE_TRIPLETS = [
    (L_BACK_THIGH, L_BACK_KNEE, L_BACK_PAW, "왼 뒷무릎 (앉으면 작아짐)"),
    (R_BACK_THIGH, R_BACK_KNEE, R_BACK_PAW, "오른 뒷무릎"),
    (L_FRONT_THIGH, L_FRONT_KNEE, L_FRONT_PAW, "왼 앞무릎"),
    (R_FRONT_THIGH, R_FRONT_KNEE, R_FRONT_PAW, "오른 앞무릎"),
    (NOSE, NECK, TAIL_BASE, "코-목-꼬리시작 (고개를 숙이면 작아짐)"),
]

# 법선: (a, b, c, 설명)  → n = (b - a) × (c - a). 외적 순서를 고정해야 방향(부호)이 일정하다.
NORMAL_TRIPLETS = [
    (L_SHOULDER, R_SHOULDER, TAIL_BASE, "몸통 평면 (왼어깨, 오른어깨, 꼬리시작)"),
    (L_EAR, R_EAR, NOSE, "머리 평면 (왼귀, 오른귀, 코)"),
]

FEATURE_GROUPS = ["xyz", "dist", "angle", "normal", "vel"]
GROUP_SIZES = {"xyz": 78, "dist": len(DIST_PAIRS), "angle": len(ANGLE_TRIPLETS),
               "normal": 3 * len(NORMAL_TRIPLETS), "vel": 5}

# 실험 이름 = 특징 묶음을 +로 이은 것 (예: "xyz", "xyz+vel", "xyz+angle+vel")
# 교수님 최종 기준: 앞 실험의 혼동 행렬에서 찾은 문제에 맞춰 다음에 더할 묶음을 고른다.
# 그래서 순서를 미리 정하지 않고, 아무 조합이나 이름으로 지정할 수 있게 한다.
# 아래는 예전 이름(누적 순서)과의 호환용 별칭이다.
EXPERIMENTS = {
    "exp0_xyz":      ["xyz"],
    "exp1_dist":     ["xyz", "dist"],
    "exp2_angle":    ["xyz", "dist", "angle"],
    "exp3_normal":   ["xyz", "dist", "angle", "normal"],
    "exp4_velocity": ["xyz", "dist", "angle", "normal", "vel"],
}


def resolve_groups(name):
    """실험 이름 → 특징 묶음 목록. "xyz+vel" → ["xyz", "vel"]. 별칭(exp0_xyz 등)도 받는다."""
    if name in EXPERIMENTS:
        return list(EXPERIMENTS[name])
    groups = [g.strip() for g in name.split("+") if g.strip()]
    bad = [g for g in groups if g not in FEATURE_GROUPS]
    if not groups or bad:
        raise ValueError(f"Unknown feature group(s) {bad} in '{name}'. Use + to join {FEATURE_GROUPS}")
    if len(set(groups)) != len(groups):
        raise ValueError(f"Duplicated group in '{name}'")
    return groups


# ── 기본 벡터 연산 ───────────────────────────────────────────────────
def distance(motion, a, b):
    """두 관절 사이 유클리드 거리. (T,)"""
    return np.linalg.norm(motion[:, a] - motion[:, b], axis=1)


def angle(motion, a, b, c):
    """꼭짓점 b에서 잰 각 abc (라디안, 0~π). (T,)

    u = a - b, v = c - b 두 벡터의 내적으로 cosθ를 구한다.
    벡터 길이가 거의 0이면 각도가 정의되지 않으므로 0을 넣는다.
    """
    u = motion[:, a] - motion[:, b]
    v = motion[:, c] - motion[:, b]
    nu, nv = np.linalg.norm(u, axis=1), np.linalg.norm(v, axis=1)
    ok = (nu > EPS) & (nv > EPS)
    cos = np.zeros(len(motion))
    cos[ok] = np.sum(u[ok] * v[ok], axis=1) / (nu[ok] * nv[ok])
    theta = np.arccos(np.clip(cos, -1.0, 1.0))   # 계산 오차로 1을 살짝 넘는 경우를 막는다
    theta[~ok] = 0.0
    return theta


def normal(motion, a, b, c):
    """세 관절이 만드는 평면의 단위 법선 벡터. (T, 3)

    평면 위의 두 벡터 (b - a), (c - a)를 외적하면 평면에 수직인 벡터가 나온다.
    길이로 나눠 단위 벡터로 만든다. 세 점이 거의 일직선이면(길이 ≈ 0) 0벡터로 둔다.
    """
    n = np.cross(motion[:, b] - motion[:, a], motion[:, c] - motion[:, a])
    length = np.linalg.norm(n, axis=1, keepdims=True)
    return np.where(length > EPS, n / np.maximum(length, EPS), 0.0)


def height(motion, joints):
    """여러 관절 중점의 높이. 위쪽이 -y이므로 -y를 높이로 쓴다. (T,)"""
    return -motion[:, joints, 1].mean(axis=1)


def time_derivative(x, fps):
    """시간에 대한 변화율 (초당 변화량). 부호를 유지한다: +는 증가(올라감), -는 감소(내려감).

    np.gradient는 가운데 차분 (x[t+1] - x[t-1]) / 2를 쓴다. fps를 곱하면 '프레임당'이 '초당'이 된다.
    """
    if len(x) < 2:
        return np.zeros_like(x)
    return np.gradient(x, axis=0) * fps


# ── 특징 묶음 ────────────────────────────────────────────────────────
def dist_features(motion):
    return np.stack([distance(motion, a, b) for a, b, _ in DIST_PAIRS], axis=1)


def angle_features(motion):
    return np.stack([angle(motion, a, b, c) for a, b, c, _ in ANGLE_TRIPLETS], axis=1)


def normal_features(motion):
    return np.concatenate([normal(motion, a, b, c) for a, b, c, _ in NORMAL_TRIPLETS], axis=1)


def velocity_features(motion, fps):
    """상대 높이 2개 + 그 변화율 2개 + 네 발 평균 속력 1개 = 5개.

    - 머리 상대 높이 = 코 높이 - 어깨 중점 높이   (고개를 숙이면 작아짐)
    - 골반 상대 높이 = 뒤허벅지 중점 높이 - 뒷발 중점 높이   (앉으면 작아짐)
    - 변화율: 내려가는 중이면 음수, 올라가는 중이면 양수 → 앉기와 일어서기, 숙이기와 들기를 구분
    - 발 속력: 네 발 위치 변화의 크기 평균 (걸을 때 큼). 방향이 없는 크기라 부호가 없다.
    """
    head_h = height(motion, [NOSE]) - height(motion, [L_SHOULDER, R_SHOULDER])
    hip_h = height(motion, [L_BACK_THIGH, R_BACK_THIGH]) - height(motion, [L_BACK_PAW, R_BACK_PAW])
    paws = motion[:, [L_FRONT_PAW, R_FRONT_PAW, L_BACK_PAW, R_BACK_PAW]]          # (T, 4, 3)
    paw_speed = np.linalg.norm(time_derivative(paws, fps), axis=2).mean(axis=1)    # (T,)
    return np.stack([head_h, hip_h,
                     time_derivative(head_h, fps), time_derivative(hip_h, fps),
                     paw_speed], axis=1)


def compute_features(motion, fps, groups):
    """선택한 특징 묶음을 순서대로 이어 붙인다. (T, 26, 3) → (T, F)"""
    parts = []
    for g in groups:
        if g == "xyz":
            parts.append(motion.reshape(len(motion), -1))
        elif g == "dist":
            parts.append(dist_features(motion))
        elif g == "angle":
            parts.append(angle_features(motion))
        elif g == "normal":
            parts.append(normal_features(motion))
        elif g == "vel":
            parts.append(velocity_features(motion, fps))
        else:
            raise ValueError(f"Unknown feature group: {g}")
    feats = np.concatenate(parts, axis=1).astype(np.float32)
    if not np.isfinite(feats).all():
        raise ValueError("Features contain NaN or Inf")
    return feats


def n_features(groups):
    return sum(GROUP_SIZES[g] for g in groups)


def feature_names(groups):
    """특징 열 이름 (결과 해석과 그래프용)."""
    names = []
    for g in groups:
        if g == "xyz":
            names += [f"j{j}_{ax}" for j in range(26) for ax in "xyz"]
        elif g == "dist":
            names += [f"dist_{a}_{b}" for a, b, _ in DIST_PAIRS]
        elif g == "angle":
            names += [f"angle_{a}_{b}_{c}" for a, b, c, _ in ANGLE_TRIPLETS]
        elif g == "normal":
            names += [f"normal_{a}_{b}_{c}_{ax}" for a, b, c, _ in NORMAL_TRIPLETS for ax in "xyz"]
        elif g == "vel":
            names += ["head_height", "hip_height", "head_height_vel", "hip_height_vel", "paw_speed"]
    return names


# ── 역재생 ───────────────────────────────────────────────────────────
def reverse_motion(motion):
    """시간 순서만 뒤집는다. 관절 번호와 x, y, z 축은 그대로다.

    앉기를 거꾸로 재생하면 일어서기가 된다.
    특징(특히 속도)은 반드시 뒤집은 '뒤에' 계산해야 한다 → 속도 부호가 자동으로 바뀐다.
    (copy를 해서 뒤집힌 '보기(view)'가 아니라 새 배열로 만든다)
    """
    return motion[::-1].copy()


# ── 속도 변경 ─────────────────────────────────────────────────────────
def speed_change(motion, factor):
    """동작을 factor배 빠르게 만든다 (factor=2 → 2배 빠르게, 프레임 수는 절반).

    걷기를 빠르게 재생해 뛰기를 만드는 데 쓴다 (교수님 허용).
    원리: 원래 영상의 0, 2, 4, ... 번째 순간(factor=2일 때)의 자세를 새 영상의 0, 1, 2, ... 번째 프레임으로 쓴다.
    factor가 1.5처럼 정수가 아니면 그 사이 순간(예: 1.5번째)의 자세는 앞뒤 프레임을 선형 보간(np.interp)해서 만든다.
    fps는 그대로 두므로, 뒤에서 계산하는 속도 특징(발 속력 등)은 자동으로 factor배 커진다.
    motion: (T, 26, 3) → (T', 26, 3), T' ≈ T / factor
    """
    T = len(motion)
    t_old = np.arange(T)                                   # 원래 프레임 번호 0, 1, 2, ...
    t_new = np.arange(0, T - 1 + 1e-9, factor)             # 새 프레임이 가져올 원래 순간 0, f, 2f, ...
    flat = motion.reshape(T, -1)                           # (T, 78): 관절×축마다 따로 보간
    out = np.stack([np.interp(t_new, t_old, flat[:, k]) for k in range(flat.shape[1])], axis=1)
    return out.reshape(len(t_new), *motion.shape[1:]).astype(motion.dtype)
