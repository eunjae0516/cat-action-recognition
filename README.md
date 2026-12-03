# 고양이 동작 인식 (Cat Action Recognition) - 14주차 파이프라인

인공지능과 머신러닝 파이널 프로젝트. 집 고양이 영상에서 **동물 관절 26개(3D)**를 추출하고,
Sliding Window로 자른 관절 시퀀스를 **교수님 Baseline MLP**로 분류한다.

이번 14주차의 목표는 높은 정확도가 아니라 **전체 파이프라인(관절 추출 → 후처리 → 영상 단위 분할 → 학습 → 평가)이 끝까지 동작하는지** 확인하는 것이다.

---

## 1. 행동 클래스

| 구분 | 클래스 | 상태 |
|---|---|---|
| **최종 목표 클래스** | Sit Down (앉기), Walking (걷기), Head Lowering (고개 숙이기) | 원본 영상 촬영은 했고, 클래스별 구간 선정과 관절 추출은 **아직 하지 않았다** |
| **이번 실행에 쓴 클래스** | `sit_down` (서 있다가 앉기), `lying` (누워 있음) | 이미 관절 추출을 마친 PoC 영상 중 **영상이 2개 이상 있는 클래스**만 골랐다 |

> Walking과 Head Lowering은 아직 관절 데이터가 없어서 이번 학습에 포함하지 않았다.
> 아래 결과는 **2클래스 파이프라인 검증 결과**이며, 최종 3클래스 결과가 아니다.

## 2. 파이프라인

```
원본 영상 (GitHub에 올리지 않음)
  │  extraction/extract_cat_pose.py  또는  extraction/colab_extract_pose.ipynb (GPU)
  │    ① 검출: Faster R-CNN (ResNet50-FPN v2) → 고양이 위치
  │    ② 2D 관절: SuperAnimal-Quadruped HRNet-w32 (Animal3D 26관절)
  │    ③ 3D 변환: FMPose3D (flow matching 2D→3D lifting)
  │  extraction/convert_to_npz.py → 관절 순서 바로잡기, .npz 저장
  ▼
data/keypoints/<영상>.npz      ← 이 저장소는 여기서부터 재현 가능
  │  scripts/p2_create_dataset.py
  │    후처리: 신뢰도 낮은 관절 제거 → 보간 → 3Hz Butterworth 스무딩 → 몸길이로 크기 정규화
  │    Sliding Window: 30프레임, 간격 15 → (N, 30, 78)
  │    영상 단위 분할: data/split.csv
  ▼
data/dataset/X_train.npy, X_test.npy ...
  │  scripts/p3_train_mlp.py   (Baseline MLP 학습 + 평가)
  ▼
checkpoints/baseline_mlp.pth, results/accuracy.png, results/confusion_matrix.png
  │  scripts/p4_predict.py     (관절 파일 1개 예측)
```

## 3. 실행 환경

환경이 두 개다. **학습만 재현할 때는 1번 환경만 있으면 된다.**

| 환경 | 용도 | Python | 설치 |
|---|---|---|---|
| 1. 학습 환경 | `scripts/` (데이터셋, 학습, 예측, 시각화) | 3.10.21 | `requirements.txt` |
| 2. 관절 추출 환경 | `extraction/` (원본 영상 → 관절) | 3.10.22 | `requirements_extract.txt` |

두 환경은 torch와 numpy 버전이 달라서 분리했다. 버전은 실제로 실행한 conda 환경에서 확인한 값이다.

```bash
# 1. 학습 환경
conda create -n cat_train python=3.10
conda activate cat_train
pip install -r requirements.txt

# 2. 관절 추출 환경 (관절을 새로 뽑을 때만 필요)
conda create -n cat_pose python=3.10
conda activate cat_pose
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements_extract.txt
```

## 4. 폴더 구조

```
final_project_github/
├── README.md
├── requirements.txt            # 학습 환경
├── requirements_extract.txt    # 관절 추출 환경
├── .gitignore
├── extraction/                 # 원본 영상 → 관절 (.npz)
│   ├── extract_cat_pose.py     # 로컬 실행 (DeepLabCut + FMPose3D)
│   ├── colab_extract_pose.ipynb# Colab GPU 일괄 추출
│   ├── convert_to_npz.py       # DLC 출력 → .npz (관절 순서 바로잡기, fps 저장)
│   └── videos/                 # 원본 영상 넣는 곳 (GitHub에는 올리지 않음)
├── scripts/
│   ├── preprocess.py           # 후처리: 보간, 신뢰도 처리, Butterworth 스무딩
│   ├── p2_create_dataset.py    # Sliding Window + 영상 단위 분할 (교수님 p2 수정)
│   ├── p3_train_mlp.py         # Baseline MLP 학습과 평가 (교수님 p3 수정)
│   ├── p4_predict.py           # 관절 파일 1개 예측 (교수님 p4 수정)
│   └── visualize_viser.py      # 고양이 3D 뼈대 재생 (원본 vs 후처리)
├── data/
│   ├── keypoints/*.npz         # 관절 데이터 (영상 4개)
│   ├── labels.csv              # 영상 → 클래스, 고양이, 촬영 조건
│   ├── split.csv               # 영상 → train / test
│   └── dataset/                # p2가 만든 학습 데이터 (다시 만들 수 있음)
├── checkpoints/baseline_mlp.pth# 학습한 Baseline MLP
└── results/
    ├── accuracy.png            # epoch별 정확도
    ├── confusion_matrix.png    # test 혼동 행렬
    ├── metrics.json            # 최종 수치, 영상 단위 예측
    └── train_log.csv           # epoch별 loss, accuracy
```

### 관절 데이터 형식 (`data/keypoints/<영상>.npz`)
- `data`: 행마다 `[frame, landmark, x, y, z, confidence]` (교수님 p1의 `.npz`와 같은 형식). 26관절 × 프레임 수만큼 행이 있다.
  - `x, y, z`: FMPose3D 3D 좌표 (꼬리 시작점 기준 상대 좌표)
  - `confidence`: 2D 관절 신뢰도 (0~1)
- `fps`: 추출에 쓴 영상의 초당 프레임 수 (이번 데이터는 모두 30)
- 관절 순서는 Animal3D 순서다: 0 left_eye, 1 right_eye, 2 mouth_mid, 3 left_front_paw, 4 right_front_paw, 5 left_back_paw, 6 right_back_paw, 7 tail_base, 8 left_front_thigh, 9 right_front_thigh, 10 left_back_thigh, 11 right_back_thigh, 12 left_shoulder, 13 right_shoulder, 14 left_front_knee, 15 right_front_knee, 16 left_back_knee, 17 right_back_knee, 18 neck, 19 tail_end, 20 left_ear, 21 right_ear, 22 left_mouth, 23 right_mouth, 24 nose, 25 tail_mid
  - DeepLabCut 3.0.2가 결과 파일에 붙이는 관절 이름은 이 순서와 다르다(라이브러리 버그). `convert_to_npz.py`에서 바로잡는다.

### 영상과 분할 (`data/labels.csv`, `data/split.csv`)
| 영상 | 클래스 | 고양이 | 프레임 | 분할 | window 수 |
|---|---|---|---|---|---|
| cat_sit_01 | sit_down | A | 100 | train | 5 |
| cat_lying_01 | lying | A | 240 | train | 15 |
| cat_sit_02 | sit_down | A | 68 | test | 3 |
| cat_lying_02 | lying | B | 203 | test | 12 |

- **영상 단위로 분할했다.** 한 영상에서 나온 window는 모두 같은 세트에 있다(정보 누출 방지).
- 분할은 파일로 고정돼 있어서 누가 실행해도 같다. 규칙: 각 클래스의 `_01`은 train, `_02`는 test.

## 5. 실행 방법

### 5-1. 원본 영상 없이, 저장된 관절 데이터로 재현하기 (권장)
학습 환경에서 저장소 최상위 폴더(`final_project_github/`)로 이동한 뒤:
```bash
python scripts/p2_create_dataset.py     # data/keypoints → data/dataset (후처리 + Sliding Window + 분할)
python scripts/p3_train_mlp.py          # 학습 → checkpoints/, results/ 저장
python scripts/p4_predict.py            # 예측 (기본: data/keypoints/cat_sit_02.npz)
python scripts/p4_predict.py data/keypoints/cat_lying_02.npz
python scripts/visualize_viser.py       # (선택) 3D 뼈대 재생 → 브라우저에서 http://localhost:8080
```
seed를 42로 고정해서, 같은 환경에서 다시 실행하면 아래와 같은 결과가 나온다(같은 컴퓨터에서 두 번 실행해 확인).

### 5-2. 원본 영상에서 관절부터 새로 추출하기 (선택)
- **로컬:** 영상을 `extraction/videos/`에 넣고, 관절 추출 환경에서
  ```bash
  cd extraction
  python extract_cat_pose.py          # videos/ 안의 모든 영상 → outputs/<영상>/
  python convert_to_npz.py            # outputs/<영상>/<영상>.npz 생성
  ```
  CPU에서는 프레임당 약 3.8초가 걸렸다(Intel Core Ultra 5 125U).
- **Colab GPU:** `extraction/colab_extract_pose.ipynb`를 Colab에서 열고 셀을 차례로 실행한다(T4 GPU에서 프레임당 약 1.1초, 모델 로딩 포함).
- 만들어진 `.npz`를 `data/keypoints/`에 복사하고, `data/labels.csv`와 `data/split.csv`에 한 줄씩 추가한 뒤 5-1을 실행한다.
- 사전 학습 가중치(검출기, HRNet, FMPose3D)는 처음 실행할 때 Hugging Face에서 자동으로 받으므로 저장소에 넣지 않았다.

## 6. 모델 (Baseline MLP)

교수님 `p3_train_mlp.py`의 구조와 학습 설정을 그대로 쓰고, 입력 크기만 바꿨다.

| 항목 | 교수님 원본 (사람) | 이번 (고양이) |
|---|---|---|
| 관절 | MediaPipe 33개 | Animal3D 26개 |
| 입력 | 30 × 99 = 2970 | 30 × 78 = 2340 |
| 구조 | Flatten → 128 → ReLU → 64 → ReLU → 클래스 수 | 같음 |
| 학습 | Adam(lr 0.001), 30 epoch, 배치 16 | 같음 (seed 42) |
| 저장 | validation 정확도가 가장 높은 epoch | **마지막 epoch** |

- 저장 방식을 바꾼 이유: 클래스당 영상이 2개뿐이라 validation 세트를 따로 둘 수 없다. test 정확도로 epoch를 고르면 test 데이터가 모델 선택에 쓰이므로, 정해진 30 epoch를 학습한 마지막 모델을 저장했다. `accuracy.png`의 test 곡선은 기록용이다.
- 원본 p3는 `num_classes=3`으로 고정돼 있었는데, `labels.json`의 클래스 수를 읽도록 바꿨다.

## 7. 실험 결과 (실제 실행 결과)

| 항목 | 값 |
|---|---|
| train window | 20개 (lying 15, sit_down 5) |
| test window | 15개 (lying 12, sit_down 3) |
| 최종 train 정확도 | 1.000 (2번째 epoch부터 1.000) |
| **최종 test 정확도 (window 단위)** | **0.200 (3/15)** |
| 영상 단위 test 예측 (window 확률 평균) | cat_sit_02 → sit_down ✅ (1.000) / cat_lying_02 → sit_down ❌ (lying 확률 0.0055) |

![accuracy](results/accuracy.png)
![confusion matrix](results/confusion_matrix.png)

혼동 행렬 (행 = 실제, 열 = 예측):

| | 예측 lying | 예측 sit_down |
|---|---|---|
| 실제 lying | 0 | 12 |
| 실제 sit_down | 0 | 3 |

### 결과 해석
- **파이프라인은 끝까지 정상적으로 동작했다.** 관절 데이터 → 후처리 → window 생성 → 영상 단위 분할 → 학습 → 평가 → 예측이 오류 없이 실행됐다.
- **분류는 실패했다.** 모델이 test window를 모두 `sit_down`으로 예측했다. train 정확도는 1.000인데 test는 0.200으로, 학습 데이터에 과적합됐다.
- 가능한 원인 **(추정, 추가 실험으로 확인하지 않음)**:
  1. **train과 test의 lying 영상이 너무 다르다.** train의 `cat_lying_01`은 위에서 내려다본 영상으로, PoC에서 관절 추출 품질이 가장 나빴다(신뢰도 0.5 미만 관절 75%). test의 `cat_lying_02`는 다른 고양이(B)를 눈높이에서 찍은 웅크린 자세다. 모델이 "lying"이 아니라 "cat_lying_01의 잘못 추출된 관절 패턴"을 배웠을 가능성이 있다.
  2. **데이터가 너무 적다.** train window 20개로 입력 2340차원 MLP를 학습해서, 2번째 epoch에 train을 외워 버렸다.
  3. 클래스와 고양이가 겹친다: sit_down은 모두 고양이 A이고, test lying만 고양이 B다.
- test 결과를 보고 분할을 바꾸면 결과를 골라 쓰는 셈이 되므로, 분할은 처음 정한 규칙(`_01` train, `_02` test) 그대로 두었다.

## 8. 다음 단계
1. 촬영해 둔 원본 영상에서 **Sit Down / Walking / Head Lowering** 구간을 골라 클래스별로 영상을 늘린다(측면, 눈높이, 몸 전체가 보이게).
2. Colab GPU로 관절을 일괄 추출하고 품질을 확인한다.
3. 같은 파이프라인으로 3클래스를 학습하고 평가한다. 영상이 충분해지면 validation 세트를 따로 두고, 원래 방식(validation으로 epoch 선택)을 쓴다.
4. 개선 실험(예: 속도 특징 추가, 시간 순서를 다루는 모델)을 Baseline과 비교한다.

## 9. 데이터와 라이선스 주의
- 원본 고양이 영상, 원본 영상 위에 관절을 그린 시각화 영상, DLC 원본 출력(h5), 사전 학습 가중치는 저장소에 넣지 않았다.
- 관절 추출 모델(SuperAnimal, FMPose3D)의 가중치는 비상업적 연구 용도로만 쓸 수 있다.
- 참고: FMPose3D https://github.com/AdaptiveMotorControlLab/FMPose3D · DeepLabCut Model Zoo https://deeplabcut.github.io/DeepLabCut/docs/ModelZoo.html · Animal3D https://arxiv.org/abs/2308.11737
