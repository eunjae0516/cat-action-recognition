# 고양이 동작 인식 (Cat Action Recognition)

인공지능과 머신러닝 파이널 프로젝트. 집 고양이 영상에서 **동물 관절 26개(3D)**를 추출하고,
30프레임(1초) Sliding Window로 자른 관절 시퀀스를 **PyTorch MLP**로 5개 동작으로 분류한다.

| 항목 | 내용 |
|---|---|
| 클래스 | `walking`, `fast_walking`(걷기 2배속 합성), `sit_down`, `stand_up`(앉기 역재생), `head_nod` |
| 입력 | DeepLabCut SuperAnimal + FMPose3D 3D 관절 26개 → 관절 사이 거리·각도·법선·속도 특징 22개/프레임 → (N, 30, 22) |
| 모델 | 교수님 Baseline MLP 구조 그대로 (Flatten → 128 → 64 → 5) |
| 검증 (10겹 교차 검증, 시드 5개) | Baseline(좌표만) macro F1 **0.832 ± 0.014** → 최종 모델 **0.943 ± 0.005** |
| 테스트 1 (떼어 둔 영상, 1회) | 최종 모델 Acc **1.000 ± 0.000** (window 12개), Baseline 0.983 ± 0.033 |
| 테스트 2 (다른 장소, 12/11 촬영, 1회) | 최종 모델 Acc **0.935 ± 0.015**, macro F1 **0.922 ± 0.017** (window 55개), Baseline Acc 0.804 ± 0.021, macro F1 0.736 ± 0.036 |

> 높은 정확도보다 **진단 → 변경 → 결과 → 해석**의 과정을 기록하는 것을 목표로 했다. 모든 실험과 수치, 실패 원인은
> [docs/experiment_log.md](docs/experiment_log.md)에 있다. 테스트 1은 window 12개뿐이라 "100%"를 일반화 성능으로 해석하지 않는다(7장).

---

## 1. 행동 클래스와 라벨 정의

| 클래스 | 데이터 | 정의 (학습 구간) |
|---|---|---|
| `walking` (걷기) | 실제 촬영 11개 (고양이 A) | 한 방향으로 화면을 가로질러 걷는 동작. 자동 구간 제안(관절 움직임 크기) 후 그래프로 확인 |
| `fast_walking` (빠른 걷기) | 걷기 관절을 **2배 빠르게** 만든 합성 (교수님 허용) | 실제 달리기(네 발이 동시에 뜨는 순간 등)와 다르므로 running이라 부르지 않는다 |
| `sit_down` (앉기) | 실제 촬영 11개 (A 9, B 2) | 엉덩이가 내려가기 시작한 프레임 − 5 ~ 앉은 자세로 멈춘 프레임 + 5. 영상 프레임을 직접 보고 정했다 (실험 E3) |
| `stand_up` (일어서기) | 앉기 관절을 **시간 역순**으로 뒤집은 합성 (교수님 허용) | 앉기 구간을 뒤집음. 실제 일어서기와 다리 펴는 순서가 다를 수 있다 |
| `head_nod` (고개 끄덕이기) | 실제 촬영 11개 (A 9, B 2) | 앉은 채로 고개를 숙였다 드는 동작 (파일 이름은 `head_down`) |

- 역재생은 관절 배열의 **시간 축만** 뒤집는다(`motion[::-1]`). 2배속(`features.speed_change`)은 원래 영상의 0, 2, 4, ...번째 순간 자세를 새 프레임으로 쓴다. fps는 그대로라 속도 특징이 2배가 된다.
- 합성본은 원본 영상과 **같은 fold·분할**에 넣는다 (원본이 학습, 합성본이 검증으로 가면 사실상 같은 영상으로 평가하는 누출이 된다).

## 2. 파이프라인

```
원본 영상 (GitHub에 올리지 않음)
  │  extraction/colab_extract_batch.ipynb (Colab T4 GPU, 일괄 추출)
  │    ① 검출 Faster R-CNN → ② 2D 관절 SuperAnimal-Quadruped HRNet-w32 (26관절) → ③ 3D 변환 FMPose3D
  │  extraction/convert_to_npz.py → 관절 순서 바로잡기, .npz 저장
  ▼
data/keypoints/<영상>.npz            ← 이 저장소는 여기서부터 재현 가능
  │  scripts/make_labels_5class.py   파일 이름 → 라벨, 동작 구간 제안, 영상 단위 분할 (data/labels_5class.csv, split_5class.csv)
  │  scripts/p5_create_dataset_5class.py
  │    후처리: 신뢰도 낮은 관절 제거 → 보간 → 3Hz Butterworth 스무딩 → 몸길이로 크기 정규화 (영상 전체)
  │    → 학습 구간 자르기 → (역재생 / 2배속) → 특징 계산 (features.py) → 30프레임 window, 간격 15
  ▼
experiments/<폴더>/datasets/<실험>/X.npy (N, 30, 특징 수), y.npy, window_index.csv
  │  scripts/p6_train_5class.py      표준화(학습 데이터 통계) + MLP 학습 + 평가 지표
  │  scripts/p7_run_experiments.py   10겹 교차 검증 × 시드 5개 / --final: 전체 학습 + 테스트 1회
  ▼
cv_summary.csv, confusion_matrix.png, errors.csv, final/<실험>/seed<n>/model.pth
  │  scripts/p8_predict_5class.py    관절 파일 1개 예측
  │  scripts/p9_demo_video.py        데모 영상 (테스트 영상 위에 예측 라벨·확신도)
```

## 3. 실행 환경

환경이 두 개다. **결과 재현(키포인트부터)은 1번 환경만 있으면 된다.**

| 환경 | 용도 | Python | 설치 |
|---|---|---|---|
| 1. 학습 환경 | `scripts/` (데이터셋, 학습, 예측, 시각화, 데모) | 3.10.21 | `requirements.txt` |
| 2. 관절 추출 환경 | `extraction/` (원본 영상 → 관절) | 3.10.22 | `requirements_extract.txt` (또는 Colab 노트북) |

```bash
# 1. 학습 환경
conda create -n cat_train python=3.10
conda activate cat_train
pip install -r requirements.txt

# 2. 관절 추출 환경 (관절을 새로 뽑을 때만. Colab 노트북을 쓰면 필요 없다)
conda create -n cat_pose python=3.10
conda activate cat_pose
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements_extract.txt
```

## 4. 결과 재현 (원본 영상 없이, 저장된 키포인트부터)

학습 환경에서 저장소 최상위 폴더(`final_project_github/`)로 이동해 실행한다. 라벨·분할 csv는 저장소에 들어 있으므로 다시 만들 필요가 없다.
실험 하나(10겹 × 시드 5개 = 50번 학습)는 CPU에서 약 40초 걸린다.

```bash
# (1) 최종 데이터(앉기 구간 수정 후)로 실험 E3, E4, E5와 같은 데이터의 Baseline
python scripts/p7_run_experiments.py --exps xyz,xyz+vel,dist+angle+normal+vel --out experiments/5class_E3_sitseg
python scripts/p7_run_experiments.py --exps xyz+vel --class-weight --out experiments/5class_E3_sitseg

# (2) 최종 모델(E5)과 Baseline을 학습·검증 영상 전체로 학습 → 테스트 평가
python scripts/p7_run_experiments.py --final dist+angle+normal+vel --out experiments/5class_E3_sitseg
python scripts/p7_run_experiments.py --final xyz --out experiments/5class_E3_sitseg

# (3) 실험 E1, E2 (앉기 구간 수정 전 라벨) / E6 (걷기 구간을 자른 라벨)
python scripts/p7_run_experiments.py --exps xyz,xyz+vel --labels experiments/5class/labels_5class_E1E2.csv --out experiments/5class
python scripts/p7_run_experiments.py --exps dist+angle+normal+vel --labels experiments/5class_E6_walkseg/labels_5class_E6.csv --out experiments/5class_E6_walkseg

# (4) 실험 진행 그래프 → docs/experiment_progress.png
python scripts/plot_experiment_progress.py

# (선택) 영상 하나 예측: 역재생하면 stand_up, 2배속이면 fast_walking이 나와야 한다
python scripts/p8_predict_5class.py data/keypoints/catA_sit_right_3.npz --exp dist+angle+normal+vel --reverse
python scripts/p8_predict_5class.py data/keypoints/catA_walk_right_1.npz --exp dist+angle+normal+vel --speed 2

# (선택) 3D 관절 보기 (원본/역재생/2배속, 학습 구간만) → 브라우저 http://localhost:8080
python scripts/visualize_viser.py
```

- 시드를 고정했으므로 같은 환경(CPU)에서는 같은 숫자가 나온다 (최종 평가를 다른 폴더에서 다시 실행해 시드 42, 43의 테스트 1 결과가 같은 것을 확인).
- 데모 영상(`p9_demo_video.py`)은 원본 영상이 있어야 만들 수 있다 (저장소에는 원본 영상이 없다). 9장 참고.

## 5. 데이터와 분할

| 구분 | 영상 | 쓰는 곳 |
|---|---|---|
| 학습·검증 (trainval) | 클래스당 10개, fold 0~9 | **10겹 교차 검증**: fold k마다 클래스당 1개 검증, 9개 학습. 실험 비교와 모델 선택은 이 결과로만 한다 |
| 테스트 1 (test) | 클래스당 1개를 시드 고정 무작위로 떼어 둠: catA_head_down_left_1, catA_sit_right_3, catA_walk_right_1 (+ 역재생·2배속본) | 최종 모델을 **한 번만** 평가 |
| 테스트 2 (test2) | `test_`로 시작하는 영상 11개 (다른 방에서 12/11 촬영, 고양이 A: 걷기 3, 앉기 6, 끄덕이기 2) | 최종 모델을 **한 번만** 평가. 추가해도 테스트 1과 학습 데이터는 바뀌지 않는다 |

- **영상 단위 분할**: 한 영상의 window는 모두 같은 분할에 있다. 클래스마다 고양이 A/B를 번갈아 fold에 배치한다.
- **테스트 1을 떼어 둔 이유**: 추가 촬영이 어려워 촬영한 11개 중 1개를 뗐다. 사람이 고르면 쉬운 영상을 고를 수 있어 시드 고정 무작위(`make_labels_5class.py`의 `pick_holdout`)로 골랐고, PoC에서 전처리 설정을 정할 때 본 catA_sit_left_1, _2는 후보에서 뺐다.
- **구간을 손으로 고친 영상**: `data/labels_5class.csv`의 `note` 열에 이유가 적혀 있다 (앉기 11개 = 실험 E3, catA_walk_left_4 = 고양이가 화면 밖으로 나간 뒤 관절 정지).
- window 수 (최종 데이터): 학습·검증 112개 (walking 38, fast_walking 14, sit_down 12, stand_up 12, head_nod 36), 테스트 1 12개 (5, 2, 1, 1, 3).

### 관절 데이터 형식 (`data/keypoints/<영상>.npz`)
- `data`: 행마다 `[frame, landmark, x, y, z, confidence]` (교수님 p1의 `.npz`와 같은 형식). `x, y, z`는 FMPose3D 3D 좌표(꼬리 시작점 기준), `confidence`는 2D 신뢰도(0~1).
- `fps`: 영상의 초당 프레임 수 (약 30).
- 관절 순서는 Animal3D 순서: 0 left_eye, 1 right_eye, 2 mouth_mid, 3 left_front_paw, 4 right_front_paw, 5 left_back_paw, 6 right_back_paw, 7 tail_base, 8 left_front_thigh, 9 right_front_thigh, 10 left_back_thigh, 11 right_back_thigh, 12 left_shoulder, 13 right_shoulder, 14 left_front_knee, 15 right_front_knee, 16 left_back_knee, 17 right_back_knee, 18 neck, 19 tail_end, 20 left_ear, 21 right_ear, 22 left_mouth, 23 right_mouth, 24 nose, 25 tail_mid
  - DeepLabCut 3.0.2가 결과 파일에 붙이는 관절 이름은 이 순서와 다르다(라이브러리 버그). `convert_to_npz.py`에서 바로잡는다.

## 6. 특징과 모델

### 특징 (`scripts/features.py`, NumPy만 사용)
실험 이름은 특징 묶음을 `+`로 이은 것이다 (예: `xyz+vel`). 최종 모델은 `dist+angle+normal+vel` (22개/프레임).

| 묶음 | 내용 | 개수 |
|---|---|---|
| `xyz` (Baseline) | 26관절 xyz | 78 |
| `dist` | 거리: 앞발–뒷발(좌, 우), 코–앞발(좌, 우), 뒤허벅지–뒷발(좌, 우) | 6 |
| `angle` | 각도: 뒷무릎 2, 앞무릎 2, 코–목–꼬리시작 (내적 → arccos) | 5 |
| `normal` | 법선: 몸통 평면(양 어깨, 꼬리시작), 머리 평면(양 귀, 코)의 단위 법선 (외적 → 정규화) | 6 |
| `vel` | 머리 상대 높이, 골반 상대 높이, 두 높이의 변화율(부호 유지), 네 발 평균 속력 | 5 |

- 좌표가 꼬리 시작 기준 상대 좌표라서 높이는 모두 다른 관절 기준의 상대 높이다.
- 특징은 역재생·2배속 **뒤에** 계산한다 → 역재생이면 높이 변화율의 부호가, 2배속이면 속력이 맞게 바뀐다 ([docs/feature_check_cat_sit_01.png](docs/feature_check_cat_sit_01.png)).

### 모델과 학습 설정 (모든 실험에서 같음)
| 항목 | 값 |
|---|---|
| 입력 텐서 | (N, 30, F) → Flatten → 30 × F (Baseline F = 78 → 2340, 최종 F = 22 → 660) |
| 구조 | 교수님 `p3_train_mlp.ActionMLP`: Linear(30F → 128) → ReLU → Linear(128 → 64) → ReLU → Linear(64 → 5) |
| 학습 | Adam(lr 0.001), 30 epoch, 배치 16, CrossEntropyLoss, **마지막 epoch** 저장 (검증 점수로 epoch를 고르지 않음) |
| 표준화 | z-score, 그때그때의 학습 데이터 통계만 사용 |
| 평가 | Accuracy, macro F1, 클래스별 P/R/F1, 혼동 행렬, 짝 동작 혼동률(앉기↔일어서기, 걷기↔빠른 걷기), 실제/역재생/2배속별·고양이별 정확도, 영상 단위 정확도, 오분류 목록(`errors.csv`) |
| 반복 | 시드 5개(42~46)의 평균 ± 표준편차. 차이가 표준편차보다 작으면 "차이 없음"으로 본다 |

## 7. 실험 결과

![experiment progress](docs/experiment_progress.png)

| 실험 | 진단 (앞 실험에서 찾은 문제) | 변경 (한 가지) | 검증 macro F1 | 해석 |
|---|---|---|---|---|
| E1 | 기준점 | 좌표 78개 (Baseline) | 0.729 ± 0.018 | fast_walking → walking 오분류가 가장 많음 (재현율 0.29) |
| E2 | 빠른 걷기를 걷기로 예측 | + 속도 특징 5개 | 0.781 ± 0.002 | 효과 있음. 앉기 뒷부분(이미 앉은 뒤) → 끄덕이기 오분류가 남음 |
| E3 | 앉기 구간에 앉은 뒤·걷는 중 프레임이 섞임 | 앉기 구간을 영상 프레임으로 다시 정함 (데이터) | 0.863 ± 0.012 | 효과 있음. 앉기·일어서기 → 끄덕이기 10 → 3개 |
| E4 | fast_walking window가 적음 (불균형 추정) | 손실에 클래스 가중치 | 0.875 ± 0.021 | **효과 없음** (학습 정확도가 이미 1.0). 발 속력은 두 클래스를 완벽히 가르는데 좌표 2,340개에 묻힘 |
| **E5** | 속도 신호가 좌표에 묻힘 | **좌표 제거, 특징 22개만** | **0.943 ± 0.005** | 효과 큼. fast_walking 재현율 0.50 → 0.93, 앉기↔일어서기 혼동 0 → **최종 선택** |
| E6 | 걷기 구간에 화면 밖(관절 불확실) 프레임 | 불확실 프레임 제거 (데이터) | 0.854 ± 0.013 | **실패**: fast_walking window 14 → 7개로 부족. 되돌림 |

- E3·E6는 라벨 구간을 바꾼 실험이라 검증 window 수가 달라진다. 그래서 영상 단위 정확도와 클래스별 재현율을 함께 비교했다 (실험 기록 참고).
- 같은 최종 데이터에서 Baseline(좌표만)은 macro F1 0.832 ± 0.014 → 최종 모델 0.943 ± 0.005.

최종 모델 교차 검증 혼동 행렬 (시드 42, 검증 window 112개):

![final cv confusion](experiments/5class_E3_sitseg/cv/dist+angle+normal+vel/seed42/confusion_matrix.png)

### 테스트
| 모델 | 테스트 1 Acc | 테스트 1 macro F1 | 테스트 2 Acc | 테스트 2 macro F1 |
|---|---|---|---|---|
| Baseline `xyz` | 0.983 ± 0.033 | 0.983 ± 0.034 | 0.804 ± 0.021 | 0.736 ± 0.036 |
| **최종 `dist+angle+normal+vel`** | **1.000 ± 0.000** | **1.000 ± 0.000** | **0.935 ± 0.015** | **0.922 ± 0.017** |

- **테스트 2** (다른 방, window 55개): 최종 모델은 교차 검증과 비슷한 수준을 유지했고, Baseline은 2배속 걷기를 거의 못 맞혔다(2배속 Acc 0.125 ± 0.079, 최종 모델 0.800 ± 0.100). 최종 모델의 오분류(시드 42) 3개: 2배속 걷기 1개 → walking, 등을 보인 각도의 앉기 영상 끝 window 2개. 상세는 experiment_log.

- Baseline이 틀린 1개(시드 43)는 2배속 걷기 window → walking (검증에서도 가장 약했던 클래스).
- **한계**: 테스트 1은 window 12개(클래스당 1~5개)라 1개가 정확도 0.083을 움직인다. 학습 영상과 같은 날·같은 장소·같은 고양이(A)라 쉬운 조건이다. 모델 비교의 주된 근거는 교차 검증이다.
- 결과 파일: `experiments/5class_E3_sitseg/final/<실험>/test_summary.json`, `seed<n>/metrics.json`, `confusion_matrix.png`, `errors.csv`

### 테스트 2 영상 추가 순서 (12/11)
```bash
# Colab 노트북으로 test_ 영상만 추출 (이미 추출한 영상은 건너뜀) → npz zip을 풀고
python scripts/make_labels_5class.py --import-from <압축 푼 폴더> --add-new   # 새 영상만 라벨·구간 추가, split = test2
#   experiments/5class/segment_check/test_*.png 로 구간 확인 (필요하면 labels_5class.csv 수정)
python scripts/p7_run_experiments.py --final dist+angle+normal+vel --out experiments/5class_E3_sitseg
python scripts/p7_run_experiments.py --final xyz --out experiments/5class_E3_sitseg
#   → test_summary.json의 test2_*, seed<n>/confusion_matrix_test2.png, errors_test2.csv
```

## 8. 한계

- **데이터**: 걷기는 고양이 A뿐, 고양이 B는 4개. 같은 집에서 찍었다. 걷기 영상 앞뒤의 화면 밖 프레임(관절 불확실)이 학습 구간에 섞여 있다(E6에서 제거하면 데이터가 부족해져 되돌림).
- **합성 클래스**: fast_walking은 실제 달리기가 아니고, stand_up은 실제 일어서기와 순서가 다를 수 있다.
- **과적합**: 모든 실험에서 학습 정확도가 1.0이다. 검증 영상이 클래스당 10개뿐이다.
- **다른 개체**: 최종 모델의 고양이별 검증 정확도는 A 0.967 ± 0.004, B 0.843 ± 0.029 (Baseline은 B 1.000). B window는 14개뿐이고, 틀린 것은 주로 등을 보이는 각도의 catB_head_down_right_1이다.
- **추출 품질**: 위에서 찍거나 몸이 가려지면 관절 추출이 실패한다 (PoC: 위에서 찍은 영상은 신뢰도 0.5 미만 관절 75%). FMPose3D는 프레임마다 3D를 따로 만들어 떨림이 있다 (3Hz 스무딩으로 약 80~88% 감소).
- **해결 방안**: 다른 개체·장소 영상 추가(테스트 2로 장소는 일부 확인), 실제 달리기·일어서기 촬영, 더 긴 걷기 촬영, 정규화(dropout 등).

## 9. 데모 영상

```bash
python scripts/p9_demo_video.py                         # 테스트 1 + 테스트 2 영상, 원래 속도 → demo_output/demo.mp4
python scripts/p9_demo_video.py --splits test2 --slow 1  # 테스트 2만, 원래 속도
# 제출한 데모 (원래 속도, 약 119초, 클립마다 결과 카드): 테스트 1 영상 3개 + 테스트 2 대표 영상 6개
python scripts/p9_demo_video.py --videos "catA_walk_right_1,catA_sit_right_3,catA_head_down_left_1,test_catA_walk_left_1,test_catA_walk_right_2,test_catA_sit_left_1,test_catA_sit_right_2,test_catA_head_down_left_1,test_catA_head_down_right_1"
```
- 학습·검증에 쓰지 않은 영상(split = test, test2)만 쓴다. 원본 영상 폴더는 `--video-dir`로 지정한다.
- 영상 위에 2D 관절 26개와 뼈대를 그린다. DLC 2D 관절 json 폴더는 `--pose2d-dir`로 지정하고, 신뢰도 0.5 미만 관절은 그리지 않는다 (`--no-skeleton`으로 끔).
- 프레임마다 그 프레임을 가운데로 하는 1초 window로 예측해, 예측 라벨·확신도·5개 클래스 확률 막대를 영상 위에 표시한다.
  초록 = 학습 구간 안 정답, 빨강 = 학습 구간 안 오답, 회색 = 학습 구간 밖(고양이가 화면에 들어오고 나가는 순간 등).
- `demo_output/demo_frames.csv`(프레임별 예측), `demo_summary.txt`(장면별 요약)로 실패 장면을 찾는다.
- `demo_output/`에는 원본 영상이 들어가므로 GitHub에 올리지 않는다 (`.gitignore`).

## 10. 폴더 구조

```
final_project_github/
├── README.md, requirements.txt, requirements_extract.txt, .gitignore
├── extraction/                    # 원본 영상 → 관절 (.npz). colab_extract_batch.ipynb가 본 촬영용
├── scripts/
│   ├── preprocess.py              # 후처리: 보간, 신뢰도 처리, Butterworth 스무딩
│   ├── p2_create_dataset.py       # 후처리 + Sliding Window (교수님 p2 수정)
│   ├── p3_train_mlp.py            # Baseline MLP (교수님 p3 수정)
│   ├── p4_predict.py              # 2클래스 예측 (교수님 p4 수정)
│   ├── features.py                # 거리, 각도, 법선, 속도 특징 + 역재생 + 2배속
│   ├── check_features.py          # 특징 검사 그래프
│   ├── make_labels_5class.py      # 라벨, 동작 구간 제안, 영상 단위 분할 (test / test2)
│   ├── p5_create_dataset_5class.py# 구간 → 역재생·2배속 → 특징 → window
│   ├── p6_train_5class.py         # 표준화 + MLP 학습 + 평가 지표 (교차 검증 / 최종)
│   ├── p7_run_experiments.py      # 실험 실행기 (시드 5개, 비교표, --final)
│   ├── p8_predict_5class.py       # 관절 파일 1개 예측
│   ├── p9_demo_video.py           # 데모 영상
│   ├── plot_experiment_progress.py# 실험 진행 그래프
│   └── visualize_viser.py         # 3D 관절 재생 (원본/역재생/2배속, 학습 구간)
├── data/
│   ├── keypoints/*.npz            # 관절 데이터 (5클래스 33개 + 14주차 PoC 4개)
│   ├── labels_5class.csv          # 영상 → 클래스, 고양이, 방향, 학습 구간(start, end), 수정 이유(note)
│   └── split_5class.csv           # 영상 → trainval(fold) / test / test2
├── experiments/
│   ├── 5class/                    # E1, E2 (앉기 구간 수정 전), 구간 확인 그래프(segment_check)
│   ├── 5class_E3_sitseg/          # E3, E4, E5, 같은 데이터의 Baseline, 최종 모델(final/)
│   ├── 5class_E6_walkseg/         # E6 (실패, 되돌림)
│   └── 5class_prelim_11fold/      # 예비 실험 (테스트를 떼기 전 11겹, 비교에 쓰지 않음)
├── docs/
│   ├── experiment_log.md          # 모든 실험의 진단 → 변경 → 결과 → 해석, 설계 결정, 데이터 기록
│   ├── requirements_check.md      # 교수님 최종 기준 대비 점검
│   ├── experiment_progress.png    # 실험 진행 그래프
│   └── final_project_guide.md, 5class_implementation_plan.md, week14_feedback_plan.md, feature_check_*.png
├── checkpoints/, results/         # 부록: 14주차 2클래스 결과
```

## 부록. 14주차 2클래스 파이프라인 검증

기존 PoC 영상 4개로 `sit_down` vs `lying`을 학습해 파이프라인이 끝까지 동작하는지 확인했다 (`p2` → `p3` → `p4`).
train 영상 2개, test 영상 2개, 30 × 78 입력, 마지막 epoch 저장.

```bash
python scripts/p2_create_dataset.py   # data/keypoints(cat_*.npz) → data/dataset
python scripts/p3_train_mlp.py        # → checkpoints/baseline_mlp.pth, results/
python scripts/p4_predict.py data/keypoints/cat_lying_02.npz
```

| 항목 | 값 |
|---|---|
| train / test window | 20개 / 15개 |
| train 정확도 | 1.000 |
| test 정확도 (window) | **0.200 (3/15)**: lying 12개를 모두 sit_down으로 예측 |

- 파이프라인은 끝까지 동작했지만 분류는 실패했다. 클래스당 영상 1개로 학습해 과적합됐고, 두 lying 영상은 고양이·각도·추출 품질이 달랐다(lying_01은 위에서 찍어 추출 실패).
- 이 결과로 클래스당 영상 수를 늘리고, 촬영 조건(측면, 눈높이)을 통일하고, 자세 대신 동작 클래스로 바꾸었다 → 5클래스 프로젝트. 결과: `results/`, `checkpoints/`.

## 데이터와 라이선스 주의
- 원본 고양이 영상, 관절을 그린 시각화 영상, 데모 영상, DLC 원본 출력(h5), 사전 학습 가중치는 저장소에 넣지 않았다.
- 관절 추출 모델(SuperAnimal, FMPose3D)의 가중치는 비상업적 연구 용도로만 쓸 수 있다.
- 참고: FMPose3D https://github.com/AdaptiveMotorControlLab/FMPose3D · DeepLabCut Model Zoo https://deeplabcut.github.io/DeepLabCut/docs/ModelZoo.html · Animal3D https://arxiv.org/abs/2308.11737
