"""
실험 진행 그래프: E1 → E6의 교차 검증 macro F1 (시드 5개 평균 ± 표준편차)을 한 장에 그린다 (보고서·README용)

숫자는 직접 쓰지 않고 각 결과 폴더의 cv_summary.csv에서 읽는다.
  E1, E2            experiments/5class/cv_summary.csv            (앉기 구간 수정 전 데이터)
  E3, E4, E5, 참고   experiments/5class_E3_sitseg/cv_summary.csv  (앉기 구간 수정 후 = 최종 데이터)
  E6                experiments/5class_E6_walkseg/cv_summary.csv (걷기 구간 자르기, 되돌림)
주의: E3와 E6는 데이터가 바뀐 실험이라 검증 window 수가 앞 실험과 다르다 (그래프 아래에 적는다).

실행:  python scripts/plot_experiment_progress.py   → docs/experiment_progress.png
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments"
# (그래프 이름, 결과 폴더, cv_summary의 experiment 이름, 한 줄 설명, 결론)
STEPS = [
    ("E1", "5class", "xyz", "Baseline\n좌표 78개", "기준점"),
    ("E2", "5class", "xyz+vel", "+ 속도", "효과 있음"),
    ("E3", "5class_E3_sitseg", "xyz+vel", "앉기 구간\n수정 (데이터)", "효과 있음"),
    ("E4", "5class_E3_sitseg", "xyz+vel_cw", "클래스\n가중치", "효과 없음"),
    ("E5", "5class_E3_sitseg", "dist+angle+normal+vel", "좌표 제거\n특징 22개", "최종 선택"),
    ("E6", "5class_E6_walkseg", "dist+angle+normal+vel", "걷기 구간\n자르기 (데이터)", "실패 → 되돌림"),
]
BLUE, TEXT, TEXT2, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"


def read_row(folder, name):
    with open(EXP / folder / "cv_summary.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["experiment"] == name:
                return float(r["val_macro_f1_mean"]), float(r["val_macro_f1_std"])
    raise KeyError(f"{folder}/{name} 결과가 없습니다")


def main():
    plt.rcParams["font.family"] = "Malgun Gothic"        # 한글 글꼴 (Windows)
    plt.rcParams["axes.unicode_minus"] = False
    vals = [read_row(folder, name) for _, folder, name, _, _ in STEPS]
    # 같은 최종 데이터에서 Baseline (실험이 아니라 비교용 참고)
    base_m, base_s = read_row("5class_E3_sitseg", "xyz")

    fig, ax = plt.subplots(figsize=(10, 5.2))
    x = range(len(STEPS))
    means = [m for m, _ in vals]
    stds = [s for _, s in vals]
    # 세로축이 0에서 시작하지 않으므로 막대 대신 점 + 오차 막대로 그린다 (막대는 길이로 읽혀 차이가 과장된다)
    ax.errorbar(x, means, yerr=stds, fmt="o", color=BLUE, ecolor=BLUE, markersize=9, elinewidth=2,
                capsize=5, zorder=3)
    for i, ((m, s), step) in enumerate(zip(vals, STEPS)):
        bold = "bold" if step[4] == "최종 선택" else "normal"
        ax.text(i, m + s + 0.03, step[4], ha="center", va="bottom", fontsize=9, color=TEXT2, fontweight=bold)
        ax.text(i, m + s + 0.008, f"{m:.3f}", ha="center", va="bottom", fontsize=10, color=TEXT, fontweight=bold)
    ax.axhline(base_m, color=TEXT2, lw=1.2, ls="--", zorder=1)
    ax.text(-0.4, base_m + 0.006, f"같은 최종 데이터의 Baseline(좌표만) {base_m:.3f}",
            ha="left", va="bottom", fontsize=9, color=TEXT2)

    ax.set_xticks(list(x))
    ax.set_xticklabels([f"{s[0]}\n{s[3]}" for s in STEPS], fontsize=9, color=TEXT)
    ax.set_ylim(0.65, 1.0)
    ax.set_xlim(-0.5, len(STEPS) - 0.5)
    ax.set_ylabel("검증 macro F1 (10겹 교차 검증, 시드 5개 평균 ± 표준편차)", fontsize=9, color=TEXT)
    ax.set_title("실험 진행: 진단 → 변경 → 결과", fontsize=13, color=TEXT, loc="left")
    ax.grid(axis="y", color=GRID, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    fig.text(0.01, 0.01, "E3·E6은 라벨 구간을 바꾼 실험이라 검증 window 수가 바뀐다 (E1·E2 158개, E3~E5 112개, E6 96개). "
             "이 경우 영상 단위 정확도와 클래스별 재현율도 함께 비교한다.", fontsize=8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out = ROOT / "docs" / "experiment_progress.png"
    fig.savefig(out, dpi=150)
    print("saved:", out)


if __name__ == "__main__":
    main()
