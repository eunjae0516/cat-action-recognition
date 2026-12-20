"""
p7. 실험 실행기: 교차 검증으로 실험 하나(또는 몇 개)를 돌려 비교표에 쌓는다 + 최종 모델 테스트

[교수님 최종 기준에 맞춘 사용법]  실험은 한 번에 하나씩, 앞 실험의 진단으로 다음 실험을 고른다.
  1) python scripts/p7_run_experiments.py --exps xyz
     → 혼동 행렬(cv/xyz/seed42/confusion_matrix.png)과 errors.csv를 보고 가장 많이 헷갈린 쌍을 찾는다 (진단)
  2) 그 문제를 겨냥한 특징 하나를 더한다 (변경). 예: 걷기↔빠른 걷기를 헷갈리면 속도 → --exps xyz+vel
  3) cv_summary.csv에서 이전 실험과 비교한다 (결과) → 이유와 다음 방향을 docs/experiment_log.md에 적는다 (해석)
  4) 마지막에 검증 결과로 고른 설정 하나만 --final 로 학습해 테스트 영상으로 한 번 평가한다

[공정한 비교를 위해 같게 두는 것]
  같은 fold 분할, 같은 window 설정(30프레임, 15간격), 같은 MLP 구조와 학습 조건, 같은 시드 목록.
  실험마다 다른 것은 '프레임당 특징'(입력층 크기) 하나뿐이다.

[시드를 여러 개 쓰는 이유]
  데이터가 적으면 가중치 초기값과 배치 순서(=시드)에 따라 정확도가 꽤 달라진다.
  시드마다 10겹 교차 검증을 한 번씩 돌리고, 시드 5개의 평균 ± 표준편차로 비교한다.
  두 실험의 차이가 표준편차보다 작으면 "차이가 있다고 보기 어렵다"고 해석한다.
  시드만 바꾼 재실행은 별도 실험이 아니다 (한 실험의 신뢰도를 보여 주는 용도).

실행:  python scripts/p7_run_experiments.py --exps xyz
       python scripts/p7_run_experiments.py --exps xyz+vel,xyz+angle      (여러 개도 가능)
       python scripts/p7_run_experiments.py --final xyz+vel                (최종 모델 + 테스트)
       python scripts/p7_run_experiments.py --exps xyz+vel --class-weight  (손실에 클래스 가중치 → 이름 xyz+vel_cw)
       python scripts/p7_run_experiments.py --exps xyz --no-reverse --out experiments/3class --tag 3class
결과:  experiments/5class/cv_summary.csv, cv_summary.png (같은 실험을 다시 돌리면 그 줄만 바뀐다)
       experiments/5class/cv/<exp>/seed<n>/   (그래프와 errors.csv는 첫 시드만)
       experiments/5class/final/<exp>/        test_summary.json, seed<n>/model.pth ...
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from p5_create_dataset_5class import DEFAULT_KEYPOINTS, DEFAULT_LABELS, DEFAULT_SPLIT, build_dataset
from p6_train_5class import PAIRS, run_cv, run_final

ROOT = Path(__file__).resolve().parent.parent
SEEDS = [42, 43, 44, 45, 46]


def mean_std(values):
    v = [x for x in values if x is not None]
    return (float(np.mean(v)), float(np.std(v))) if v else (None, None)


def collect(results, key):
    """시드별 결과(metrics의 val 또는 test 부분)에서 비교표에 넣을 값들을 모은다."""
    series = {
        "acc": [r["overall"]["accuracy"] for r in results],
        "macro_f1": [r["overall"]["macro_f1"] for r in results],
        "video_acc": [r["video_level_accuracy"] for r in results],
    }
    for s in ("real", "reversed", "sped_up"):
        series[f"acc_{s}"] = [r["accuracy_by_source"].get(s) for r in results]
    for c in ("A", "B"):
        series[f"acc_cat{c}"] = [r["accuracy_by_cat"].get(c) for r in results]
    for a, b in PAIRS:
        series[f"confusion_{a}<->{b}"] = [r["pair_confusion_rate"][f"{a}<->{b}"] for r in results]
    row = {}
    for k, vals in series.items():
        m, s = mean_std(vals)
        row[f"{key}_{k}_mean"], row[f"{key}_{k}_std"] = m, s
    return row


def plot_summary(rows, path, title):
    names = [r["experiment"] for r in rows]
    x = np.arange(len(names))
    w = 0.38
    plt.figure(figsize=(max(6, 1.6 * len(names) + 2), 4.5))
    for k, (key, label, color) in enumerate([("val_acc", "Accuracy", "#257de0"),
                                              ("val_macro_f1", "Macro F1", "#f47230")]):
        m = [float(r[f"{key}_mean"]) for r in rows]
        s = [float(r[f"{key}_std"]) for r in rows]
        pos = x + (k - 0.5) * w
        plt.bar(pos, m, w - 0.02, yerr=s, capsize=4, color=color, label=label)
        for px, mv in zip(pos, m):
            plt.text(px, mv + 0.03, f"{mv:.2f}", ha="center", va="bottom", fontsize=8)
    plt.xticks(x, [f"{n}\n({r['features_per_frame']}/frame)" for n, r in zip(names, rows)], fontsize=8)
    plt.ylim(0, 1.12)
    plt.ylabel(f"Validation score, {rows[0]['folds']}-fold CV (mean ± std over seeds)")
    plt.title(title)
    plt.grid(axis="y", alpha=0.3)
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def update_summary(path, new_rows):
    """기존 cv_summary.csv를 읽어 같은 실험 줄은 바꾸고, 새 실험은 뒤에 붙인다 (실행 순서 = 실험 순서)."""
    rows = []
    if path.exists():
        with open(path, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    for nr in new_rows:
        nr = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in nr.items()}
        for i, r in enumerate(rows):
            if r["experiment"] == nr["experiment"]:
                rows[i] = nr
                break
        else:
            rows.append(nr)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return rows


def fmt(m, s):
    return "   -   " if m in (None, "") else f"{float(m):.3f}±{float(s):.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=DEFAULT_LABELS)
    ap.add_argument("--split", default=DEFAULT_SPLIT)
    ap.add_argument("--keypoints", default=DEFAULT_KEYPOINTS)
    ap.add_argument("--out", default=ROOT / "experiments" / "5class", help="결과 최상위 폴더")
    ap.add_argument("--no-reverse", action="store_true", help="역재생·속도 변경 클래스 없이 (3클래스)")
    ap.add_argument("--tag", default="5class", help="그래프 제목에 쓰는 이름")
    ap.add_argument("--exps", default=None, help="쉼표로 구분한 실험 이름. 예: xyz 또는 xyz+vel,xyz+angle")
    ap.add_argument("--final", default=None, help="최종 모델로 고른 실험 이름 (테스트 영상으로 평가)")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--class-weight", action="store_true",
                    help="손실에 클래스 가중치 (적은 클래스 보정). 결과 이름 뒤에 _cw가 붙는다")
    a = ap.parse_args()
    if not a.exps and not a.final:
        ap.error("--exps 또는 --final 중 하나를 주세요")
    out_root = Path(a.out)
    seeds = [int(s) for s in a.seeds.split(",")]
    cw = a.class_weight
    suffix = "_cw" if cw else ""          # 같은 특징이라도 가중치를 쓰면 다른 실험으로 기록

    if a.final:
        data_dir = build_dataset(a.final, a.labels, a.split, a.keypoints, out_root / "datasets",
                                 reverse=not a.no_reverse, verbose=False)
        results = [run_final(data_dir, out_root / "final" / (a.final + suffix) / f"seed{s}", seed=s,
                             save_model=True, class_weight=cw) for s in seeds]
        summary = {"experiment": a.final + suffix, "seeds": seeds, "train_windows": results[0]["train_windows"]}
        found = []
        for sp in ("test", "test2"):                 # test = 테스트 1, test2 = 테스트 2 (test_ 영상)
            tests = [r[sp] for r in results if r.get(sp)]
            if tests:
                summary.update(collect(tests, sp))
                found.append(sp)
        if not found:
            summary["note"] = "테스트 영상 없음: 모델만 저장했다"
        with open(out_root / "final" / (a.final + suffix) / "test_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        for sp in found:
            print(f"==> FINAL {a.final + suffix} [{sp}]: acc {fmt(summary[f'{sp}_acc_mean'], summary[f'{sp}_acc_std'])}, "
                  f"macro F1 {fmt(summary[f'{sp}_macro_f1_mean'], summary[f'{sp}_macro_f1_std'])}")
        print("saved:", out_root / "final" / (a.final + suffix))
        return

    new_rows = []
    for exp in a.exps.split(","):
        data_dir = build_dataset(exp, a.labels, a.split, a.keypoints, out_root / "datasets",
                                 reverse=not a.no_reverse, verbose=(exp == a.exps.split(",")[0]))
        results = [run_cv(data_dir, out_root / "cv" / (exp + suffix) / f"seed{s}", seed=s, save_files=(i == 0),
                          class_weight=cw) for i, s in enumerate(seeds)]
        r0 = results[0]
        row = {"experiment": exp + suffix, "class_weight": "balanced" if cw else "none", "feature_groups": "+".join(r0["feature_groups"]),
               "features_per_frame": r0["features_per_frame"], "folds": r0["folds"], "seeds": len(seeds)}
        row.update(collect([r["val"] for r in results], "val"))
        m, s = mean_std([r["final_train_acc_mean_over_folds"] for r in results])
        row["train_acc_mean"], row["train_acc_std"] = m, s
        mc = r0["val"]["most_confused_pair"]
        row["most_confused_seed42"] = f"{mc['true']}->{mc['predicted']} ({mc['count']})" if mc else ""
        new_rows.append(row)
        print(f"==> {exp + suffix}: val acc {fmt(row['val_acc_mean'], row['val_acc_std'])}, "
              f"macro F1 {fmt(row['val_macro_f1_mean'], row['val_macro_f1_std'])}, most confused: {row['most_confused_seed42']}\n")

    out_root.mkdir(parents=True, exist_ok=True)
    rows = update_summary(out_root / "cv_summary.csv", new_rows)
    plot_summary(rows, out_root / "cv_summary.png", f"Feature comparison ({a.tag}, Baseline MLP, cross-validation)")

    print(f"{'experiment':22s} {'feat':>4s} {'val acc':>12s} {'macro F1':>12s} {'train acc':>12s} "
          f"{'sit<->stand':>12s} {'walk<->fast':>12s}  most confused")
    for r in rows:
        print(f"{r['experiment']:22s} {int(r['features_per_frame']):4d} {fmt(r['val_acc_mean'], r['val_acc_std']):>12s} "
              f"{fmt(r['val_macro_f1_mean'], r['val_macro_f1_std']):>12s} {fmt(r['train_acc_mean'], r['train_acc_std']):>12s} "
              f"{fmt(r['val_confusion_sit_down<->stand_up_mean'], r['val_confusion_sit_down<->stand_up_std']):>12s} "
              f"{fmt(r['val_confusion_walking<->fast_walking_mean'], r['val_confusion_walking<->fast_walking_std']):>12s}  "
              f"{r['most_confused_seed42']}")
    print("saved:", out_root / "cv_summary.csv", "|", out_root / "cv_summary.png")


if __name__ == "__main__":
    main()
