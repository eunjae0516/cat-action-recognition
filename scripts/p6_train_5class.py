"""
p6. 5클래스 MLP 학습과 평가 (p3를 바탕으로 함. 모델은 p3의 ActionMLP = 교수님 Baseline MLP를 그대로 가져다 쓴다)

[p3와 같은 점]  Flatten → 128 → ReLU → 64 → ReLU → 클래스 수, Adam(lr 0.001), 30 epoch, 배치 16,
                CrossEntropyLoss, 마지막 epoch 모델 사용 (검증·테스트 점수로 epoch을 고르지 않음)

[p3에서 더한 것]
1. 입력 크기 = 30 × (프레임당 특징 수). 특징 수는 실험마다 다르다 (xyz만 78)
2. 표준화 (z-score): 특징마다 (값 - 평균) / 표준편차
   - 각도(라디안), 속도(/초), 좌표(몸길이 단위)는 크기가 서로 달라서, 그대로 넣으면 큰 값이 학습을 좌우한다
   - 평균과 표준편차는 **그때의 학습 데이터에서만** 계산하고 검증·테스트에는 그 값을 그대로 쓴다
   - 표준편차가 거의 0인 특징(예: 원점인 꼬리 시작 좌표)은 1로 나눈다 (0으로 나누기 방지)
3. 10겹 교차 검증 (run_cv) ← 실험 비교와 모델 선택은 이것으로만 한다
   - 학습·검증용 영상은 클래스당 10개이고 fold 번호 0~9가 붙어 있다 (make_labels_5class.py)
   - fold k: 번호가 k인 영상(클래스마다 1개) = 검증, 나머지 9개 = 학습 → 모델을 새로 학습해 검증 영상을 예측
   - 10번 반복하면 모든 영상이 정확히 한 번씩 검증 영상이 된다
   - 10번의 검증 예측을 **모두 모아서** 혼동 행렬과 지표를 한 번에 계산한다
     (검증 영상 1개짜리 점수 10개를 평균하는 것보다 흔들림이 적다)
4. 최종 모델 (run_final): 고른 실험 설정으로 학습·검증용 영상 전체(클래스당 10개)를 학습 → 별도 테스트 영상으로 한 번 평가
5. 평가 지표: Accuracy, 혼동 행렬, 클래스별 Precision / Recall / F1, macro F1 (모두 혼동 행렬에서 NumPy로 계산)
   - Precision = 그 클래스라고 예측한 것 중 맞은 비율 = TP / (TP + FP)
   - Recall    = 실제 그 클래스 중 맞힌 비율        = TP / (TP + FN)
   - F1        = 2 × P × R / (P + R)   (둘의 조화 평균)
   - macro F1  = 클래스별 F1의 단순 평균 (window 수가 적은 클래스도 똑같이 반영)
   - 실제(real) / 역재생(reversed) / 속도 변경(sped_up), 고양이 A / B로 나눈 정확도
   - 짝 동작 오분류율: 앉기↔일어서기, 걷기↔빠른 걷기
   - 오분류 목록(errors.csv): 틀린 window의 영상, 원본 프레임 범위, 정답, 예측, 확신도 → 영상을 다시 보고 원인 분석

실행:  python scripts/p6_train_5class.py --exp xyz              (교차 검증, 시드 42)
       python scripts/p6_train_5class.py --exp xyz --final      (최종 모델 + 테스트)
결과:  experiments/5class/cv/<exp>/seed<n>/     metrics.json, errors.csv, confusion_matrix.png, accuracy.png
       experiments/5class/final/<exp>/seed<n>/  model.pth, norm_stats.npz, metrics.json, confusion_matrix.png
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from p3_train_mlp import BATCH_SIZE, EPOCHS, LEARNING_RATE, SEQ_LENGTH, ActionMLP, evaluate

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ROOT = ROOT / "experiments" / "5class"
PAIRS = [("sit_down", "stand_up"), ("walking", "fast_walking")]


# ── 데이터 읽기 ──────────────────────────────────────────────────────
def load_dataset(data_dir):
    data_dir = Path(data_dir)
    with open(data_dir / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    class_names = [c for c, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    with open(data_dir / "info.json", encoding="utf-8") as f:
        info = json.load(f)
    with open(data_dir / "window_index.csv", encoding="utf-8") as f:
        index = list(csv.DictReader(f))
    return np.load(data_dir / "X.npy"), np.load(data_dir / "y.npy"), index, class_names, info


# ── 표준화 ───────────────────────────────────────────────────────────
def fit_standardizer(X_train):
    """학습 데이터의 모든 window, 모든 프레임에서 특징별 평균과 표준편차. X: (N, 30, F) → (F,), (F,)"""
    mean = X_train.mean(axis=(0, 1))
    std = X_train.std(axis=(0, 1))
    std = np.where(std < 1e-6, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def standardize(X, mean, std):
    return ((X - mean) / std).astype(np.float32)


# ── 지표 ─────────────────────────────────────────────────────────────
def confusion_matrix(y_true, y_pred, n):
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def precision_recall_f1(cm):
    """혼동 행렬(행 = 실제, 열 = 예측) → 클래스별 precision, recall, f1."""
    tp = np.diag(cm).astype(float)
    pred_total = cm.sum(axis=0)     # 열 합 = 그 클래스로 예측한 수 (TP + FP)
    true_total = cm.sum(axis=1)     # 행 합 = 실제 그 클래스 수 (TP + FN)
    precision = np.divide(tp, pred_total, out=np.zeros_like(tp), where=pred_total > 0)
    recall = np.divide(tp, true_total, out=np.zeros_like(tp), where=true_total > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(tp), where=(precision + recall) > 0)
    return precision, recall, f1


def summarize(y_true, y_pred, class_names):
    n = len(class_names)
    cm = confusion_matrix(y_true, y_pred, n)
    p, r, f1 = precision_recall_f1(cm)
    present = cm.sum(axis=1) > 0     # 실제로 있는 클래스만 macro 평균에 넣는다
    return {
        "n": int(len(y_true)),
        "accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))) if len(y_true) else None,
        "macro_f1": float(f1[present].mean()) if present.any() else None,
        "per_class": {c: {"precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4),
                          "f1": round(float(f1[i]), 4), "support": int(cm[i].sum())}
                      for i, c in enumerate(class_names)},
        "confusion_matrix_rows_true_cols_pred": cm.tolist(),
    }


def pair_confusion(cm, class_names, a, b):
    """짝 동작 a, b 사이의 오분류 비율: (a를 b로 + b를 a로) / (a, b 실제 window 수)."""
    if a not in class_names or b not in class_names:
        return None
    i, j = class_names.index(a), class_names.index(b)
    total = cm[i].sum() + cm[j].sum()
    return float((cm[i, j] + cm[j, i]) / total) if total else None


def most_confused(cm, class_names):
    """가장 많이 헷갈린 (정답, 예측) 쌍 = 다음 실험의 진단 출발점."""
    off = np.array(cm, dtype=int).copy()
    np.fill_diagonal(off, 0)
    if off.max() == 0:
        return None
    i, j = np.unravel_index(off.argmax(), off.shape)
    return {"true": class_names[i], "predicted": class_names[j], "count": int(off[i, j]),
            "rate_of_true_class": round(float(off[i, j] / max(np.array(cm)[i].sum(), 1)), 4)}


def report(rows, y_true, prob, class_names):
    """예측 결과 → 지표 묶음과 오분류 목록. rows: 해당 window들의 window_index 행"""
    y_pred = prob.argmax(axis=1)
    overall = summarize(y_true, y_pred, class_names)
    cm = np.array(overall["confusion_matrix_rows_true_cols_pred"])
    source = np.array([r["source"] for r in rows])
    cat = np.array([r["cat"] for r in rows])
    by = lambda arr, keys: {k: summarize(y_true[arr == k], y_pred[arr == k], class_names)["accuracy"]
                            for k in keys if np.any(arr == k)}

    # 영상 단위: 같은 영상(같은 source)의 window 확률 평균 → 가장 큰 클래스
    videos = {}
    for k, r in enumerate(rows):
        key = f"{r['video']} ({r['source']})"
        videos.setdefault(key, {"true": r["label"], "fold": r["fold"], "idx": []})["idx"].append(k)
    for v in videos.values():
        p = prob[v.pop("idx")].mean(axis=0)
        v["predicted"] = class_names[int(p.argmax())]
        v["confidence"] = round(float(p.max()), 4)
        v["correct"] = v["predicted"] == v["true"]

    errors = [{"video": r["video"], "source": r["source"], "cat": r["cat"], "fold": r["fold"],
               "orig_frame_start": r["orig_frame_start"], "orig_frame_end": r["orig_frame_end"],
               "true": class_names[y_true[k]], "predicted": class_names[y_pred[k]],
               "confidence": round(float(prob[k].max()), 4),
               "prob_true_class": round(float(prob[k, y_true[k]]), 4)}
              for k, r in enumerate(rows) if y_pred[k] != y_true[k]]
    return {
        "overall": overall,
        "accuracy_by_source": by(source, ("real", "reversed", "sped_up")),
        "accuracy_by_cat": by(cat, sorted(set(cat))),
        "pair_confusion_rate": {f"{a}<->{b}": pair_confusion(cm, class_names, a, b) for a, b in PAIRS},
        "most_confused_pair": most_confused(cm, class_names),
        "video_level_accuracy": float(np.mean([v["correct"] for v in videos.values()])),
        "video_level": videos,
    }, errors


# ── 그래프 ───────────────────────────────────────────────────────────
def plot_accuracy(train_curve, eval_curve, eval_name, title, path):
    epochs = np.arange(1, len(train_curve) + 1)
    plt.figure(figsize=(7, 4.5))
    plt.plot(epochs, train_curve, "o-", ms=3, lw=2, color="#257de0", label="Train")
    if eval_curve is not None:
        plt.plot(epochs, eval_curve, "s-", ms=3, lw=2, color="#f47230", label=eval_name)
    plt.ylim(-0.02, 1.02)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (window level)")
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_confusion(cm, class_names, path, title):
    cm = np.asarray(cm)
    n = len(class_names)
    plt.figure(figsize=(1.3 * n + 2.2, 1.1 * n + 1.8))
    plt.imshow(cm, cmap="Blues")
    plt.colorbar(fraction=0.046)
    ticks = np.arange(n)
    plt.xticks(ticks, class_names, rotation=30, ha="right")
    plt.yticks(ticks, class_names)
    for i in range(n):
        for j in range(n):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def write_errors(errors, path):
    fields = ["video", "source", "cat", "fold", "orig_frame_start", "orig_frame_end",
              "true", "predicted", "confidence", "prob_true_class"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(sorted(errors, key=lambda e: (e["true"], e["video"], int(e["orig_frame_start"]))))


# ── 학습 ─────────────────────────────────────────────────────────────
def balanced_class_weights(y, n_classes):
    """클래스 가중치 = 전체 개수 / (클래스 수 × 그 클래스 개수).
    개수가 적은 클래스일수록 가중치가 커서, 그 클래스를 틀렸을 때 손실이 더 크게 잡힌다.
    예: 학습 window 115개 중 fast_walking 13개 → 115 / (5 × 13) ≈ 1.77, walking 34개 → 0.68
    (학습 데이터의 라벨 개수만 쓰므로 검증·테스트 정보는 들어가지 않는다)"""
    counts = np.bincount(y, minlength=n_classes).astype(np.float32)
    counts[counts == 0] = 1.0
    return len(y) / (n_classes * counts)


def train_model(X_tr, y_tr, n_classes, seed, epochs=EPOCHS, X_ev=None, y_ev=None, class_weight=False):
    """표준화(학습 통계) → MLP 학습. epoch마다 학습 정확도와 (있으면) 평가 정확도를 기록한다.
    class_weight=True 이면 손실 함수에 클래스 가중치를 준다 (실험 E4: 적은 클래스 보정)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mean, std = fit_standardizer(X_tr)
    X_tr = standardize(X_tr, mean, std)
    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr)),
                        batch_size=BATCH_SIZE, shuffle=True, generator=g)
    ev_loader = None
    if X_ev is not None and len(X_ev):
        ev_loader = DataLoader(TensorDataset(torch.tensor(standardize(X_ev, mean, std)), torch.tensor(y_ev)),
                               batch_size=BATCH_SIZE)

    model = ActionMLP(input_size=SEQ_LENGTH * X_tr.shape[2], num_classes=n_classes).to(device)
    weight = torch.tensor(balanced_class_weights(y_tr, n_classes)).to(device) if class_weight else None
    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    train_curve, eval_curve = [], []
    for _ in range(epochs):
        model.train()
        correct = 0
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            correct += (logits.argmax(dim=1) == y).sum().item()
        train_curve.append(correct / len(y_tr))
        if ev_loader is not None:
            _, pred, _ = evaluate(model, ev_loader, criterion, device)
            eval_curve.append(float(np.mean(pred == y_ev)))
    return model, mean, std, train_curve, (eval_curve or None)


def predict_proba(model, X, mean, std):
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(standardize(X, mean, std)).to(device))
        return torch.softmax(logits, dim=1).cpu().numpy()


def run_cv(data_dir, out_dir, seed=42, epochs=EPOCHS, save_files=True, verbose=True, class_weight=False):
    """k겹 교차 검증 (fold 수는 split csv에서 정해짐). 모든 fold의 검증 예측을 모아서 한 번에 평가한다."""
    X, y, index, class_names, info = load_dataset(data_dir)
    split = np.array([r["split"] for r in index])
    fold = np.array([int(r["fold"]) if r["fold"] != "" else -1 for r in index])
    folds = sorted(set(fold[split == "trainval"]))

    prob_all = np.zeros((len(y), len(class_names)), dtype=np.float32)
    done = np.zeros(len(y), dtype=bool)
    train_curves, val_curves, fold_acc = [], [], {}
    for k in folds:
        tr = (split == "trainval") & (fold != k)
        va = (split == "trainval") & (fold == k)
        model, mean, std, tc, vc = train_model(X[tr], y[tr], len(class_names), seed, epochs, X[va], y[va],
                                                 class_weight=class_weight)
        prob_all[va] = predict_proba(model, X[va], mean, std)
        done[va] = True
        train_curves.append(tc)
        val_curves.append(vc)
        fold_acc[int(k)] = float(np.mean(prob_all[va].argmax(1) == y[va]))

    rows = [index[i] for i in np.where(done)[0]]
    res, errors = report(rows, y[done], prob_all[done], class_names)
    metrics = {
        "mode": "cross_validation", "experiment": info["experiment"], "feature_groups": info["feature_groups"],
        "features_per_frame": info["features_per_frame"], "input_size": SEQ_LENGTH * info["features_per_frame"],
        "seed": seed, "folds": len(folds), "classes": class_names,
        "val_windows": int(done.sum()),
        "final_train_acc_mean_over_folds": float(np.mean([c[-1] for c in train_curves])),
        "val_acc_by_fold": fold_acc,
        "val": res,
        "settings": {"epochs": epochs, "batch_size": BATCH_SIZE, "lr": LEARNING_RATE,
                     "standardization": "z-score, training-fold statistics only",
                     "model": "last epoch (no selection on validation)",
                     "class_weight": "balanced" if class_weight else "none"},
    }
    if save_files:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        write_errors(errors, out_dir / "errors.csv")
        ov = res["overall"]
        plot_confusion(ov["confusion_matrix_rows_true_cols_pred"], class_names, out_dir / "confusion_matrix.png",
                       f"{info['experiment']} | {len(folds)}-fold CV (seed {seed}), val windows n={ov['n']}")
        plot_accuracy(np.mean(train_curves, axis=0), np.mean(val_curves, axis=0), "Validation (mean of folds)",
                      f"{info['experiment']} CV (seed {seed}) - val acc {ov['accuracy']:.3f}, macro F1 {ov['macro_f1']:.3f}",
                      out_dir / "accuracy.png")
    if verbose:
        ov = res["overall"]
        print(f"[CV {info['experiment']} | seed {seed}] {len(folds)} folds | train acc {metrics['final_train_acc_mean_over_folds']:.3f} | "
              f"val acc {ov['accuracy']:.3f} | macro F1 {ov['macro_f1']:.3f} | video acc {res['video_level_accuracy']:.3f}")
    return metrics


def run_final(data_dir, out_dir, seed=42, epochs=EPOCHS, save_model=True, verbose=True, class_weight=False):
    """학습·검증용 영상 전체로 학습 → 테스트 영상으로 평가 (있을 때).
    test  = 테스트 1 (같은 촬영 세션에서 떼어 둔 영상)
    test2 = 테스트 2 (test_ 영상: 다른 장소·각도에서 따로 찍은 영상) → metrics["test2"], 파일 이름 뒤에 _test2"""
    X, y, index, class_names, info = load_dataset(data_dir)
    split = np.array([r["split"] for r in index])
    tr = split == "trainval"
    model, mean, std, tc, _ = train_model(X[tr], y[tr], len(class_names), seed, epochs,
                                      class_weight=class_weight)
    metrics = {"mode": "final", "experiment": info["experiment"], "feature_groups": info["feature_groups"],
               "features_per_frame": info["features_per_frame"], "seed": seed, "classes": class_names,
               "train_windows": int(tr.sum()), "final_train_acc": tc[-1],
               "class_weight": "balanced" if class_weight else "none", "test": None, "test2": None}
    errors_of = {}
    for sp in ("test", "test2"):
        te = split == sp
        if te.any():
            rows = [index[i] for i in np.where(te)[0]]
            metrics[sp], errors_of[sp] = report(rows, y[te], predict_proba(model, X[te], mean, std), class_names)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    if save_model:
        torch.save(model.state_dict(), out_dir / "model.pth")
        np.savez(out_dir / "norm_stats.npz", mean=mean, std=std)   # 예측할 때 같은 표준화를 쓰려고 저장
        with open(out_dir / "labels.json", "w", encoding="utf-8") as f:
            json.dump({c: i for i, c in enumerate(class_names)}, f, indent=2, ensure_ascii=False)
    for sp, tag, title in (("test", "", "TEST 1 (held-out, same session)"),
                           ("test2", "_test2", "TEST 2 (new place/angle)")):
        if metrics[sp]:
            write_errors(errors_of[sp], out_dir / f"errors{tag}.csv")
            ov = metrics[sp]["overall"]
            plot_confusion(ov["confusion_matrix_rows_true_cols_pred"], class_names,
                           out_dir / f"confusion_matrix{tag}.png",
                           f"{info['experiment']} | {title} (seed {seed}), windows n={ov['n']}")
    if verbose:
        parts = [f"{sp} acc {metrics[sp]['overall']['accuracy']:.3f} | macro F1 {metrics[sp]['overall']['macro_f1']:.3f}"
                 for sp in ("test", "test2") if metrics[sp]]
        msg = " || ".join(parts) if parts else "테스트 영상 없음 (모델만 저장)"
        print(f"[FINAL {info['experiment']} | seed {seed}] train acc {tc[-1]:.3f} | {msg}")
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="xyz", help="실험 이름 (예: xyz, xyz+vel)")
    ap.add_argument("--root", default=DEFAULT_ROOT, help="experiments/5class")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--final", action="store_true", help="최종 모델 학습 + 테스트 평가")
    ap.add_argument("--class-weight", action="store_true", help="손실에 클래스 가중치 (적은 클래스 보정)")
    a = ap.parse_args()
    root = Path(a.root)
    data = root / "datasets" / a.exp
    name = a.exp + ("_cw" if a.class_weight else "")
    if a.final:
        run_final(data, root / "final" / name / f"seed{a.seed}", seed=a.seed, class_weight=a.class_weight)
    else:
        m = run_cv(data, root / "cv" / name / f"seed{a.seed}", seed=a.seed, class_weight=a.class_weight)
        print("Confusion matrix (rows = true, cols = predicted):", m["classes"])
        print(np.array(m["val"]["overall"]["confusion_matrix_rows_true_cols_pred"]))
        print("most confused:", m["val"]["most_confused_pair"])


if __name__ == "__main__":
    main()
