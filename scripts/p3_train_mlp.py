"""
p3. Baseline MLP 학습과 평가 (교수님 p3_train_mlp.py를 고양이 26관절용으로 수정)

[교수님 원본과 같은 점]  모델 구조(Flatten → 128 → ReLU → 64 → ReLU → 클래스 수),
    Adam(lr=0.001), 30 epoch, 배치 16, CrossEntropyLoss, seed 42

[달라진 점]
1. 입력 크기: 30 × 99 (사람) → 30 × 78 (고양이 26관절 × xyz)
2. 클래스 수: 원본은 3으로 고정돼 있었다 → labels.json에서 읽는다
3. 모델 저장: 원본은 validation 정확도가 가장 높은 epoch를 저장했다.
   이번에는 클래스당 영상이 2개뿐이라 validation 세트를 따로 둘 수 없다.
   test 점수로 epoch를 고르면 test 데이터가 모델 선택에 쓰이는 정보 누출이 되므로,
   정해진 30 epoch를 학습한 "마지막" 모델을 저장한다. test는 매 epoch 기록만 한다(선택에 안 씀).
4. 결과 저장: results/accuracy.png, results/confusion_matrix.png, results/metrics.json, results/train_log.csv

실행:  python scripts/p3_train_mlp.py      (먼저 p2_create_dataset.py 실행)
"""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # 화면 없이 그림 파일로만 저장
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
RESULT_DIR = ROOT / "results"

SEQ_LENGTH = 30
N_FEATURES = 26 * 3   # 78
BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001
SEED = 42


class ActionMLP(nn.Module):
    """교수님 Baseline MLP. 입력 크기만 26관절에 맞게 바꿨다."""

    def __init__(self, input_size=SEQ_LENGTH * N_FEATURES, num_classes=3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),                 # (배치, 30, 78) → (배치, 2340)
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.network(x)


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, preds, probs = 0.0, [], []
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            total_loss += criterion(logits, y).item() * len(y)
            probs.append(torch.softmax(logits, dim=1).cpu())
            preds.append(logits.argmax(dim=1).cpu())
    return total_loss, torch.cat(preds).numpy(), torch.cat(probs).numpy()


def plot_accuracy(log, test_acc, path):
    epochs = [r["epoch"] for r in log]
    plt.figure(figsize=(7, 4.5))
    plt.plot(epochs, [r["train_acc"] for r in log], "o-", ms=3, label="Train accuracy")
    plt.plot(epochs, [r["test_acc"] for r in log], "s-", ms=3, label="Test accuracy (monitoring only)")
    plt.ylim(-0.02, 1.02)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (window level)")
    plt.title(f"Baseline MLP - final test accuracy {test_acc:.3f}")
    plt.grid(alpha=0.3)
    plt.legend(loc="center right")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_confusion(cm, class_names, path, title):
    plt.figure(figsize=(4.8, 4.2))
    plt.imshow(cm, cmap="Blues")
    plt.colorbar(fraction=0.046)
    ticks = np.arange(len(class_names))
    plt.xticks(ticks, class_names)
    plt.yticks(ticks, class_names)
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    X_train, y_train = np.load(DATA_DIR / "X_train.npy"), np.load(DATA_DIR / "y_train.npy")
    X_test, y_test = np.load(DATA_DIR / "X_test.npy"), np.load(DATA_DIR / "y_test.npy")
    with open(DATA_DIR / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    class_names = [name for name, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    num_classes = len(class_names)

    train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    test_ds = TensorDataset(torch.tensor(X_test), torch.tensor(y_test))
    g = torch.Generator().manual_seed(SEED)  # 섞는 순서를 고정해 결과를 재현 가능하게
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, generator=g)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)

    model = ActionMLP(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    log = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss, train_correct = 0.0, 0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(y)
            train_correct += (logits.argmax(dim=1) == y).sum().item()

        test_loss, test_pred, _ = evaluate(model, test_loader, criterion, device)
        row = {"epoch": epoch,
               "train_loss": train_loss / len(train_ds), "train_acc": train_correct / len(train_ds),
               "test_loss": test_loss / len(test_ds), "test_acc": float(np.mean(test_pred == y_test))}
        log.append(row)
        print(f"Epoch {epoch:02d}/{EPOCHS} | Train Loss: {row['train_loss']:.4f} | Train Acc: {row['train_acc']:.3f}"
              f" | Test Loss: {row['test_loss']:.4f} | Test Acc: {row['test_acc']:.3f}")

    # 마지막 epoch 모델 저장 (test로 고르지 않는다)
    torch.save(model.state_dict(), MODEL_DIR / "baseline_mlp.pth")

    # 최종 평가 -----------------------------------------------------------
    _, test_pred, test_prob = evaluate(model, test_loader, criterion, device)
    test_acc = float(np.mean(test_pred == y_test))
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_test, test_pred):
        cm[t, p] += 1

    # 영상 단위 예측: 같은 영상의 window 확률을 평균 (교수님 p4와 같은 방식)
    with open(DATA_DIR / "window_index.csv", encoding="utf-8") as f:
        test_index = [r for r in csv.DictReader(f) if r["split"] == "test"]
    video_results = {}
    for r in test_index:
        video_results.setdefault(r["video"], {"true": r["label"], "rows": []})["rows"].append(int(r["row"]))
    for v in video_results.values():
        mean_prob = test_prob[v.pop("rows")].mean(axis=0)
        v["predicted"] = class_names[int(mean_prob.argmax())]
        v["probabilities"] = {c: round(float(p), 4) for c, p in zip(class_names, mean_prob)}

    plot_accuracy(log, test_acc, RESULT_DIR / "accuracy.png")
    plot_confusion(cm, class_names, RESULT_DIR / "confusion_matrix.png",
                   f"Test confusion matrix (windows, n={len(y_test)})")

    with open(RESULT_DIR / "train_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0].keys()))
        w.writeheader()
        w.writerows(log)
    metrics = {
        "classes": class_names,
        "train_windows": int(len(y_train)), "test_windows": int(len(y_test)),
        "final_train_acc": log[-1]["train_acc"], "final_test_acc": test_acc,
        "confusion_matrix_rows_true_cols_pred": cm.tolist(),
        "video_level_test": video_results,
        "settings": {"seq_length": SEQ_LENGTH, "features_per_frame": N_FEATURES, "epochs": EPOCHS,
                     "batch_size": BATCH_SIZE, "lr": LEARNING_RATE, "seed": SEED,
                     "model_saved": "last epoch (no selection on test)"},
    }
    with open(RESULT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print("\nTraining completed.")
    print(f"Final test accuracy (window level): {test_acc:.3f}")
    print("Confusion matrix (rows = true, cols = predicted):", class_names)
    print(cm)
    print("Video-level test predictions:")
    for name, v in video_results.items():
        print(f"  {name:14s} true={v['true']:9s} pred={v['predicted']:9s} {v['probabilities']}")


if __name__ == "__main__":
    main()
