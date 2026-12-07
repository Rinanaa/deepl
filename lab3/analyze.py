import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score

from train import (CLASSES, FIGURES, HERE, eval_loader, labels_of, load_logs, predict_logits, read_split,
                   select_run, show, split_sha256)


def check_hashes(logs):
    current = split_sha256()
    for key, log in logs.items():
        if log["split_sha256"] != current:
            raise SystemExit(f"Хеш split.csv у журналі {key} не збігається з поточним split.csv.")
    print(f"Хеш split.csv однаковий у всіх семи журналах і збігається з поточним: {current}\n")


def runs_table(logs):
    rows = [[i, r, s, f"{log['train_loss'][-1]:.4f}", f"{log['val_macro_f1'][-1]:.4f}", f"{log['train_time_s']:.0f}"]
            for i, ((r, s), log) in enumerate(logs.items(), start=1)]
    print("=== Сім запусків ===")
    show(["#", "Режим", "Зерно", "Втрата train", "macro-F1 val", "Час, с"], rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    colors = {"scratch": "tab:red", "frozen": "tab:blue", "unfreeze": "tab:green"}
    styles = {1: "-", 2: "--", 3: ":"}
    for (r, s), log in logs.items():
        epochs = range(1, len(log["train_loss"]) + 1)
        ax1.plot(epochs, log["train_loss"], styles[s], color=colors[r], label=f"{r}, зерно {s}")
        ax2.plot(epochs, log["val_macro_f1"], styles[s], color=colors[r], label=f"{r}, зерно {s}")
    ax1.set(xlabel="Епоха", ylabel="Втрата на train", title="Втрата на train")
    ax2.set(xlabel="Епоха", ylabel="macro-F1 на validation", title="macro-F1 на validation")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "curves.png", dpi=110)
    plt.close(fig)


def effects(logs):
    _, _, F, means = select_run(logs)
    R = {r: max(F[k] for k in F if k[0] == r) - min(F[k] for k in F if k[0] == r) for r in ("frozen", "unfreeze")}
    R_max = max(R.values())
    d_pre = means["frozen"] - F[("scratch", 1)]
    d_unf = means["unfreeze"] - means["frozen"]

    def verdict(d):
        return "не відрізняється від розкиду" if abs(d) <= R_max else "вартий перевірки"

    print("=== Розклад ефектів ===")
    show(["Величина", "Значення"], [
        ["F frozen (середнє), R frozen", f"{means['frozen']:.4f}, {R['frozen']:.4f}"],
        ["F unfreeze (середнє), R unfreeze", f"{means['unfreeze']:.4f}, {R['unfreeze']:.4f}"],
        ["F scratch, зерно 1", f"{F[('scratch', 1)]:.4f}"],
        ["R", f"{R_max:.4f}"],
        ["d_pre", f"{d_pre:+.4f}, {verdict(d_pre)}"],
        ["d_unf", f"{d_unf:+.4f}, {verdict(d_unf)}"],
        ["d_pre + d_unf", f"{d_pre + d_unf:+.4f}"],
    ])


def test(data, logs):
    regime, seed, F, _ = select_run(logs)
    ckpt = torch.load(HERE / "lab3_model.pt", map_location="cpu", weights_only=True)
    if (ckpt["regime"], ckpt["seed"]) != (regime, seed) or ckpt["classes"] != CLASSES:
        raise SystemExit("lab3_model.pt не відповідає правилу вибору за журналами.")
    model = torchvision.models.resnet18(weights=None)
    model.fc = torch.nn.Linear(512, 6)
    model.load_state_dict(ckpt["state_dict"])
    logits = predict_logits(model, eval_loader(data, "test"), torch.device("cpu"))
    y = labels_of("test")
    pred = logits.argmax(1)
    acc = float(np.mean(pred == y))
    cm = confusion_matrix(y, pred, labels=range(6))

    print("=== Вибір і test ===")
    print(f"Вибрано {regime}, зерно {seed}; lab3_model.pt відповідає правилу вибору")
    print(f"macro-F1 validation: {F[(regime, seed)]:.4f}")
    print(f"macro-F1 test: {f1_score(y, pred, average='macro'):.4f}")
    print(f"accuracy test: {acc:.4f}, SE = {np.sqrt(acc * (1 - acc) / len(y)):.4f} (n = {len(y)})\n")
    print("Матриця плутанини (рядки — справжній клас, стовпці — передбачений):")
    show(["", *CLASSES], [[CLASSES[i], *cm[i]] for i in range(6)])

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.imshow(cm, cmap="Blues")
    for i in range(6):
        for j in range(6):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set(xticks=range(6), yticks=range(6), xticklabels=CLASSES, yticklabels=CLASSES,
           xlabel="Передбачений клас", ylabel="Справжній клас", title="Матриця плутанини, test")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(FIGURES / "confusion_matrix.png", dpi=110)
    plt.close(fig)

    pairs = sorted((-cm[i, j], i, j) for i in range(6) for j in range(6) if i != j and cm[i, j] > 0)
    files = [f for f, _ in read_split("test")]
    probs = torch.softmax(torch.tensor(logits), dim=1).numpy()
    picks, rank = [], 0
    while len(picks) < 5 and rank < len(y):
        for minus_count, i, j in pairs:
            idx = sorted(np.flatnonzero((y == i) & (pred == j)), key=lambda k: files[k])
            if rank < len(idx) and len(picks) < 5:
                picks.append((idx[rank], -minus_count))
        rank += 1

    print("=== П'ять характерних помилок ===")
    show(["Файл", "Справжній", "Передбачений", "Імовірність", "Кількість"],
         [[files[k], CLASSES[y[k]], CLASSES[pred[k]], f"{probs[k, pred[k]]:.3f}", n] for k, n in picks])

    fig, axes = plt.subplots(1, len(picks), figsize=(3 * len(picks), 3.4))
    for ax, (k, _) in zip(np.atleast_1d(axes), picks):
        ax.imshow(Image.open(data / "seg_test" / "seg_test" / CLASSES[y[k]] / files[k]).convert("RGB"))
        ax.set_title(f"{files[k]}\n{CLASSES[y[k]]} → {CLASSES[pred[k]]}", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIGURES / "test_errors.png", dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    data = parser.parse_args().data
    FIGURES.mkdir(exist_ok=True)
    logs = load_logs()
    check_hashes(logs)
    runs_table(logs)
    effects(logs)
    test(data, logs)


if __name__ == "__main__":
    main()
