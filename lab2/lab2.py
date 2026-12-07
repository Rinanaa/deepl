from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve

from lab2_starter import load_predictions, split_summary

RESULTS = Path(__file__).parent / "results"

SMALL_SETS = {
    "A": ([0.9, 0.7, 0.7, 0.4, 0.2, 0.1], [0, 1, 0, 1, 0, 0]),
    "B": ([0.9, 0.6, 0.3], [0, 0, 0]),
    "C": ([0.8] + [0.5] * 11 + [0.2], [1, 1] + [0] * 10 + [0]),
}


def confusion(s, y, t):
    pred = s >= t
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))
    return {"threshold": t, "TP": tp, "FP": fp, "FN": fn, "TN": tn, "C": 10 * fn + fp}


def fast_table(s, y):
    order = np.argsort(-s, kind="stable")
    s, y = s[order], y[order]
    last = np.append(s[1:] != s[:-1], True)
    tp = np.concatenate([[0], np.cumsum(y == 1)[last]])
    fp = np.concatenate([[0], np.cumsum(y == 0)[last]])
    fn = np.sum(y == 1) - tp
    tn = np.sum(y == 0) - fp
    thresholds = np.concatenate([[np.inf], s[last]])
    return pd.DataFrame({"threshold": thresholds, "TP": tp, "FP": fp, "FN": fn, "TN": tn, "C": 10 * fn + fp})


def fast_best(table):
    return table.iloc[table["C"].argmin()]


def slow_table(s, y):
    s, y = np.array(s), np.array(y)
    thresholds = sorted(set(s) | {np.inf}, reverse=True)
    return pd.DataFrame([confusion(s, y, t) for t in thresholds])


def slow_best(table):
    best = table.iloc[0]
    for _, row in table.iterrows():
        if row["C"] < best["C"]:
            best = row
    return best


def precision_recall(r):
    precision = r["TP"] / (r["TP"] + r["FP"]) if r["TP"] + r["FP"] > 0 else "не визначена"
    recall = r["TP"] / (r["TP"] + r["FN"]) if r["TP"] + r["FN"] > 0 else "не визначена"
    return precision, recall


def check_small_sets():
    all_ok = True
    for name, (s, y) in SMALL_SETS.items():
        fast = fast_table(np.array(s), np.array(y))
        slow = slow_table(s, y)
        same_table = np.array_equal(fast.to_numpy(), slow.to_numpy())
        same_best = fast_best(fast)["threshold"] == slow_best(slow)["threshold"]
        all_ok = all_ok and same_table and same_best
        print(f"\nНабір {name}")
        print(slow.to_string(index=False))
        print(f"Таблиці збігаються: {same_table}, поріг: {slow_best(slow)['threshold']}, пороги збігаються: {same_best}")
    return all_ok


def plot_curves(y, s, points):
    precision, recall, _ = precision_recall_curve(y, s)
    plt.figure()
    plt.plot(recall, precision)
    for label, r in points.items():
        p, rc = precision_recall(r)
        plt.plot(rc, p, "o", label=label)
    plt.xlabel("Повнота (recall)")
    plt.ylabel("Точність (precision)")
    plt.title("Крива точність–повнота, validation")
    plt.legend()
    plt.savefig(RESULTS / "pr_curve_val.png", dpi=120)
    plt.close()

    fpr, tpr, _ = roc_curve(y, s)
    plt.figure()
    plt.plot(fpr, tpr)
    plt.plot([0, 1], [0, 1], "--", color="grey")
    for label, r in points.items():
        plt.plot(r["FP"] / (r["FP"] + r["TN"]), r["TP"] / (r["TP"] + r["FN"]), "o", label=label)
    plt.xlabel("Частка хибних тривог FPR")
    plt.ylabel("Повнота TPR")
    plt.title("ROC-крива, validation")
    plt.legend()
    plt.savefig(RESULTS / "roc_curve_val.png", dpi=120)
    plt.close()


def rules_table(s, y, rules):
    rows = []
    for name, t in rules.items():
        r = confusion(s, y, t)
        p, rc = precision_recall(r)
        rows.append({"Правило": name, **r, "Precision": p, "Recall": rc})
    return pd.DataFrame(rows)


def main():
    data = load_predictions(RESULTS)
    print("=== Поділ ===")
    print(split_summary(data).to_string(index=False))

    print("\n=== Перевірка пошуку порога на малих наборах ===")
    if not check_small_sets():
        raise SystemExit("Перевірку не пройдено, до test не переходимо.")

    s_val, y_val = data["validation_scores"], data["validation_y"]
    table = fast_table(s_val, y_val)
    table.to_csv(RESULTS / "val_threshold_candidates.csv", index=False, lineterminator="\n")
    t_star = float(fast_best(table)["threshold"])
    (RESULTS / "threshold.txt").write_text(repr(t_star) + "\n", newline="\n")

    print("\n=== Validation ===")
    print(f"ROC-AUC = {roc_auc_score(y_val, s_val):.6f}, кандидатів: {len(table)}, t* = {t_star!r}")
    print(rules_table(s_val, y_val, {"0.5": 0.5, "t*": t_star, "+inf": np.inf}).to_string(index=False))
    plot_curves(y_val, s_val, {"0.5": confusion(s_val, y_val, 0.5), "t*": confusion(s_val, y_val, t_star)})

    s_test, y_test = data["test_scores"], data["test_y"]
    print("\n=== Test ===")
    print(rules_table(s_test, y_test, {"t*": t_star, "0.5": 0.5}).to_string(index=False))

    rows, amount = data["test_row_ids"], data["test_amount"]
    pred = s_test >= t_star
    errors = []
    for kind, mask in (("FP", pred & (y_test == 0)), ("FN", ~pred & (y_test == 1))):
        idx = np.flatnonzero(mask)
        idx = idx[np.argsort(rows[idx])][:5]
        for i in idx:
            errors.append({"Рядок CSV": rows[i], "Тип": kind, "Мітка": y_test[i], "Оцінка s": s_test[i],
                           "s - t*": s_test[i] - t_star, "Amount": amount[i]})
    print("\n=== Перші п'ять FP і FN за номером рядка CSV ===")
    print(pd.DataFrame(errors).to_string(index=False))


if __name__ == "__main__":
    main()
