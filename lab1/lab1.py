import sys

import numpy as np
import torch
from sklearn.datasets import load_iris

EPS = 1e-6

def load_data():
    iris = load_iris()
    X, y = iris.data, iris.target
    rng = np.random.default_rng(0)
    train_idx, test_idx = [], []
    for c in (0, 1, 2):
        idx = rng.permutation(np.flatnonzero(y == c))
        train_idx.extend(idx[:35])
        test_idx.extend(idx[35:])
    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0, ddof=0)
    return (X_train - mean) / std, y_train, (X_test - mean) / std, y_test


def init_params():
    rng = np.random.default_rng(0)
    W1 = rng.normal(0, np.sqrt(2 / 4), size=(4, 8))
    W2 = rng.normal(0, np.sqrt(2 / (8 + 3)), size=(8, 3))
    return {"W1": W1, "b1": np.zeros(8), "W2": W2, "b2": np.zeros(3)}


def log_softmax(Z):
    m = Z.max(axis=1, keepdims=True)
    return Z - m - np.log(np.exp(Z - m).sum(axis=1, keepdims=True))


def forward(params, X, y):
    Z1 = X @ params["W1"] + params["b1"]
    A1 = np.maximum(Z1, 0)
    Z2 = A1 @ params["W2"] + params["b2"]
    logp = log_softmax(Z2)
    N = len(y)
    loss = -logp[np.arange(N), y].mean()
    cache = {"X": X, "Z1": Z1, "A1": A1, "P": np.exp(logp), "y": y}
    return loss, cache


def backward(params, cache, divide_by_n=True):
    X, Z1, A1, P, y = cache["X"], cache["Z1"], cache["A1"], cache["P"], cache["y"]
    N = len(y)
    Y = np.zeros_like(P)
    Y[np.arange(N), y] = 1
    dZ2 = P - Y
    if divide_by_n:
        dZ2 = dZ2 / N
    dW2 = A1.T @ dZ2
    db2 = dZ2.sum(axis=0)
    dA1 = dZ2 @ params["W2"].T
    dZ1 = dA1 * (Z1 > 0)
    dW1 = X.T @ dZ1
    db1 = dZ1.sum(axis=0)
    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}


def torch_loss_and_grads(params, X, y):
    model = torch.nn.Sequential(
        torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 3)
    ).double()
    with torch.no_grad():
        model[0].weight.copy_(torch.tensor(params["W1"].T))
        model[0].bias.copy_(torch.tensor(params["b1"]))
        model[2].weight.copy_(torch.tensor(params["W2"].T))
        model[2].bias.copy_(torch.tensor(params["b2"]))
    loss = torch.nn.functional.cross_entropy(model(torch.tensor(X)), torch.tensor(y, dtype=torch.long))
    loss.backward()
    grads = {
        "W1": model[0].weight.grad.numpy().T,
        "b1": model[0].bias.grad.numpy(),
        "W2": model[2].weight.grad.numpy().T,
        "b2": model[2].bias.grad.numpy(),
    }
    return loss.item(), grads


def check(X, y, bug):
    params = init_params()
    loss, cache = forward(params, X, y)
    grads = backward(params, cache, divide_by_n=not bug)
    loss_t, grads_t = torch_loss_and_grads(params, X, y)

    title = "Навмисна помилка: без ділення на N" if bug else "Правильна реалізація"
    print(f"\n=== {title} ===\n")

    print("Звірка з PyTorch (поріг 1e-12)")
    print(f"{'Величина':<14}{'Макс. різниця':>16}  Пройдено")
    pairs = [("Втрата", np.array(loss), np.array(loss_t))]
    pairs += [("Градієнт " + n, grads[n], grads_t[n]) for n in ("W1", "b1", "W2", "b2")]
    for label, a, b in pairs:
        diff = np.abs(a - b).max()
        ok = np.isfinite(a).all() and np.isfinite(b).all() and diff <= 1e-12
        print(f"{label:<14}{diff:>16.3e}  {'так' if ok else 'НІ'}")
    print(f"\nВтрата NumPy:   {loss:.17g}")
    print(f"Втрата PyTorch: {loss_t:.17g}\n")

    print("Чисельна перевірка (поріг 1e-7)")
    print(f"{'Параметр':<10}{'backward()':>22}{'Чисельна':>22}{'Різниця':>12}  Пройдено")
    for name, idx in (("W1", (0, 0)), ("b1", (0,)), ("W2", (0, 0)), ("b2", (0,))):
        original = params[name][idx]
        params[name][idx] = original + EPS
        loss_plus, _ = forward(params, X, y)
        params[name][idx] = original - EPS
        loss_minus, _ = forward(params, X, y)
        params[name][idx] = original
        g_num = (loss_plus - loss_minus) / (2 * EPS)
        g_man = grads[name][idx]
        diff = abs(g_num - g_man)
        ok = np.isfinite(g_num) and np.isfinite(g_man) and diff <= 1e-7
        label = f"{name}{list(idx)}"
        print(f"{label:<10}{g_man:>22.12e}{g_num:>22.12e}{diff:>12.3e}  {'так' if ok else 'НІ'}")


def main():
    X, y, _, _ = load_data()
    check(X, y, bug="--bug" in sys.argv)


if __name__ == "__main__":
    main()
