import argparse
import csv
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
from PIL import Image
from sklearn.metrics import f1_score
from torchvision import transforms as T

HERE = Path(__file__).parent
SPLIT_CSV = HERE / "split.csv"
FIGURES = HERE / "figures"
CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
EPOCHS = 8
MODULES = ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4", "fc"]
RUNS = [("scratch", 1), ("frozen", 1), ("frozen", 2), ("frozen", 3), ("unfreeze", 1), ("unfreeze", 2), ("unfreeze", 3)]

CONTROL = {
    "buildings": {"train": (200, 1996761), "validation": (218, 4837323), "test": (219, 4837559)},
    "forest": {"train": (200, 2032625), "validation": (237, 5276962), "test": (237, 5291326)},
    "glacier": {"train": (200, 2183923), "validation": (276, 6135652), "test": (277, 6157250)},
    "mountain": {"train": (200, 1950345), "validation": (262, 5789535), "test": (263, 5849765)},
    "sea": {"train": (200, 1987613), "validation": (255, 5655068), "test": (255, 5668011)},
    "street": {"train": (200, 1841817), "validation": (250, 5541845), "test": (251, 5547533)},
}

IMAGENET = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
REGIMES = {
    "scratch": {"weights": None, "lr": {"all": 3e-3}, "eval": []},
    "frozen": {"weights": IMAGENET, "lr": {"fc": 3e-3}, "eval": ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4"]},
    "unfreeze": {"weights": IMAGENET, "lr": {"fc": 3e-3, "layer4": 3e-4}, "eval": ["conv1", "bn1", "layer1", "layer2", "layer3"]},
}

TRAIN_TF = T.Compose([T.RandomResizedCrop(160, scale=(0.7, 1.0)), T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize(MEAN, STD)])
EVAL_TF = T.Compose([T.Resize((160, 160)), T.ToTensor(), T.Normalize(MEAN, STD)])
loss_fn = torch.nn.CrossEntropyLoss()


def show(header, rows):
    table = [header] + [[str(v) for v in row] for row in rows]
    widths = [max(len(row[i]) for row in table) for i in range(len(header))]
    for row in table:
        print("  ".join(v.ljust(w) for v, w in zip(row, widths)))
    print()


def make_split(data):
    rows = []
    rng = np.random.default_rng(0)
    for c in CLASSES:
        files = sorted(p.name for p in (data / "seg_train" / "seg_train" / c).iterdir())
        idx = np.arange(len(files))
        rng.shuffle(idx)
        rows += [(files[i], c, "train") for i in idx[:200]]
    rng = np.random.default_rng(0)
    for c in CLASSES:
        files = sorted(p.name for p in (data / "seg_test" / "seg_test" / c).iterdir())
        idx = np.arange(len(files))
        rng.shuffle(idx)
        cut = len(files) // 2
        rows += [(files[i], c, "validation") for i in idx[:cut]]
        rows += [(files[i], c, "test") for i in idx[cut:]]
    with open(SPLIT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "label", "part"])
        w.writerows(rows)


def read_split(part):
    with open(SPLIT_CSV, newline="") as f:
        return [(r["file"], r["label"]) for r in csv.DictReader(f) if r["part"] == part]


def split_sha256():
    return hashlib.sha256(SPLIT_CSV.read_bytes()).hexdigest()


def labels_of(part):
    return np.array([CLASSES.index(label) for _, label in read_split(part)])


class ImageDataset(torch.utils.data.Dataset):
    def __init__(self, data, part, transform):
        folder = data / "seg_train" / "seg_train" if part == "train" else data / "seg_test" / "seg_test"
        self.items = [(folder / label / f, CLASSES.index(label)) for f, label in read_split(part)]
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        return self.transform(Image.open(path).convert("RGB")), label


def train_loader(data):
    return torch.utils.data.DataLoader(ImageDataset(data, "train", TRAIN_TF), batch_size=32, shuffle=True,
                                       drop_last=False, num_workers=0)


def eval_loader(data, part):
    return torch.utils.data.DataLoader(ImageDataset(data, part, EVAL_TF), batch_size=64, shuffle=False, num_workers=0)


def build_model(regime, seed, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = REGIMES[regime]
    model = torchvision.models.resnet18(weights=cfg["weights"])
    model.fc = torch.nn.Linear(512, 6)
    for name, p in model.named_parameters():
        p.requires_grad = regime == "scratch" or name.split(".")[0] in cfg["lr"]
    model.to(device)
    if regime == "scratch":
        groups = [{"params": list(model.parameters()), "lr": 3e-3}]
    else:
        groups = [{"params": list(getattr(model, m).parameters()), "lr": lr} for m, lr in cfg["lr"].items()]
    return model, torch.optim.AdamW(groups, weight_decay=1e-4)


def set_train_mode(model, regime):
    model.train()
    for name in REGIMES[regime]["eval"]:
        getattr(model, name).eval()


@torch.no_grad()
def predict_logits(model, loader, device):
    model.eval()
    return torch.cat([model(x.to(device)).cpu() for x, _ in loader]).numpy()


def step(model, opt, x, y, device):
    opt.zero_grad()
    loss = loss_fn(model(x.to(device)), y.to(device))
    loss.backward()
    opt.step()
    return loss.item()


def select_run(logs):
    F = {key: log["val_macro_f1"][-1] for key, log in logs.items()}
    means = {r: np.mean([F[k] for k in F if k[0] == r]) for r in REGIMES}
    regime = max(means, key=means.get)
    seed = max((s for r, s in F if r == regime), key=lambda s: F[(regime, s)])
    return regime, seed, F, means


def load_logs():
    return {(r, s): json.loads((HERE / "runs" / f"{r}_seed{s}" / "run.json").read_text(encoding="utf-8"))
            for r, s in RUNS}


def check_split():
    rows, all_ok = [], True
    for c in CLASSES:
        cells, ok = [], True
        for part in ("train", "validation", "test"):
            names = [f for f, label in read_split(part) if label == c]
            got = (len(names), sum(int(Path(f).stem) for f in names))
            ok = ok and got == CONTROL[c][part]
            cells.append(f"{got[0]} / {got[1]}")
        all_ok = all_ok and ok
        rows.append([c, *cells, "так" if ok else "НІ"])
    print("=== Контроль поділу ===")
    show(["Клас", "train", "validation", "test", "Збіг"], rows)
    sets = [{f for f, _ in read_split(p)} for p in ("train", "validation", "test")]
    disjoint = not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    print(f"Усі 18 клітинок збігаються: {all_ok}. Жоден файл не входить у дві частини: {disjoint}\n")
    if not (all_ok and disjoint):
        raise SystemExit("Поділ не збігається з контрольною таблицею.")


def save_batch_figure(data):
    torch.manual_seed(0)
    x, y = next(iter(train_loader(data)))
    images = x[:16] * torch.tensor(STD).view(3, 1, 1) + torch.tensor(MEAN).view(3, 1, 1)
    fig, axes = plt.subplots(4, 4, figsize=(8, 8.5))
    for ax, img, label in zip(axes.flat, images, y[:16]):
        ax.imshow(img.clamp(0, 1).permute(1, 2, 0))
        ax.set_title(CLASSES[label], fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIGURES / "train_batch.png", dpi=100)
    plt.close(fig)


def initial_loss(data, device):
    rows = []
    for regime in ("scratch", "frozen"):
        model, _ = build_model(regime, 1, device)
        x, y = next(iter(train_loader(data)))
        set_train_mode(model, regime)
        with torch.no_grad():
            L0 = loss_fn(model(x.to(device)), y.to(device)).item()
        rows.append([regime, f"{L0:.4f}", f"{np.log(6):.4f}"])
    print("=== Початкова втрата ===")
    show(["Режим", "L0", "ln 6"], rows)


def check_parameters(device):
    rows = []
    for regime in REGIMES:
        model, opt = build_model(regime, 1, device)
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        in_opt = [p for g in opt.param_groups for p in g["params"]]
        if not all(p.requires_grad for p in in_opt) or sum(p.numel() for p in in_opt) != trainable:
            raise SystemExit(f"{regime}: в оптимізаторі є параметр із requires_grad=False")
        groups = "; ".join(f"{sum(p.numel() for p in g['params'])} з lr={g['lr']:g}" for g in opt.param_groups)
        rows.append([regime, total, trainable, groups])
    print("=== Параметри ===")
    show(["Режим", "Усього", "Навчаються", "Групи оптимізатора"], rows)


def five_steps(regime, data, device, correct=True):
    model, opt = build_model(regime, 1, device)
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    loader = iter(train_loader(data))
    if correct:
        set_train_mode(model, regime)
    else:
        model.train()
    for _ in range(5):
        x, y = next(loader)
        step(model, opt, x, y, device)
    after = model.state_dict()
    params = {name for name, _ in model.named_parameters()}
    rows, all_ok = [], True
    for m in MODULES:
        keys = [k for k in before if k.split(".")[0] == m]
        p_changed = any(not torch.equal(before[k], after[k]) for k in keys if k in params)
        bn_keys = [k for k in keys if "running_" in k or "num_batches_tracked" in k]
        bn_changed = any(not torch.equal(before[k], after[k]) for k in bn_keys) if bn_keys else None
        should_change = m not in REGIMES[regime]["eval"]
        ok = p_changed == should_change and bn_changed in (None, should_change)
        all_ok = all_ok and ok
        bn_text = "немає BN" if bn_changed is None else ("так" if bn_changed else "ні")
        rows.append([regime, m, "так" if p_changed else "ні", bn_text, "так" if ok else "НІ"])
    return rows, all_ok, before, after


def check_what_changes(data, device):
    header = ["Режим", "Модуль", "Параметри змінилися", "Статистики BN змінилися", "Як очікувано"]
    rows, all_ok = [], True
    for regime in ("frozen", "unfreeze"):
        r, ok, _, _ = five_steps(regime, data, device)
        rows += r
        all_ok = all_ok and ok
    print("=== Що змінюється за 5 кроків ===")
    show(header, rows)
    print(f"Усе як очікувано: {all_ok}\n")

    rows, _, before, after = five_steps("frozen", data, device, correct=False)
    print("=== Дослід: frozen із model.train() замість set_train_mode ===")
    show(header, rows)
    for stat in ("running_mean", "running_var"):
        key = f"layer1.0.bn1.{stat}"
        print(f"layer1.0.bn1: max |зміна {stat}| = {(after[key] - before[key]).abs().max().item():.6f}")
    print()
    return all_ok


def git_info():
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True, check=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain"], cwd=HERE, capture_output=True, text=True, check=True).stdout
        return commit, status.strip() != ""
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None, None


def train_run(regime, seed, data, device):
    out = HERE / "runs" / f"{regime}_seed{seed}"
    if (out / "weights.pt").exists() and (out / "run.json").exists():
        print(f"{out.name}: уже є, пропускаю")
        return
    out.mkdir(parents=True, exist_ok=True)
    model, opt = build_model(regime, seed, device)
    loader = train_loader(data)
    val_loader = eval_loader(data, "validation")
    y_val = labels_of("validation")
    losses, f1s, train_time = [], [], 0.0
    for epoch in range(1, EPOCHS + 1):
        start = time.time()
        set_train_mode(model, regime)
        total = 0.0
        for x, y in loader:
            total += step(model, opt, x, y, device) * len(y)
        train_time += time.time() - start
        losses.append(total / len(loader.dataset))
        logits = predict_logits(model, val_loader, device)
        f1s.append(float(f1_score(y_val, logits.argmax(1), average="macro")))
        print(f"{out.name} епоха {epoch}: втрата {losses[-1]:.4f}, macro-F1 validation {f1s[-1]:.4f}")

    commit, dirty = git_info()
    log = {
        "regime": regime, "seed": seed,
        "transforms": {"train": "RandomResizedCrop(160, scale=(0.7, 1.0)) -> RandomHorizontalFlip() -> ToTensor() -> Normalize",
                       "eval": "Resize((160, 160)) -> ToTensor() -> Normalize", "mean": list(MEAN), "std": list(STD)},
        "model": {"arch": "resnet18", "weights": None if regime == "scratch" else "IMAGENET1K_V1",
                  "fc": "Linear(512, 6)", "eval_modules": REGIMES[regime]["eval"], "lr": REGIMES[regime]["lr"],
                  "optimizer": "AdamW", "weight_decay": 1e-4, "betas": [0.9, 0.999], "eps": 1e-8,
                  "bn_momentum": 0.1, "bn_eps": 1e-5},
        "loop": {"epochs": EPOCHS, "train_batch": 32, "shuffle": True, "drop_last": False, "eval_batch": 64,
                 "num_workers": 0, "loss": "CrossEntropyLoss(mean)", "img_size": 160},
        "git_commit": commit, "git_dirty": dirty, "split_sha256": split_sha256(),
        "python": platform.python_version(), "torch": torch.__version__, "torchvision": torchvision.__version__,
        "device": str(device),
        "device_name": torch.cuda.get_device_name() if device.type == "cuda" else platform.processor() or platform.machine(),
        "train_loss": losses, "val_macro_f1": f1s, "train_time_s": train_time,
    }
    (out / "run.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    np.save(out / "val_logits.npy", logits)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out / "weights.pt")


def save_selected():
    regime, seed, F, _ = select_run(load_logs())
    state = torch.load(HERE / "runs" / f"{regime}_seed{seed}" / "weights.pt", map_location="cpu", weights_only=True)
    torch.save({"state_dict": state, "regime": regime, "seed": seed, "classes": CLASSES, "img_size": 160},
               HERE / "lab3_model.pt")
    print(f"Вибрано {regime}, зерно {seed} (F = {F[(regime, seed)]:.4f}), збережено lab3_model.pt")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    data = parser.parse_args().data
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Пристрій: {device}\n")
    FIGURES.mkdir(exist_ok=True)

    make_split(data)
    check_split()
    save_batch_figure(data)
    initial_loss(data, device)
    check_parameters(device)
    if not check_what_changes(data, device):
        raise SystemExit("Перевірки режимів не збіглися з очікуваним, до навчання не переходимо.")
    for regime, seed in RUNS:
        train_run(regime, seed, data, device)
    save_selected()


if __name__ == "__main__":
    main()
