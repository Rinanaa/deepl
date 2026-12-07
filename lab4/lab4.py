import argparse
import csv
import inspect
import json
import platform
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torchvision
from onnx import numpy_helper
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image
from sklearn.metrics import f1_score
from torchvision import transforms as T

HERE = Path(__file__).parent
CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
N = 1502


def show(header, rows):
    table = [header] + [[str(v) for v in row] for row in rows]
    widths = [max(len(row[i]) for row in table) for i in range(len(header))]
    for row in table:
        print("  ".join(v.ljust(w) for v, w in zip(row, widths)))
    print()


def name_sum(rows):
    return sum(int(Path(f).stem) for f, _ in rows)


def load_images(rows, folder, tf):
    return np.stack([tf(Image.open(folder / label / f).convert("RGB")).numpy() for f, label in rows])


def make_session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def onnx_logits(path, x):
    sess = make_session(path)
    return np.concatenate([sess.run(["logits"], {"input": x[i:i + 64]})[0] for i in range(0, len(x), 64)])


class Reader(CalibrationDataReader):
    def __init__(self, x):
        self.items = iter(x)

    def get_next(self):
        item = next(self.items, None)
        return None if item is None else {"input": item[None]}


def quantize(prep, out, x_cal, per_channel):
    start = time.perf_counter()
    quantize_static(str(prep), str(out), Reader(x_cal), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    per_channel=per_channel, calibrate_method=CalibrationMethod.MinMax)
    return time.perf_counter() - start


def quality(pred, pred_fp32, y):
    right, right_fp32 = pred == y, pred_fp32 == y
    b = int(np.sum(right & ~right_fp32))
    c = int(np.sum(~right & right_fp32))
    return {"macro_f1": float(f1_score(y, pred, average="macro")), "accuracy": float(np.mean(right)),
            "agreement": float(np.mean(pred == pred_fp32)), "b": b, "c": c,
            "delta_acc": (b - c) / len(y), "se_delta": float(np.sqrt(b + c) / len(y)),
            "beyond_noise": bool(abs(b - c) > 2 * np.sqrt(b + c))}


def channel_ranges(path):
    model = onnx.load(str(path))
    weights = {w.name: numpy_helper.to_array(w) for w in model.graph.initializer}
    rows = []
    for node in model.graph.node:
        if node.op_type == "Conv":
            w = weights[node.input[1]]
            alpha = np.abs(w).reshape(w.shape[0], -1).max(axis=1)
            r = float(alpha.max() / np.median(alpha))
            rows.append({"conv": node.name, "r": r, "bits": float(np.log2(r))})
    return rows


def latency(sessions, x):
    times = {name: [] for name in sessions}
    rounds = {name: [] for name in sessions}
    for _ in range(3):
        for name, sess in sessions.items():
            for _ in range(20):
                sess.run(["logits"], {"input": x})
            current = []
            for _ in range(100):
                t0 = time.perf_counter()
                sess.run(["logits"], {"input": x})
                t1 = time.perf_counter()
                current.append((t1 - t0) * 1000)
            times[name] += current
            rounds[name].append(float(np.percentile(current, 50)))
    return {name: {"p50_ms": float(np.percentile(times[name], 50)), "p95_ms": float(np.percentile(times[name], 95)),
                   "p50_rounds_ms": rounds[name], "all_ms": times[name]} for name in sessions}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    res = {}

    ckpt = torch.load(args.model, map_location="cpu", weights_only=True)
    if ckpt["classes"] != CLASSES:
        raise SystemExit("Порядок класів у моделі не збігається з ЛР3.")
    model = torchvision.models.resnet18(weights=None)
    model.fc = torch.nn.Linear(512, 6)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    size = ckpt["img_size"]
    tf = T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(MEAN, STD)])

    with open(args.split, newline="") as f:
        split = list(csv.DictReader(f))
    train = [(r["file"], r["label"]) for r in split if r["part"] == "train"]
    test = [(r["file"], r["label"]) for r in split if r["part"] == "test"]
    cal = [sorted(train)[i] for i in np.random.default_rng(0).permutation(1200)[:200]]
    cal_classes = {c: sum(label == c for _, label in cal) for c in CLASSES}
    res["split"] = {"train": [len(train), name_sum(train)], "test": [len(test), name_sum(test)],
                    "calibration": [len(cal), name_sum(cal)], "calibration_classes": cal_classes}
    print("=== Поділ і калібрувальна вибірка ===")
    show(["Частина", "Кількість", "Сума імен", "Контроль"], [
        ["train", len(train), name_sum(train), (len(train), name_sum(train)) == (1200, 11993084)],
        ["test", len(test), name_sum(test), (len(test), name_sum(test)) == (1502, 33351444)],
        ["калібрування", len(cal), name_sum(cal), (len(cal), name_sum(cal)) == (200, 1921470)],
    ])
    show(CLASSES, [[cal_classes[c] for c in CLASSES]])
    if res["split"]["train"] != [1200, 11993084] or res["split"]["test"] != [1502, 33351444] \
            or name_sum(cal) != 1921470 or list(cal_classes.values()) != [40, 35, 36, 33, 29, 27]:
        raise SystemExit("Поділ або калібрувальна вибірка не збігаються з контрольними числами.")

    x_test = load_images(test, args.data / "seg_test" / "seg_test", tf)
    x_cal = load_images(cal, args.data / "seg_train" / "seg_train", tf)
    y = np.array([CLASSES.index(label) for _, label in test])

    with torch.no_grad():
        z_torch = np.concatenate([model(torch.from_numpy(x_test[i:i + 64])).numpy() for i in range(0, N, 64)])

    fp32, prep = HERE / "lab4_fp32.onnx", HERE / "lab4_prep.onnx"
    int8, int8_pt = HERE / "lab4_int8.onnx", HERE / "lab4_int8_per_tensor.onnx"
    extra = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    start = time.perf_counter()
    torch.onnx.export(model, torch.from_numpy(x_test[:1]), str(fp32), opset_version=17, input_names=["input"],
                      output_names=["logits"], dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, **extra)
    export_time = time.perf_counter() - start

    z_fp32 = onnx_logits(fp32, x_test)
    ops = [node.op_type for node in onnx.load(str(fp32)).graph.node]
    pred_torch, pred_fp32 = z_torch.argmax(1), z_fp32.argmax(1)
    res["export"] = {"max_abs_logit_diff": float(np.abs(z_fp32 - z_torch).max()),
                     "argmax_agreement": float(np.mean(pred_fp32 == pred_torch)),
                     "macro_f1_torch": float(f1_score(y, pred_torch, average="macro")),
                     "macro_f1_onnx_fp32": float(f1_score(y, pred_fp32, average="macro")),
                     "conv_nodes": ops.count("Conv"), "batchnorm_nodes": ops.count("BatchNormalization"),
                     "export_time_s": export_time}
    e = res["export"]
    print("=== Експорт ===")
    show(["Величина", "Значення"], [
        ["max |z_ONNX - z_PyTorch|", f"{e['max_abs_logit_diff']:.3e}"],
        ["збіг класів", f"{e['argmax_agreement']:.4f}"],
        ["macro-F1 PyTorch", f"{e['macro_f1_torch']:.4f}"],
        ["macro-F1 ONNX FP32", f"{e['macro_f1_onnx_fp32']:.4f}"],
        ["вузлів Conv / BatchNormalization", f"{e['conv_nodes']} / {e['batchnorm_nodes']}"],
        ["час експорту, с", f"{export_time:.2f}"],
    ])

    start = time.perf_counter()
    quant_pre_process(str(fp32), str(prep), skip_symbolic_shape=True)
    prep_time = time.perf_counter() - start
    res["quantization"] = {"pre_process_time_s": prep_time,
                           "per_channel_time_s": quantize(prep, int8, x_cal, True),
                           "per_tensor_time_s": quantize(prep, int8_pt, x_cal, False)}
    q = res["quantization"]
    print(f"Підготовка графа {prep_time:.2f} с, квантизація поканальна {q['per_channel_time_s']:.2f} с, "
          f"потензорна {q['per_tensor_time_s']:.2f} с\n")

    pred_int8 = onnx_logits(int8, x_test).argmax(1)
    pred_int8_pt = onnx_logits(int8_pt, x_test).argmax(1)
    res["quality"] = {"fp32": quality(pred_fp32, pred_fp32, y), "int8": quality(pred_int8, pred_fp32, y),
                      "int8_per_tensor": quality(pred_int8_pt, pred_fp32, y)}
    acc = res["quality"]["fp32"]["accuracy"]
    res["quality"]["se_single_model"] = float(np.sqrt(acc * (1 - acc) / N))
    print("=== Якість на test ===")
    show(["Варіант", "macro-F1", "accuracy", "Згода", "b", "c", "dacc ± SE", "Понад шум"],
         [[name, f"{r['macro_f1']:.4f}", f"{r['accuracy']:.4f}", f"{r['agreement']:.4f}", r["b"], r["c"],
           f"{r['delta_acc']:+.4f} ± {r['se_delta']:.4f}", r["beyond_noise"]]
          for name, r in res["quality"].items() if name != "se_single_model"])
    print(f"SE однієї моделі sqrt(p(1-p)/n) = {res['quality']['se_single_model']:.4f}\n")

    ranges = channel_ranges(fp32)
    rs = np.array([r["r"] for r in ranges])
    res["channel_ranges"] = {"convs": ranges, "median_r": float(np.median(rs)), "median_bits": float(np.log2(np.median(rs)))}
    print("=== Діапазони каналів (три найбільші r) ===")
    show(["Згортка", "r", "log2 r"], [[r["conv"], f"{r['r']:.2f}", f"{r['bits']:.2f}"]
                                      for r in sorted(ranges, key=lambda r: -r["r"])[:3]])
    print(f"Медіана r за {len(ranges)} згортками: {np.median(rs):.2f} ({np.log2(np.median(rs)):.2f} біта)\n")

    sessions = {"fp32": make_session(fp32), "int8": make_session(int8)}
    lat = latency(sessions, x_test[:1])
    for name, path in (("fp32", fp32), ("int8", int8)):
        lat[name]["file_mb"] = path.stat().st_size / 1e6
    lat["speedup_p50"] = lat["fp32"]["p50_ms"] / lat["int8"]["p50_ms"]
    f_r, i_r = lat["fp32"]["p50_rounds_ms"], lat["int8"]["p50_rounds_ms"]
    lat["measured"] = bool(max(f_r) < min(i_r) or max(i_r) < min(f_r))
    res["latency"] = lat
    print("=== Затримка, B = 1, 1 потік ===")
    show(["Варіант", "Файл, МБ", "p50, мс", "p95, мс", "p50 за раундами, мс"],
         [[name, f"{lat[name]['file_mb']:.2f}", f"{lat[name]['p50_ms']:.2f}", f"{lat[name]['p95_ms']:.2f}",
           " / ".join(f"{v:.2f}" for v in lat[name]["p50_rounds_ms"])] for name in ("fp32", "int8")])
    print(f"Прискорення p50: {lat['speedup_p50']:.2f}, зміна виміряна: {lat['measured']}\n")

    res["environment"] = {"cpu": platform.processor(), "machine": platform.machine(),
                          "os": f"{platform.system()} {platform.release()} ({platform.version()})",
                          "python": platform.python_version(), "torch": torch.__version__, "onnx": onnx.__version__,
                          "onnxruntime": ort.__version__, "intra_op_threads": 1, "inter_op_threads": 1,
                          "latency_batch": 1, "quality_batch": 64, "first_test_image": test[0][0]}
    for k, v in res["environment"].items():
        print(f"{k}: {v}")
    (HERE / "lab4_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
