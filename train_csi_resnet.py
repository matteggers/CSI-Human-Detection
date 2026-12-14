#!/usr/bin/env python3
"""CSI-HAR ResNet-18: recording-safe windows, validation selection, final test."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import zipfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

LABELS = ('bend', 'fall', 'run', 'sitdown', 'standup', 'walk')
KAGGLE_DATASET = "sayakghorai34/csi-har-dataset"
FILE_RE = re.compile(r"^user_(\d+)_sample_(\d+)_(bend|fall|liedown|run|sitdown|standup|walk)_A\.csv$", re.I)


@dataclass(frozen=True)
class Recording:
    path: Path
    user: int
    trial: int
    label: str

    def key(self):
        return f"user_{self.user}_sample_{self.trial}_{self.label}_A.csv"


def discover(root: Path):
    if not root.is_dir():
        raise ValueError(f"Data directory does not exist: {root}")
    found = {}
    for p in sorted(root.rglob("*.csv")):
        match = FILE_RE.fullmatch(p.name)
        if not match:
            continue  # annotation, phase, and unrelated CSVs
        user, trial, label = match.groups()
        recording = Recording(p.resolve(), int(user), int(trial), label.lower())
        if recording.key() in found:
            raise ValueError(f"Duplicate recording name: {found[recording.key()].path} and {p}")
        found[recording.key()] = recording
    if not found:
        raise ValueError(f"No amplitude files found under {root}; expected user_3_sample_1_bend_A.csv")
    return sorted(found.values(), key=lambda s: (s.label, s.user, s.trial))


def validate_inventory(records):
    """Refuse a partial dataset or a mirror with unexpected trial counts."""
    counts = Counter((r.user, r.label) for r in records)
    expected = {(u, label) for u in (1, 2, 3) for label in LABELS}
    if set(counts) != expected or any(counts[k] != 20 for k in expected):
        raise ValueError(
            f"Incomplete/unexpected CSI-HAR inventory: {len(records)} recordings, "
            f"{len(counts)} subject/activity groups. Expected 20 recordings in each present subject/activity group. "
            "Check the download or provide the correct extracted directory with --data."
        )


def extract_nested_zips(root):
    """Some dataset mirrors put the original CSV tree inside a ZIP file."""
    target = root / "_extracted"
    for archive in sorted(root.rglob("*.zip")):
        if target in archive.parents:
            continue
        with zipfile.ZipFile(archive) as z:
            members = z.infolist()
            if not any(FILE_RE.fullmatch(Path(m.filename).name) for m in members):
                continue
            for m in members:
                destination = (target / m.filename).resolve()
                if not destination.is_relative_to(target.resolve()):
                    raise ValueError(f"Unsafe path in {archive}: {m.filename}")
                if m.file_size > 100_000_000:
                    raise ValueError(f"Unexpectedly large member in {archive}: {m.filename}")
            z.extractall(target)


def ensure_dataset(root: Path):
    """Reuse complete local data; download only if no usable amplitude CSVs exist."""
    root = root.expanduser().resolve()
    if root.exists():
        try:
            records = discover(root)
        except ValueError as exc:
            if "No amplitude files" not in str(exc):
                raise
            extract_nested_zips(root)
            try:
                records = discover(root)
            except ValueError as nested_exc:
                if "No amplitude files" not in str(nested_exc):
                    raise
            else:
                validate_inventory(records)
                print(f"Using existing dataset: {root} ({len(records)} recordings)")
                return root
        else:
            validate_inventory(records)
            print(f"Using existing dataset: {root} ({len(records)} recordings)")
            return root
    try:
        import kagglehub
    except ImportError as exc:
        raise SystemExit("Install kagglehub with ./setup_wsl.sh before downloading.") from exc
    print(f"Downloading {KAGGLE_DATASET} to {root} ...", flush=True)
    root.mkdir(parents=True, exist_ok=True)
    try:
        kagglehub.dataset_download(KAGGLE_DATASET, output_dir=str(root))
    except Exception as exc:
        raise SystemExit(f"Kaggle download failed: {exc}. Check network and Kaggle account access.") from exc
    try:
        records = discover(root)
    except ValueError as exc:
        if "No amplitude files" not in str(exc):
            raise
        extract_nested_zips(root)
        records = discover(root)
    validate_inventory(records)
    print(f"Download complete: {len(records)} recordings in {root}")
    return root


def read_matrix(path: Path):
    try:
        x = np.loadtxt(path, delimiter=",", dtype=np.float32, ndmin=2)
    except ValueError as exc:
        raise ValueError(f"Non-numeric or malformed amplitude CSV: {path}: {exc}") from exc
    if x.shape[1] == 52:
        x = x.T
    elif x.shape[0] == 52:
        pass
    else:
        raise ValueError(f"{path}: expected 52 columns (or rows), got {x.shape}")
    if x.shape[1] < 32 or not np.isfinite(x).all():
        raise ValueError(f"{path}: needs >=32 time points and finite numbers")
    return x


def inspect_data(records, verify_all=False):
    counts = Counter((r.user, r.label) for r in records)
    print(f"Found {len(records)} amplitude recordings; {len({r.user for r in records})} users")
    for label in LABELS:
        print(f"  {label:9s}: {sum(r.label == label for r in records)}")
    print(f"Per user/activity: {dict(sorted(counts.items()))}")
    probe = records if verify_all else [records[0]]
    shapes = Counter(tuple(read_matrix(r.path).shape) for r in probe)
    print(f"Validated {len(probe)} CSV(s); matrix shapes [channels, time]: {dict(shapes)}")


def split_records(records, seed, train_fraction=0.70, val_fraction=0.15):
    if train_fraction <= 0 or val_fraction <= 0 or train_fraction + val_fraction >= 1:
        raise ValueError("Fractions must be positive and leave a nonempty test fraction")
    groups = defaultdict(list)
    for r in records:
        groups[(r.user, r.label)].append(r)
    rng = random.Random(seed)
    parts = {"train": [], "val": [], "test": []}
    for group, items in sorted(groups.items()):
        items = sorted(items, key=lambda r: r.key())
        rng.shuffle(items)
        n = len(items)
        n_train = round(n * train_fraction)
        n_val = round(n * val_fraction)
        if min(n_train, n_val, n - n_train - n_val) < 1:
            raise ValueError(f"Not enough recordings in stratum {group}: {n}")
        parts["train"].extend(items[:n_train])
        parts["val"].extend(items[n_train:n_train + n_val])
        parts["test"].extend(items[n_train + n_val:])
    for key in parts:
        parts[key].sort(key=lambda r: r.key())
    keys = {name: {r.key() for r in rows} for name, rows in parts.items()}
    assert not (keys["train"] & keys["val"] or keys["train"] & keys["test"] or keys["val"] & keys["test"])
    return parts


def split_manifest(parts, root, seed):
    manifest = {"data_root": str(root.resolve()), "split_seed": seed,
                "strategy": "recording_level_stratified_by_subject_and_activity_70_15_15",
                "splits": {k: [r.key() for r in v] for k, v in parts.items()}}
    manifest["split_id"] = hashlib.sha256(json.dumps(manifest["splits"], sort_keys=True).encode()).hexdigest()[:16]
    return manifest


def get_windows(matrix, length, stride):
    # Keep the last partial interval by aligning a final full window to the end.
    t = matrix.shape[1]
    if t <= length:
        starts = [0]
        if t < length:
            matrix = np.pad(matrix, ((0, 0), (0, length - t)), mode="edge")
    else:
        starts = list(range(0, t - length + 1, stride))
        if starts[-1] != t - length:
            starts.append(t - length)
    chunks = []
    for start in starts:
        x = matrix[:, start:start + length].copy()
        # Per-window per-subcarrier normalization is applied identically at inference.
        x -= x.mean(axis=1, keepdims=True)
        x /= np.maximum(x.std(axis=1, keepdims=True), 1e-5)
        chunks.append(x[None, :, :])
    return np.stack(chunks).astype(np.float32)


def load_windows(records, length, stride):
    xs, ys, groups = [], [], []
    for i, r in enumerate(records):
        chunks = get_windows(read_matrix(r.path), length, stride)
        xs.append(chunks)
        ys.extend([LABELS.index(r.label)] * len(chunks))
        groups.extend([i] * len(chunks))
    return np.concatenate(xs), np.asarray(ys, np.int64), np.asarray(groups, np.int64)


def ml_modules():
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, Dataset
        from torchvision.models import ResNet18_Weights, resnet18
        from sklearn.metrics import classification_report, confusion_matrix, f1_score
    except ImportError as exc:
        raise SystemExit(f"Missing ML dependency ({exc}). Run ./setup_wsl.sh first.") from exc
    return torch, nn, Dataset, DataLoader, ResNet18_Weights, resnet18, classification_report, confusion_matrix, f1_score


def make_model(nn, resnet18, weights_enum, pretrained=False):
    # Optional ImageNet weights download only when explicitly requested.
    model = resnet18(weights=weights_enum.IMAGENET1K_V1 if pretrained else None)
    old = model.conv1
    stem = nn.Conv2d(1, 64, kernel_size=7, stride=(1, 2), padding=3, bias=False)
    if pretrained:
        with __import__("torch").no_grad():
            stem.weight.copy_(old.weight.mean(dim=1, keepdim=True))
    model.conv1 = stem
    model.maxpool = nn.Identity()  # retain resolution in the 52-subcarrier axis
    model.fc = nn.Linear(model.fc.in_features, len(LABELS))
    return model


def recording_scores(torch, model, loader, groups, n_records, device):
    model.eval()
    logits_all = []
    with torch.inference_mode():
        for x, _ in loader:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                scores = model(x.to(device, non_blocking=True))
            logits_all.append(scores.float().cpu())
    logits = torch.cat(logits_all).numpy()
    # One vote per recording; windows never inflate the reported sample count.
    sums = np.zeros((n_records, len(LABELS)), np.float64)
    np.add.at(sums, groups, logits)
    counts = np.bincount(groups, minlength=n_records)
    if not np.all(counts):
        raise RuntimeError("A recording had no windows")
    means = sums / counts[:, None]
    return means.argmax(axis=1), means


def make_loader(torch, Dataset, DataLoader, x, y, batch, shuffle=False, augment=False):
    class Windows(Dataset):
        def __len__(self):
            return len(y)

        def __getitem__(self, i):
            a = torch.from_numpy(x[i].copy())
            if augment:
                a = a * random.uniform(0.95, 1.05) + torch.randn_like(a) * 0.012
                a = torch.roll(a, random.randint(-4, 4), dims=-1)
            return a, int(y[i])

    return DataLoader(Windows(), batch_size=batch, shuffle=shuffle,
                      num_workers=0, pin_memory=torch.cuda.is_available())


def require_cuda(torch, cpu):
    if cpu:
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable in WSL. Run nvidia-smi, check WSL GPU support, or pass --cpu for a slow smoke run.")
    device = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__} | CUDA {torch.version.cuda}")
    if torch.cuda.get_device_capability(0)[0] >= 12 and int(torch.version.cuda.split(".")[0]) < 13:
        major, minor = map(int, torch.version.cuda.split(".")[:2])
        if (major, minor) < (12, 8):
            raise SystemExit("RTX 5080 needs a PyTorch CUDA 12.8+ build. Run ./setup_wsl.sh.")
    torch.randn(2, 2, device=device).square().sum().item()  # fail early on driver mismatch
    return device


def seed_everything(torch, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True


def train(args):
    torch, nn, Dataset, DataLoader, weights_enum, resnet18, _, _, f1_score = ml_modules()
    if args.length < 32 or args.stride < 1 or args.epochs < 1 or args.batch < 1:
        raise ValueError("length >=32, stride >=1, epochs >=1, batch >=1 required")
    device = require_cuda(torch, args.cpu)
    seed_everything(torch, args.seed)
    root = args.data.resolve()
    records = discover(root)
    inspect_data(records, verify_all=True)
    parts = split_records(records, args.split_seed)
    manifest = split_manifest(parts, root, args.split_seed)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "run.json").exists() or (out / "best.pt").exists():
        raise FileExistsError(f"Run directory already contains a model: {out}; choose another --out")
    print(f"Split {manifest['split_id']}: " + ", ".join(f"{k}={len(v)} recordings" for k, v in parts.items()))
    (out / "split.json").write_text(json.dumps(manifest, indent=2))
    xtr, ytr, gtr = load_windows(parts["train"], args.length, args.stride)
    xva, yva, gva = load_windows(parts["val"], args.length, args.stride)
    print(f"Windows: train={len(ytr)}, val={len(yva)}; test is not loaded during training")
    train_loader = make_loader(torch, Dataset, DataLoader, xtr, ytr, args.batch, shuffle=True, augment=True)
    train_eval_loader = make_loader(torch, Dataset, DataLoader, xtr, ytr, args.batch)
    val_loader = make_loader(torch, Dataset, DataLoader, xva, yva, args.batch)
    model = make_model(nn, resnet18, weights_enum, args.pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    truth = np.array([LABELS.index(r.label) for r in parts["val"]])
    history = []
    best = (-1.0, -1.0, float("-inf"))
    wait = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        correct = seen = 0
        loss_total = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(xb)
                loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            seen += len(yb)
            correct += (logits.argmax(1) == yb).sum().item()
            loss_total += float(loss.item()) * len(yb)
        scheduler.step()
        pred, scores = recording_scores(torch, model, val_loader, gva, len(truth), device)
        acc = float(np.mean(pred == truth))
        macro_f1 = float(f1_score(truth, pred, labels=range(len(LABELS)), average="macro", zero_division=0))
        # Tie-break with mean log probability of the correct class, then earlier epoch.
        logp = scores - np.logaddexp.reduce(scores, axis=1, keepdims=True)
        true_logp = float(logp[np.arange(len(truth)), truth].mean())
        row = {"epoch": epoch, "train_window_accuracy": correct / seen,
               "train_window_loss": loss_total / seen, "val_recording_accuracy": acc,
               "val_recording_macro_f1": macro_f1, "val_mean_true_log_probability": true_logp}
        history.append(row)
        current = (acc, macro_f1, true_logp)
        if current > best:
            best = current
            wait = 0
            torch.save({"state_dict": model.state_dict(), "labels": LABELS,
                        "length": args.length, "stride": args.stride,
                        "split_id": manifest["split_id"], "epoch": epoch}, out / "best.pt")
            best_row = row.copy()
        else:
            wait += 1
        print(f"{epoch:03d} train-win {row['train_window_accuracy']:.3f} | val-rec {acc:.3f} | macro-F1 {macro_f1:.3f} | best {best[0]:.3f}", flush=True)
        if wait >= args.patience:
            print(f"Early stopping after {wait} epochs without validation improvement")
            break
    (out / "history.json").write_text(json.dumps(history, indent=2))
    best_ckpt = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(best_ckpt["state_dict"])
    train_pred, _ = recording_scores(torch, model, train_eval_loader, gtr, len(parts["train"]), device)
    train_truth = np.array([LABELS.index(r.label) for r in parts["train"]])
    train_recording_acc = float(np.mean(train_pred == train_truth))
    summary = {"out": str(out), "split_id": manifest["split_id"], "data_root": str(root),
               "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
               "best_validation": best_row, "train_recording_accuracy_at_best_epoch": train_recording_acc,
               "n_train_recordings": len(parts["train"]),
               "n_val_recordings": len(parts["val"]), "n_test_recordings": len(parts["test"])}
    (out / "run.json").write_text(json.dumps(summary, indent=2))
    print(f"At selected epoch: train recording accuracy {train_recording_acc:.4f}, validation recording accuracy {best_row['val_recording_accuracy']:.4f}")
    print(f"Best validation: {best_row}; checkpoint: {out / 'best.pt'}")
    print("Test untouched. Use select, then finalize once.")


def choose_best_run(run_dirs):
    runs = []
    for d in run_dirs:
        f = Path(d).resolve() / "run.json"
        info = json.loads(f.read_text())
        if not (f.parent / "best.pt").is_file() or not (f.parent / "split.json").is_file():
            raise FileNotFoundError(f"Incomplete run: {f.parent}")
        runs.append(info)
    if not runs:
        raise ValueError("No completed runs supplied")
    ids = {(r["split_id"], r["data_root"]) for r in runs}
    if len(ids) != 1:
        raise ValueError("All compared runs must use the same data root and fixed split")
    def rank(r):
        m = r["best_validation"]
        return (m["val_recording_accuracy"], m["val_recording_macro_f1"],
                m["val_mean_true_log_probability"], -m["epoch"])
    return sorted(runs, key=lambda r: (rank(r), r["out"]), reverse=True)


def select(args):
    ranked = choose_best_run(args.runs)
    for n, r in enumerate(ranked, 1):
        m = r["best_validation"]
        print(f"{n}. {r['out']}: validation accuracy {m['val_recording_accuracy']:.4f}, F1 {m['val_recording_macro_f1']:.4f}, epoch {m['epoch']}")
    selection = {"selected_run": ranked[0]["out"], "split_id": ranked[0]["split_id"],
                 "method": "rank by validation recording accuracy, then macro F1, then true-class log probability; no test use",
                 "candidates": [r["out"] for r in ranked]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.write_text(json.dumps(selection, indent=2))
    print(f"Selection saved: {args.out}")


def results(args):
    run_dir = args.run.resolve()
    info = json.loads((run_dir / "run.json").read_text())
    best = info["best_validation"]
    print(f"Run: {run_dir}")
    print(f"Best epoch: {best['epoch']} | split: {info['split_id']}")
    print(f"Train recording accuracy:      {info['train_recording_accuracy_at_best_epoch']:.2%} ({info['n_train_recordings']} recordings)")
    print(f"Validation recording accuracy: {best['val_recording_accuracy']:.2%} ({info['n_val_recordings']} recordings)")
    print(f"Validation macro F1:           {best['val_recording_macro_f1']:.3f}")
    final = run_dir / "final_test.json"
    if not final.exists():
        print("Final test has not been run. Select this model by validation, then run finalize.")
        return
    test = json.loads(final.read_text())
    print(f"Held-out test accuracy:        {test['accuracy']:.2%} ({test['n_test_recordings']} recordings)")
    print("Per-class test precision / recall / F1 / support:")
    for label in LABELS:
        row = test["report"][label]
        print(f"  {label:9s} {row['precision']:.3f} / {row['recall']:.3f} / {row['f1-score']:.3f} / {int(row['support'])}")
    print("Confusion matrix (rows=true, columns=pred):")
    print("  labels:", ", ".join(LABELS))
    for row in test["confusion_matrix"]:
        print(" ", row)


def finalize(args):
    torch, nn, Dataset, DataLoader, weights_enum, resnet18, report, confusion, _ = ml_modules()
    selection = json.loads(args.selection.read_text())
    run_dir = Path(selection["selected_run"])
    result_file = run_dir / "final_test.json"
    if result_file.exists():
        raise FileExistsError(f"Final test already recorded: {result_file}")
    info = json.loads((run_dir / "run.json").read_text())
    manifest = json.loads((run_dir / "split.json").read_text())
    if selection["split_id"] != info["split_id"] or manifest["split_id"] != info["split_id"]:
        raise ValueError("Split ID mismatch")
    if choose_best_run(selection["candidates"])[0]["out"] != str(run_dir):
        raise ValueError("Selection no longer agrees with validation ranking")
    root = Path(manifest["data_root"])
    indexed = {r.key(): r for r in discover(root)}
    test_names = manifest["splits"]["test"]
    test_records = [indexed[k] for k in test_names]
    if len(set(test_names)) != len(test_names):
        raise ValueError("Duplicate test recording in manifest")
    ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    device = require_cuda(torch, args.cpu)
    x, y, groups = load_windows(test_records, ckpt["length"], ckpt["stride"])
    loader = make_loader(torch, Dataset, DataLoader, x, y, args.batch)
    model = make_model(nn, resnet18, weights_enum).to(device)
    model.load_state_dict(ckpt["state_dict"])
    pred, scores = recording_scores(torch, model, loader, groups, len(test_records), device)
    truth = np.array([LABELS.index(r.label) for r in test_records])
    cm = confusion(truth, pred, labels=range(len(LABELS)))
    result = {"split_id": info["split_id"], "selected_run": str(run_dir),
              "n_test_recordings": len(test_records), "accuracy": float(np.mean(truth == pred)),
              "report": report(truth, pred, labels=range(len(LABELS)), target_names=LABELS, output_dict=True, zero_division=0),
              "confusion_matrix": cm.tolist(), "labels": LABELS,
              "predictions": [{"file": r.key(), "true": r.label, "predicted": LABELS[int(p)]}
                              for r, p in zip(test_records, pred)]}
    result_file.write_text(json.dumps(result, indent=2))
    print(f"TEST: {result['accuracy']:.4%} over {len(test_records)} independent recordings")
    print(report(truth, pred, labels=range(len(LABELS)), target_names=LABELS, zero_division=0))
    print("Confusion matrix (rows=true, columns=pred), label order:", LABELS)
    print(cm)
    print("Saved:", result_file)


def predict(args):
    torch, nn, Dataset, DataLoader, weights_enum, resnet18, _, _, _ = ml_modules()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    device = require_cuda(torch, args.cpu)
    model = make_model(nn, resnet18, weights_enum).to(device)
    model.load_state_dict(ckpt["state_dict"])
    x = get_windows(read_matrix(args.csv), ckpt["length"], ckpt["stride"])
    loader = make_loader(torch, Dataset, DataLoader, x, np.zeros(len(x), np.int64), args.batch)
    _, scores = recording_scores(torch, model, loader, np.zeros(len(x), np.int64), 1, device)
    p = np.exp(scores[0] - np.logaddexp.reduce(scores[0]))
    for i in np.argsort(-p):
        print(f"{LABELS[i]:9s} {p[i]:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("download", help="Download dataset only if a complete local copy is absent")
    p.add_argument("--data", type=Path, default=Path("data/csi-har"))
    p = commands.add_parser("inspect", help="Inspect amplitude files and validate their shape")
    p.add_argument("data", nargs="?", type=Path, default=Path("data/csi-har"))
    p.add_argument("--all", action="store_true", help="Read every CSV")
    p = commands.add_parser("train", help="Train one validation-selected run; do not touch test")
    p.add_argument("data", nargs="?", type=Path, default=Path("data/csi-har"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split-seed", type=int, default=42, help="Keep fixed across all candidate runs")
    p.add_argument("--seed", type=int, default=42, help="Training seed")
    p.add_argument("--epochs", type=int, default=70)
    p.add_argument("--patience", type=int, default=18)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--weight-decay", type=float, default=0.0001)
    p.add_argument("--length", type=int, default=256)
    p.add_argument("--stride", type=int, default=128)
    p.add_argument("--pretrained", action="store_true", help="Download optional ImageNet weights")
    p.add_argument("--cpu", action="store_true")
    p = commands.add_parser("select", help="Choose a run strictly by validation metrics")
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=Path("selection.json"))
    p = commands.add_parser("results", help="Show training, validation, and (if available) final test metrics")
    p.add_argument("run", type=Path)
    p = commands.add_parser("finalize", help="Evaluate selected model on test once")
    p.add_argument("selection", type=Path)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--cpu", action="store_true")
    p = commands.add_parser("predict", help="Classify a new amplitude recording")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("csv", type=Path)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.command == "download":
        ensure_dataset(args.data)
    elif args.command == "inspect":
        # Inspect also accepts a single supplied example CSV directory.
        try:
            records = discover(args.data)
        except ValueError as exc:
            if "No amplitude files" not in str(exc) and "does not exist" not in str(exc):
                raise
            records = discover(ensure_dataset(args.data))
        inspect_data(records, args.all)
    else:
        if args.command == "train":
            args.data = ensure_dataset(args.data)
        {"train": train, "select": select, "results": results, "finalize": finalize, "predict": predict}[args.command](args)


if __name__ == "__main__":
    main()
