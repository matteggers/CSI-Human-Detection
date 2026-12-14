#!/usr/bin/env python3
"""CSI-HAR experiments. Run in your existing venv: python csi_experiments.py

Default: 14 runs (2 models x 7 conditions), 70 epochs maximum per run.
--seeds 42 43 44 repeats with 3 training seeds (42 runs total).
--plan-only checks the data and splits without importing PyTorch.
--report-only rebuilds reports from completed runs.
Outputs go to runs/experiments_v1; existing runs/base is never changed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import statistics
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from html import escape
from pathlib import Path

import numpy as np

VERSION = 1
CANONICAL_LABELS = ('bend', 'fall', 'liedown', 'run', 'sitdown', 'standup', 'walk')
FILE_RE = re.compile(r'^user_(\d+)_sample_(\d+)_([a-z]+)_A\.csv$', re.I)


@dataclass(frozen=True)
class Recording:
    path: Path
    user: int
    trial: int
    label: str

    @property
    def key(self):
        return f'user_{self.user}_sample_{self.trial}_{self.label}_A.csv'


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def read_matrix(path):
    x = np.loadtxt(path, delimiter=',', dtype=np.float32, ndmin=2)
    if x.shape[1] == 52:
        x = x.T
    elif x.shape[0] != 52:
        raise ValueError(f'{path}: expected 52 amplitude columns or rows, got {x.shape}')
    if x.shape[1] < 32 or not np.isfinite(x).all():
        raise ValueError(f'{path}: too short or contains nonfinite numbers')
    return np.ascontiguousarray(x)


def discover(root):
    if not root.is_dir():
        raise ValueError(f'Dataset folder missing: {root}. Use your existing downloaded data/csi-har.')
    found = {}
    for p in sorted(root.rglob('*')):
        if not p.is_file():
            continue
        m = FILE_RE.fullmatch(p.name)
        if not m:
            continue
        user, trial, label = m.groups()
        r = Recording(p.resolve(), int(user), int(trial), label.lower())
        if r.label not in CANONICAL_LABELS:
            raise ValueError(f'Unrecognized activity: {p}')
        if r.key in found:
            raise ValueError(f'Duplicate recording identifier: {r.key}; use one dataset copy')
        found[r.key] = r
    records = sorted(found.values(), key=lambda r: r.key)
    if not records:
        raise ValueError(f'No user_*_sample_*_*_A.csv files in {root}')
    labels = [label for label in CANONICAL_LABELS if any(r.label == label for r in records)]
    users = sorted({r.user for r in records})
    counts = Counter((r.user, r.label) for r in records)
    expected = {(u, label) for u in users for label in labels}
    if len(users) != 3 or len(labels) < 2 or set(counts) != expected or any(counts[k] != 20 for k in expected):
        raise ValueError(f'This protocol needs 3 people, >=2 activities, and 20 trials per person/activity. Found {dict(counts)}')
    return records, labels, users


def inspect_and_fingerprint(records, root):
    arrays, entries, hashes = {}, [], {}
    for r in records:
        x = read_matrix(r.path)
        digest = hashlib.sha256(x.tobytes()).hexdigest()
        if digest in hashes:
            raise ValueError(f'Identical amplitude recordings found: {r.key} and {hashes[digest]}. Resolve duplicates before evaluating.')
        hashes[digest] = r.key
        arrays[r.key] = x
        entries.append({'id': r.key, 'file': str(r.path.relative_to(root)),
                        'shape': list(x.shape), 'numeric_sha256': digest})
    fingerprint = hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()
    return arrays, entries, fingerprint


def make_conditions(records, split_seed):
    groups = defaultdict(list)
    for r in records:
        groups[(r.user, r.label)].append(r.key)
    # Match the earlier script's per-stratum shuffling for baseline70.
    rng = random.Random(split_seed)
    for key in sorted(groups):
        groups[key].sort()
        rng.shuffle(groups[key])
    all_keys = {r.key for r in records}
    conditions = []

    def add(name, kind, train, val, test, held_out_user=None):
        sets = list(map(set, (train, val, test)))
        if any(len(s) != len(v) for s, v in zip(sets, (train, val, test))):
            raise AssertionError('Duplicate recording in partition')
        if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
            raise AssertionError('Recording overlap between partitions')
        conditions.append({'name': name, 'kind': kind,
                           'train': sorted(train), 'val': sorted(val), 'test': sorted(test),
                           'unused': sorted(all_keys - set(train) - set(val) - set(test)),
                           'held_out_user': held_out_user})

    def flatten(start, stop):
        return [item for key in sorted(groups) for item in groups[key][start:stop]]

    add('baseline70', 'baseline', flatten(0, 14), flatten(14, 17), flatten(17, 20))
    # The same 6 test + 3 validation recordings per stratum for all learning-curve points.
    # Extra training examples are added to nested subsets; unused examples remain unused.
    for n, name in ((4, 'curve20'), (8, 'curve40'), (11, 'curve55')):
        add(name, 'learning_curve', flatten(0, n), flatten(11, 14), flatten(14, 20))
    for held_out in sorted({r.user for r in records}):
        train, val, test = [], [], []
        for (user, label), keys in sorted(groups.items()):
            if user == held_out:
                test.extend(keys)
            else:
                train.extend(keys[:17])
                val.extend(keys[17:])
        add(f'person{held_out}', 'unseen_person', train, val, test, held_out)
    return conditions


def check_conditions(conditions, records):
    indexed = {r.key: r for r in records}
    curves = [c for c in conditions if c['kind'] == 'learning_curve']
    assert all(c['test'] == curves[0]['test'] and c['val'] == curves[0]['val'] for c in curves)
    assert set(curves[0]['train']) < set(curves[1]['train']) < set(curves[2]['train'])
    for c in conditions:
        if c['kind'] == 'unseen_person':
            held = c['held_out_user']
            assert all(indexed[k].user == held for k in c['test'])
            assert all(indexed[k].user != held for k in c['train'] + c['val'])


def windows(x, length, stride):
    t = x.shape[1]
    if t < length:
        x = np.pad(x, ((0, 0), (0, length - t)), mode='edge')
        t = length
    starts = list(range(0, t - length + 1, stride))
    if starts[-1] != t - length:
        starts.append(t - length)
    result = []
    for start in starts:
        chunk = x[:, start:start + length].copy()
        chunk -= chunk.mean(axis=1, keepdims=True)
        chunk /= np.maximum(chunk.std(axis=1, keepdims=True), 1e-5)
        result.append(chunk[None])
    return np.stack(result).astype(np.float32)


def prepare_split(ids, indexed, cache, labels):
    x, y, groups = [], [], []
    for i, key in enumerate(ids):
        a = cache[key]
        x.append(a)
        y.extend([labels.index(indexed[key].label)] * len(a))
        groups.extend([i] * len(a))
    return np.concatenate(x), np.asarray(y, dtype=np.int64), np.asarray(groups, dtype=np.int64)


def make_model(name, n_classes):
    import torch.nn as nn
    if name == 'cnn':
        layers, channels = [], 1
        for width in (16, 32, 64):
            layers.extend([nn.Conv2d(channels, width, 3, padding=1, bias=False),
                           nn.BatchNorm2d(width), nn.ReLU(inplace=True), nn.MaxPool2d(2)])
            channels = width
        return nn.Sequential(*layers, nn.AdaptiveAvgPool2d((3, 8)), nn.Flatten(),
                             nn.Linear(64 * 3 * 8, 64), nn.ReLU(inplace=True),
                             nn.Dropout(0.3), nn.Linear(64, n_classes))
    if name == 'resnet18':
        from torchvision.models import resnet18
        model = resnet18(weights=None)
        model.conv1 = nn.Conv2d(1, 64, 7, stride=(1, 2), padding=3, bias=False)
        model.maxpool = nn.Identity()
        model.fc = nn.Linear(model.fc.in_features, n_classes)
        return model
    raise ValueError(name)


def make_loader(x, y, batch, shuffle=False):
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    return DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
                      batch_size=batch, shuffle=shuffle, num_workers=0,
                      pin_memory=torch.cuda.is_available())


def evaluate(model, loader, groups, truth, device, n_classes):
    import torch
    from sklearn.metrics import f1_score
    logits = []
    model.eval()
    with torch.inference_mode():
        for x, _ in loader:
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                out = model(x.to(device, non_blocking=True))
            logits.append(out.float().cpu().numpy())
    scores = np.concatenate(logits)
    mean = np.zeros((len(truth), n_classes), np.float64)
    np.add.at(mean, groups, scores)
    mean /= np.bincount(groups, minlength=len(truth))[:, None]
    pred = mean.argmax(1)
    logp = mean - np.logaddexp.reduce(mean, axis=1, keepdims=True)
    return {'accuracy': float((pred == truth).mean()),
            'macro_f1': float(f1_score(truth, pred, labels=range(n_classes), average='macro', zero_division=0)),
            'nll': float(-logp[np.arange(len(truth)), truth].mean()),
            'predictions': pred.tolist(), 'probabilities': np.exp(logp).tolist()}


def seed_all(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # Fixed seeds help reproduction; exact bitwise GPU reproducibility is not claimed.
        torch.backends.cudnn.benchmark = True


def train_one(args, condition, architecture, seed, indexed, cache, labels, device):
    import torch
    from sklearn.metrics import classification_report, confusion_matrix
    run_dir = args.out / condition['name'] / architecture / f'seed{seed}'
    run_dir.mkdir(parents=True, exist_ok=True)
    result_file = run_dir / 'metrics.json'
    if result_file.exists():
        print(f'Reusing completed {condition["name"]}/{architecture}/seed{seed}', flush=True)
        return json.loads(result_file.read_text())
    seed_all(seed)
    started = time.perf_counter()
    loaders, groups, truth = {}, {}, {}
    # Test window arrays and labels are assembled only after selecting the checkpoint.
    for part in ('train', 'val'):
        x, y, g = prepare_split(condition[part], indexed, cache, labels)
        loaders[part] = make_loader(x, y, args.batch)
        groups[part] = g
        truth[part] = np.array([labels.index(indexed[k].label) for k in condition[part]])
        if part == 'train':
            train_loader = make_loader(x, y, args.batch, shuffle=True)
    model = make_model(architecture, len(labels)).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
    print(f'\n{condition["name"]} | {architecture} | seed {seed} | {parameters:,} parameters | '
          f'{len(truth["train"])} train / {len(truth["val"])} val / {len(condition["test"])} test', flush=True)
    best, bad_epochs, history, best_epoch = (-1., -1., float('-inf')), 0, [], None
    checkpoint = run_dir / 'best.pt'
    for epoch in range(1, args.epochs + 1):
        epoch_started = time.perf_counter()
        model.train()
        total_loss = correct = seen = 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            # Same mild augmentation family for both architectures.
            gains = torch.empty((len(x), 1, 1, 1), device=device).uniform_(0.95, 1.05)
            x = x * gains + torch.randn_like(x) * 0.012
            x = torch.roll(x, shifts=random.randint(-4, 4), dims=-1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                logits = model(x)
                loss = criterion(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss')
            loss.backward()
            optimizer.step()
            seen += len(y)
            correct += int((logits.argmax(1) == y).sum())
            total_loss += loss.item() * len(y)
        scheduler.step()
        val = evaluate(model, loaders['val'], groups['val'], truth['val'], device, len(labels))
        rank = (val['accuracy'], val['macro_f1'], -val['nll'])
        if rank > best:
            best, bad_epochs, best_epoch = rank, 0, epoch
            torch.save({'state_dict': model.state_dict(), 'model': architecture,
                        'labels': labels, 'length': args.length, 'stride': args.stride,
                        'epoch': epoch, 'seed': seed, 'condition': condition['name']}, checkpoint)
        else:
            bad_epochs += 1
        row = {'epoch': epoch, 'train_window_accuracy': correct / seen,
               'train_window_loss': total_loss / seen, 'val_accuracy': val['accuracy'],
               'val_macro_f1': val['macro_f1'], 'val_nll': val['nll'],
               'epoch_seconds': time.perf_counter() - epoch_started}
        history.append(row)
        write_json(run_dir / 'history.json', history)
        print(f'  {epoch:03d} train-win {correct/seen:.3f} val-rec {val["accuracy"]:.3f} '
              f'best {best[0]:.3f} | {row["epoch_seconds"]:.1f}s', flush=True)
        if bad_epochs >= args.patience:
            break
    ckpt = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(ckpt['state_dict'])
    evaluated = {}
    for part in ('train', 'val', 'test'):
        if part == 'test':
            x, y, groups[part] = prepare_split(condition[part], indexed, cache, labels)
            loaders[part] = make_loader(x, y, args.batch)
            truth[part] = np.array([labels.index(indexed[k].label) for k in condition[part]])
        evaluated[part] = evaluate(model, loaders[part], groups[part], truth[part], device, len(labels))
    test = evaluated['test']
    cm = confusion_matrix(truth['test'], test['predictions'], labels=range(len(labels)))
    result = {'condition': condition['name'], 'kind': condition['kind'], 'model': architecture,
              'seed': seed, 'held_out_user': condition['held_out_user'], 'labels': labels,
              'parameters': parameters, 'train_records': len(condition['train']),
              'val_records': len(condition['val']), 'test_records': len(condition['test']),
              'unused_records': len(condition['unused']), 'best_epoch': best_epoch,
              'epochs_run': len(history), 'train_accuracy': evaluated['train']['accuracy'],
              'val_accuracy': evaluated['val']['accuracy'], 'test_accuracy': test['accuracy'],
              'test_macro_f1': test['macro_f1'], 'seconds': time.perf_counter() - started,
              'confusion_matrix': cm.tolist(),
              'classification_report': classification_report(truth['test'], test['predictions'],
                    labels=range(len(labels)), target_names=labels, output_dict=True, zero_division=0),
              'predictions': [{'recording': key, 'true': indexed[key].label,
                               'predicted': labels[p], 'probabilities': probs}
                              for key, p, probs in zip(condition['test'], test['predictions'], test['probabilities'])]}
    write_json(result_file, result)
    print(f'  RESULT: test {test["accuracy"]:.2%}, F1 {test["macro_f1"]:.3f}; {result["seconds"]/60:.1f} min', flush=True)
    del model, optimizer, loaders, train_loader
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return result


def export_reports(out):
    plan = json.loads((out / 'experiment_plan.json').read_text())
    results = []
    for c in plan['conditions']:
        for model in plan['models']:
            for seed in plan['seeds']:
                path = out / c['name'] / model / f'seed{seed}' / 'metrics.json'
                if path.exists():
                    results.append(json.loads(path.read_text()))
    if not results:
        return
    fields = ['condition', 'kind', 'model', 'seed', 'held_out_user', 'parameters',
              'train_records', 'val_records', 'test_records', 'unused_records', 'best_epoch',
              'epochs_run', 'train_accuracy', 'val_accuracy', 'test_accuracy', 'test_macro_f1', 'seconds']
    with (out / 'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(results)
    grouped = defaultdict(list)
    for r in results:
        grouped[(r['condition'], r['model'])].append(r)
    aggregate = []
    for (condition, model), rows in grouped.items():
        values = [r['test_accuracy'] for r in rows]
        aggregate.append({'condition': condition, 'model': model, 'completed_seeds': len(rows),
                          'train_records': rows[0]['train_records'], 'test_records': rows[0]['test_records'],
                          'mean_test_accuracy': statistics.mean(values),
                          'sd_across_training_seeds': statistics.stdev(values) if len(values) > 1 else None,
                          'mean_test_macro_f1': statistics.mean(r['test_macro_f1'] for r in rows)})
    with (out / 'aggregate.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(aggregate[0]))
        writer.writeheader()
        writer.writerows(aggregate)
    expected = len(plan['conditions']) * len(plan['models']) * len(plan['seeds'])
    lines = ['# CSI-HAR experiment results', '', f'Completed {len(results)}/{expected} planned runs.', '',
             '| Condition | Model | Train | Test | Runs | Test accuracy, mean | SD across training seeds | Macro F1, mean |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in aggregate:
        sd = 'not estimated' if r['sd_across_training_seeds'] is None else f'{100*r["sd_across_training_seeds"]:.2f} pp'
        lines.append(f'| {r["condition"]} | {r["model"]} | {r["train_records"]} | {r["test_records"]} | '
                     f'{r["completed_seeds"]} | {r["mean_test_accuracy"]:.2%} | {sd} | {r["mean_test_macro_f1"]:.4f} |')
    lines += ['', '## Training-data trend', '']
    for model in plan['models']:
        curve = sorted([r for r in aggregate if r['model'] == model and r['condition'].startswith('curve')], key=lambda r: r['train_records'])
        if len(curve) == 3:
            delta = 100 * (curve[-1]['mean_test_accuracy'] - curve[0]['mean_test_accuracy'])
            monotone = all(a['mean_test_accuracy'] <= b['mean_test_accuracy'] for a, b in zip(curve, curve[1:]))
            lines.append(f'- {model}: {curve[0]["train_records"]} to {curve[-1]["train_records"]} training recordings: '
                         f'{delta:+.2f} percentage points; intermediate points are {"nondecreasing" if monotone else "not monotonic"}. '
                         'This is a measured trend for this fixed split and training recipe, not proof of a universal effect.')
    lines += ['', '## Generalization to a held-out person', '']
    for model in plan['models']:
        per_seed = []
        for seed in plan['seeds']:
            folds = [r for r in results if r['model'] == model and r['seed'] == seed and r['kind'] == 'unseen_person']
            if len(folds) == 3:
                acc = sum(sum(p['true'] == p['predicted'] for p in r['predictions']) for r in folds) / sum(r['test_records'] for r in folds)
                per_seed.append(acc)
        if per_seed:
            lines.append(f'- {model}: pooled accuracy across all three held-out people = {statistics.mean(per_seed):.2%} '
                         f'(mean over {len(per_seed)} complete training-seed repeats). Inspect individual person rows for variation.')
    lines += ['', '## Interpretation and limits', '',
              '- baseline70 uses a 70/15/15 recording split. Both architectures are newly trained; their scores need not reproduce the earlier run exactly.',
              '- curve20/curve40/curve55 share exactly the same 30% test set and 15% validation set. Training subsets are nested; unused recordings are excluded.',
              '- baseline70 has a different test set from the curve conditions. Do not attribute a score difference between those two protocols only to training-data size.',
              '- Each person condition holds out that person completely. Validation comes only from the two training subjects.',
              '- All runs use the same optimization settings. Equal epochs allow more optimizer updates with larger training sets; this is a practical learning-curve comparison, not a fixed-compute experiment.',
              '- Training seeds vary initialization and augmentation; they do not vary recording partitions. Their SD measures training variability, not a confidence interval over new people.',
              '- Scores are at recording level. Overlapping windows are correlated and do not increase the number of independent subjects.',
              '- These are exploratory follow-up experiments: you have already inspected an earlier test result from this dataset. Freeze this plan and report every condition, without choosing favorable test results.',
              '- Neither a monotonic improvement nor a superior architecture is guaranteed. No test metric is used for checkpoint selection or to change later conditions.',
              '- The script checks identical numeric recordings and split overlap; it cannot rule out near-duplicates or collection-session artifacts.',
              '- Fixed seeds improve repeatability; CUDA may still produce small nondeterministic differences.', '']
    (out / 'report.md').write_text('\n'.join(lines))
    learning_curve_svg(out / 'learning_curve.svg', aggregate, plan)
    print(f'Report updated: {out / "report.md"} | {len(results)}/{expected} runs complete', flush=True)


def learning_curve_svg(path, aggregate, plan):
    rows = [r for r in aggregate if r['condition'].startswith('curve')]
    if not rows:
        return
    width, height = 780, 480
    left, right, top, bottom = 75, 750, 55, 385
    lo = min(r['train_records'] for r in rows)
    hi = max(r['train_records'] for r in rows)
    def xp(n): return left + (n - lo) / max(hi - lo, 1) * (right - left)
    def yp(v): return bottom - v * (bottom - top)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="Arial,sans-serif" font-size="13" fill="#25344a">',
           '<text x="75" y="27" font-size="19" font-weight="bold">CSI-HAR: fixed-test-set learning curve</text>',
           '<text transform="translate(18 220) rotate(-90)" text-anchor="middle">Test recording accuracy</text>']
    for pct in (0, 20, 40, 60, 80, 100):
        y = yp(pct / 100)
        svg += [f'<line x1="{left}" y1="{y}" x2="{right}" y2="{y}" stroke="#e1e5ec"/>',
                f'<text x="62" y="{y+4}" text-anchor="end">{pct}%</text>']
    for n in sorted({r['train_records'] for r in rows}):
        svg.append(f'<text x="{xp(n)}" y="410" text-anchor="middle">{n}</text>')
    colors = {'cnn': '#007f87', 'resnet18': '#c24734'}
    for idx, model in enumerate(plan['models']):
        values = sorted([r for r in rows if r['model'] == model], key=lambda r: r['train_records'])
        points = ' '.join(f'{xp(r["train_records"]):.1f},{yp(r["mean_test_accuracy"]):.1f}' for r in values)
        color = colors[model]
        svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3"/>')
        for r in values:
            x, y = xp(r['train_records']), yp(r['mean_test_accuracy'])
            svg.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{color}"/>')
            sd = r['sd_across_training_seeds']
            if sd is not None:
                svg.append(f'<line x1="{x}" x2="{x}" y1="{yp(min(1,r["mean_test_accuracy"]+sd))}" y2="{yp(max(0,r["mean_test_accuracy"]-sd))}" stroke="{color}" stroke-width="2"/>')
        svg.append(f'<text x="{left+idx*175}" y="452" fill="{color}">{escape(model)}</text>')
    svg += ['<text x="400" y="433" text-anchor="middle">Number of training recordings</text>',
            '<text x="420" y="452">Error bars, if present: SD across training seeds</text>', '</g></svg>']
    path.write_text('\n'.join(svg))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, default=Path('data/csi-har'))
    p.add_argument('--out', type=Path, default=Path('runs/experiments_v1'))
    p.add_argument('--models', nargs='+', choices=['cnn', 'resnet18'], default=['cnn', 'resnet18'])
    p.add_argument('--seeds', nargs='+', type=int, default=[42])
    p.add_argument('--split-seed', type=int, default=42)
    p.add_argument('--epochs', type=int, default=70)
    p.add_argument('--patience', type=int, default=18)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--length', type=int, default=256)
    p.add_argument('--stride', type=int, default=128)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--cpu', action='store_true', help='Only for slow debugging')
    p.add_argument('--plan-only', action='store_true')
    p.add_argument('--report-only', action='store_true')
    args = p.parse_args()
    args.out = args.out.expanduser().resolve()
    args.data = args.data.expanduser().resolve()
    if args.report_only:
        export_reports(args.out)
        return
    if min(args.epochs, args.patience, args.batch, args.stride) < 1 or args.length < 32 or args.lr <= 0 or args.weight_decay < 0:
        p.error('Invalid training settings')
    if len(set(args.models)) != len(args.models) or len(set(args.seeds)) != len(args.seeds):
        p.error('Models and seeds must not repeat')
    records, labels, users = discover(args.data)
    arrays, inventory, fingerprint = inspect_and_fingerprint(records, args.data)
    conditions = make_conditions(records, args.split_seed)
    check_conditions(conditions, records)
    args.out.mkdir(parents=True, exist_ok=True)
    plan = {'version': VERSION, 'data_root': str(args.data), 'data_fingerprint': fingerprint,
            'labels': labels, 'users': users, 'inventory': inventory, 'conditions': conditions,
            'models': args.models, 'seeds': args.seeds, 'split_seed': args.split_seed,
            'settings': {k: getattr(args, k) for k in ('epochs', 'patience', 'batch', 'length', 'stride', 'lr', 'weight_decay')}}
    plan_file = args.out / 'experiment_plan.json'
    if plan_file.exists():
        if json.loads(plan_file.read_text()) != plan:
            raise SystemExit('Data or experiment settings differ from the saved plan. Use a new --out directory.')
    else:
        write_json(plan_file, plan)
    print(f'{len(records)} recordings | classes: {", ".join(labels)} | users: {users}')
    print('Condition       train   val   test  unused')
    for c in conditions:
        print(f'{c["name"]:14s} {len(c["train"]):5d} {len(c["val"]):5d} {len(c["test"]):5d} {len(c["unused"]):6d}')
    n_runs = len(conditions) * len(args.models) * len(args.seeds)
    print(f'{n_runs} planned model fits. Existing completed fits are reused. Outputs: {args.out}', flush=True)
    if args.plan_only:
        return
    try:
        import torch
        import sklearn
    except ImportError as exc:
        raise SystemExit(f'Activate the existing project .venv first: {exc}') from exc
    if not args.cpu and not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable. Use the working project .venv and check nvidia-smi.')
    device = torch.device('cpu' if args.cpu else 'cuda')
    if device.type == 'cuda':
        print(f'GPU: {torch.cuda.get_device_name(0)} | torch {torch.__version__} | CUDA {torch.version.cuda}')
        torch.randn(2, 2, device=device).sum().item()
    write_json(args.out / 'environment.json', {'torch': torch.__version__, 'numpy': np.__version__,
        'sklearn': sklearn.__version__, 'device': str(device),
        'gpu': torch.cuda.get_device_name(0) if device.type == 'cuda' else None})
    # Stateless per-window normalization; no statistics fitted across recordings.
    cache = {key: windows(x, args.length, args.stride) for key, x in arrays.items()}
    del arrays
    indexed = {r.key: r for r in records}
    started = time.perf_counter()
    for condition in conditions:
        for architecture in args.models:
            for seed in args.seeds:
                train_one(args, condition, architecture, seed, indexed, cache, labels, device)
                export_reports(args.out)
    print(f'\nFinished in {(time.perf_counter()-started)/60:.1f} min. Read {args.out / "report.md"}')
    print('For discussion, share summary.csv and report.md. Report all planned conditions.')


if __name__ == '__main__':
    main()
