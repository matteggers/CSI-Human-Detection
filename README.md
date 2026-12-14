# Human activity recognition from Wi-Fi CSI

Can a model recognize movement from changes in a Wi-Fi signal, and does it still work when the person changes? This project compares a compact convolutional network with a modified ResNet-18 on **channel state information (CSI) amplitude** recordings. Each model assigns one activity to a complete recording.

The compact CNN reached **95.68% mean accuracy** on new trials from familiar participants. When each participant was held out in turn, its mean accuracy ranged from **65.56% to 81.11%**. The distinction matters for any application that must recognize people’s movements without first collecting training examples from them.

[Results](#results) · [Signal processing](#signal-processing) · [Models and training](#models-and-training) · [Quick start](#quick-start) · [Repository](#repository)

## Results

The experiment used **360 recordings** from the [CSI-HAR dataset](https://www.kaggle.com/datasets/sayakghorai34/csi-har-dataset). Three participants each performed 20 trials of six activities — `bend`, `fall`, `run`, `sitdown`, `standup`, and `walk`.

### How well do the models generalize?

Each row reports recording-level test accuracy as **mean ± sample standard deviation** across training seeds 42, 43, and 44. The split seed stayed at 42. Counts are recordings per fit. The standard deviation describes training variability on fixed partitions, not uncertainty across new people.

| Test population | Train / validation / test | CNN | ResNet-18 |
|---|---:|---:|---:|
| New trials from all three participants | 252 / 54 / 54 | 95.68 ± 1.07% | 94.44 ± 3.21% |
| Participant 1 held out | 204 / 36 / 120 | 65.56 ± 4.28% | 71.11 ± 4.81% |
| Participant 2 held out | 204 / 36 / 120 | 78.89 ± 4.19% | 88.89 ± 1.73% |
| Participant 3 held out | 204 / 36 / 120 | 81.11 ± 5.09% | 78.06 ± 0.96% |

The familiar-participant split uses 14 training, 3 validation, and 3 test trials per person and activity. In each held-out-person fold, the other two participants supply 17 training and 3 validation trials per activity. All 120 recordings from the excluded participant go to test.

ResNet-18 scored higher on participants 1 and 2. The smaller CNN scored higher on participant 3 and on the familiar-participant split. With only three participants, these results provide limited evidence about performance in a wider population.

### How much training data helps?

The learning curve uses nested training subsets and keeps the same 54 validation and 108 test recordings throughout. Each entry is mean test accuracy ± sample standard deviation over the same three seeds.

| Training trials per person and activity | Training recordings | CNN | ResNet-18 |
|---|---:|---:|---:|
| 4 of 20 | 72 | 82.41 ± 3.70% | 83.95 ± 2.14% |
| 8 of 20 | 144 | 90.43 ± 3.25% | 95.06 ± 1.93% |
| 11 of 20 | 198 | 94.75 ± 1.07% | 93.83 ± 0.53% |

Both models improved from 72 to 144 examples. Only the CNN improved again at 198. Larger subsets also allow more optimizer updates per epoch. The 252-recording baseline uses different validation and test sets, so it falls outside this curve.

These two tables summarize **42 exploratory fits** from `runs/experiments_3seeds/` (two models × seven conditions × three seeds). The comparison followed an earlier look at the baseline test set. The saved experiment plan, per-fit `summary.csv`, and `aggregate.csv` are local outputs excluded from Git.

### Original ResNet-18 run

The separate [selection manifest](selection.json) lists one candidate, `base`, on split `bcbdd40c5f15894b`. With training seed 42, epoch 48 achieved 100% recording accuracy on both training and validation. The saved `runs/base/final_test.json` reports **51/54 correct (94.44%)** and **0.9452 macro F1** on held-out trials from the same participants.

Each activity had nine test recordings. The three errors were a bend and a sit-down classified as standing up, and a fall classified as sitting down. This single run is separate from the three-seed averages above.

## Signal processing

Overlapping windows share signal samples. Splitting them at random could put nearly identical inputs into training and evaluation. Both workflows assign **whole recordings** to partitions first and keep every window with its source trial.

```mermaid
flowchart LR
    A["Amplitude CSV"] --> B["Recording split"]
    B --> C["Normalized windows"]
    C --> D["CNN or ResNet-18"]
    D --> E["Window logits"]
    E --> F["Mean logits per recording"]
    F --> G["Activity prediction"]
```

1. **Load amplitudes.** Read finite numeric CSVs with 52 subcarrier columns and at least 32 time samples. The loader also accepts transposed matrices. Annotation and phase files are ignored.
2. **Window the signal.** Take 256 frames at a stride of 128. Repeat the final frame to pad short trials. If the stride misses the end, add a final window aligned to the last frame.
3. **Normalize locally.** Within each window, subtract each subcarrier’s temporal mean and divide by its standard deviation, floored at `1e-5`. No normalization statistics cross recording boundaries. Each input has shape `1 × 52 × 256` (channel × subcarriers × time).
4. **Score the recording.** Average the raw class scores (logits) across windows and choose the largest mean. The prediction command applies softmax to those means to display ranked probabilities.

## Models and training

| Model | Parameters for six classes | Architecture |
|---|---:|---|
| Compact CNN | 122,166 | Three 3×3 convolution blocks with 16, 32, and 64 channels, batch normalization, ReLU, and 2×2 max pooling. Adaptive average pooling to 3×8 feeds a 64-unit hidden layer, dropout (0.3), and a linear classifier. |
| ResNet-18 | 11,173,318 | A single-channel 7×7 convolution with stride (1, 2) downsamples time while preserving subcarrier resolution. The initial max pool is removed and the final linear layer predicts the activity classes. |

Both models train from scratch by default. Training windows receive random gain (0.95–1.05), Gaussian noise (standard deviation 0.012), and a circular time shift of up to four frames. Validation and test windows receive no augmentation.

- **Optimization** uses AdamW with learning rate `0.0003`, weight decay `0.0001`, cosine annealing, and cross-entropy with 0.05 label smoothing. CUDA runs use bfloat16 autocasting.
- **Training** uses batches of 64 windows for up to 70 epochs. Early stopping allows 18 epochs without improvement.
- **Checkpoint selection** ranks epochs by validation recording accuracy, then macro F1, then mean true-class log probability. An exact tie keeps the earlier epoch. Test predictions are computed after checkpoint selection.

## Quick start

### Set up Ubuntu under WSL

Run these commands from the repository root in the Linux filesystem. Use Python 3.10+ with `venv` and an NVIDIA GPU visible inside WSL. The installer creates `.venv`, installs PyTorch 2.10.0 and torchvision 0.25.0 from the CUDA 12.8 wheel index, adds NumPy, scikit-learn, and KaggleHub, and runs a GPU smoke test.

```bash
nvidia-smi
bash setup_wsl.sh
source .venv/bin/activate
python train_csi_resnet.py download
python train_csi_resnet.py inspect --all
```

If virtual environment creation fails, run `sudo apt update && sudo apt install -y python3-venv` and retry. KaggleHub may require authentication. The installer checks CUDA even though the Python training commands support `--cpu` for slow debugging.

### Verify the six-class inventory

The default data root is `data/csi-har/`. Download and training reuse a complete local copy. For existing data elsewhere, use `download --data /path/to/data`, then pass that directory as a positional argument to `inspect` and `train`, or with `--data` to the experiment runner.

Check that inspection finds **360 amplitude recordings**, 60 per class. Discovery uses filenames such as `user_3_sample_1_bend_A.csv`. The dataset copy used here contains names with `_lie down_A.csv`. The embedded space prevents both scripts from matching them.

> **Dataset variants**
> Files named with `_liedown_A.csv` instead are recognized. The standalone trainer rejects this extra class during inventory validation, while the comparison runner can include it. To match the reported results, point both scripts at a directory containing only the six listed activities, with 20 trials per activity for each of users 1, 2, and 3.

### Run the model comparison

```bash
python csi_experiments.py --seeds 42 43 44 --out runs/comparison --plan-only
python csi_experiments.py --seeds 42 43 44 --out runs/comparison
python csi_experiments.py --out runs/comparison --report-only
```

The first command checks for identical numeric recordings and overlapping partitions, then saves the inventory, hashes, settings, and splits in `experiment_plan.json`. The second runs all 42 fits and reuses completed fits under the same plan. Omitting `--seeds` uses seed 42 alone (14 fits). Choose a new output directory when changing the plan.

The last command rebuilds `report.md`, `summary.csv`, `aggregate.csv`, and `learning_curve.svg` from saved results. Fixed seeds help repeatability, though CUDA runs can vary slightly.

### Train and evaluate one ResNet-18

Use this independent workflow for a checkpoint you can load with `predict`. The tracked `selection.json` contains absolute paths from the original machine. Create a fresh selection under `runs/` and keep the data and run directories in place through finalization.

```bash
python train_csi_resnet.py train --out runs/demo
python train_csi_resnet.py select runs/demo --out runs/demo-selection.json
python train_csi_resnet.py finalize runs/demo-selection.json
python train_csi_resnet.py results runs/demo
```

Each training run writes `split.json`, `history.json`, `run.json`, and `best.pt`. Optional `--pretrained` downloads ImageNet weights and averages the RGB stem filters into one channel. For a short CPU check, use `train --out runs/smoke --cpu --epochs 1`.

To compare candidates, train each in a fresh directory with the same data root and `--split-seed`. Pass all candidate directories to `select` together before running `finalize` once. Finalization checks the ranking and split ID and refuses to overwrite `final_test.json`. The file includes per-class metrics, individual predictions, and a confusion matrix with true classes in rows and predictions in columns.

### Predict a recording

```bash
python train_csi_resnet.py predict runs/demo/best.pt data/csi-har/CSI-HAR-Dataset/bend/user_1_sample_10_bend_A.csv
```

This example checks the interface with a dataset file. For new input, supply a complete amplitude recording with the same subcarrier format and comparable acquisition conditions. The model always chooses among its six activities. It has no empty-room class, live capture pipeline, or direct decoder for raw ESP32 CSI packets.

## Repository

| Path | Purpose |
|---|---|
| [train_csi_resnet.py](train_csi_resnet.py) | Dataset download, inspection, standalone training, selection, final evaluation, and prediction |
| [csi_experiments.py](csi_experiments.py) | Multi-model experiments, split checks, and report generation |
| [setup_wsl.sh](setup_wsl.sh) | WSL environment setup and CUDA verification |
| [selection.json](selection.json) | Historical single-run selection record |
| [.gitignore](.gitignore) | Excludes local data, environments, runs, archives, and weights |
