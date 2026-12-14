# CSI-HAR ResNet-18 for WSL Ubuntu

This project trains on the seven activities in the [CSI-HAR dataset](https://www.kaggle.com/datasets/sayakghorai34/csi-har-dataset). It downloads the public dataset automatically with KaggleHub unless a complete local copy already exists. It expects amplitude CSVs named like `user_3_sample_1_bend_A.csv`, with 52 numeric amplitude columns. Annotation CSVs are ignored. A recording is one independent example for evaluation, even though training uses several overlapping windows from it.

## 1. Set up inside WSL

Copy/extract this project into the WSL Linux filesystem (for example `~/csi_resnet_project`). In WSL Ubuntu:

```bash
cd ~/csi_resnet_project
bash setup_wsl.sh
source .venv/bin/activate
python train_csi_resnet.py download
python train_csi_resnet.py inspect --all
```

The files go in `data/csi-har/` under the project. Repeating `download` or `train` uses the existing complete set of 420 amplitude recordings. A partial or unexpected set stops with an error instead of silently training. If you already extracted the dataset elsewhere, pass that directory to `train` or `--data` to `download`.

Setup installs a pinned official CUDA 12.8 PyTorch build and KaggleHub. The first install downloads large packages. `nvidia-smi` should show the GPU in WSL before setup. If `python3 -m venv` is missing, run `sudo apt update && sudo apt install -y python3-venv` and retry. Kaggle authentication may be requested if Kaggle changes public access or your network requires it. Optional pretrained ImageNet weights require another download; the default does not use them.

## 2. Train and choose a result

```bash
python train_csi_resnet.py train --out runs/base
python train_csi_resnet.py train --out runs/lr1e4 --lr 0.0001 --seed 43
python train_csi_resnet.py train --out runs/lr5e4 --lr 0.0005 --seed 44
python train_csi_resnet.py select runs/base runs/lr1e4 runs/lr5e4 --out selection.json
python train_csi_resnet.py finalize selection.json
python train_csi_resnet.py results runs/base
```

Each run uses the **same fixed split** (`--split-seed 42`) and has its own training seed. The split is stratified within every subject/activity pair: with 20 trials per pair, 14 train, 3 validation, 3 test. It makes 256-frame windows every 128 frames *after* splitting recordings. The default ResNet-18 input is one amplitude channel shaped `1 × 52 × 256`. It saves `split.json`, `history.json`, `run.json`, and `best.pt` per run. `select` ranks candidates by recording-level validation accuracy, then macro F1, then mean true-class log probability. `finalize` evaluates the selected model once and saves `final_test.json` with per-class metrics, a confusion matrix, and each recording's prediction.

### How to tell whether it works

- Each epoch prints training-window accuracy and **validation-recording accuracy**. The latter is the meaningful selection metric.
- After training, `python train_csi_resnet.py results runs/base` displays training and validation accuracy measured at the same selected epoch on whole recordings. A large gap suggests overfitting.
- Run `select` over the planned candidates, then `finalize selection.json`. The selected run's `results` command now displays **test accuracy over 63 held-out recordings**, precision/recall/F1 for each activity, and the confusion matrix (rows are true classes, columns are predictions). Inspect `runs/<selected>/final_test.json` for every recording's predicted class. A 90% test accuracy means at least 57/63 recordings correct; 95% requires at least 60/63.
- Test accuracy is subject-dependent because recordings from the same people occur in each split. Report that scope alongside the metric.

You can vary `--length`, `--stride`, `--lr`, `--weight-decay`, `--pretrained`, and `--seed` across runs. Keep `--split-seed` fixed. A new `--out` is required for every training run. Use `--pretrained` only if you want to download ImageNet weights. A CPU smoke run can use `--cpu --epochs 1` but will be slow.

## 3. Predict a new recording

```bash
python train_csi_resnet.py predict runs/base/best.pt data/csi-har/path/to/user_3_sample_1_bend_A.csv
```

Use the checkpoint from the selected run. Predictions average window logits across the entire recording. This expects a complete recording with the same 52-subcarrier amplitude format and comparable acquisition conditions. It does not infer directly from a different ESP32 CSI format.

## Reporting

Say **subject-dependent, held-out-recording accuracy**. Report the split counts, the fixed seed, the number of candidate runs, the validation-based selection rule, and the single final test accuracy. The test set contains trials from the same three subjects; it does not establish performance on a new person. Windows from a test recording never appear in train or validation. Do not select a lucky test score across different splits or rerun the test to choose a model.

Dependencies: Python 3.10+, NumPy, scikit-learn, PyTorch, torchvision, KaggleHub. The installer pins PyTorch 2.10.0 / torchvision 0.25.0 CUDA 12.8 and installs the others into `.venv`.
