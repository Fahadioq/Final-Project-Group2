# Muhannad Alhamoudi: individual project (Modeling)

- `Individual-Final-Project-Report/`: the individual report (PDF, and the Word original).
- `Code/`: copies of the files I wrote for the group project. They run from the group's `Code/`
  folder, which also holds the data and analysis code they import; see `Code/README.md` at the top of the repo
  for the run order.

| File | What it does |
|---|---|
| `Code/data/memmap_dataset.py` | Reads the stored 256x256 views as memory maps and joins each split file with the index |
| `Code/data/gpu_aug.py` | GPU augmentation: random 224 crop, flip, JPEG at quality 65-95 on real and fake images alike |
| `Code/data/standin.py` | Synthetic store with the same file layout, used by the tests |
| `Code/models/backbones.py` | Pretrained ResNet-50 and ConvNeXt-T from timm |
| `Code/models/heads.py` | Two-head detector (binary + attribution) and its loss |
| `Code/models/runs.py` | AUROC, the dev threshold, prediction, run directories and checkpoints |
| `Code/train.py` | Training loop with AdamW, warm-up and cosine schedule, early stopping on dev AUROC |
| `Code/evaluate.py` | Scores every test set; JPEG robustness (`--jpeg`) and format flip (`--jpeg-fakes`) |
| `Code/inference.py` | `load(run_dir).predict(image)`, used by the Streamlit app |
| `Code/configs/train_base.yaml` | Training settings shared by every run |
| `Code/scripts/run_experiments.sh` | Runs every experiment in order on the shared GPU |
| `Code/tests/` | 31 unit tests for the files above |
