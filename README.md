# Siamese Network Project - Individual Dataset Scripts

This version separates each dataset into its own training script.

## Files

| File | Purpose |
|---|---|
| `common_siamese.py` | Shared Siamese Network model, contrastive loss, training loop, evaluation, result saving |
| `train_omniglot.py` | Trains and evaluates Siamese Network on Omniglot |
| `train_cifar10.py` | Trains and evaluates Siamese Network on CIFAR-10 |
| `train_lfw_kaggle.py` | Trains and evaluates Siamese Network on the Kaggle LFW dataset |
| `requirements.txt` | Required Python packages |

## Install requirements

```bash
pip install -r requirements.txt
```

## Run Omniglot

```bash
python train_omniglot.py --epochs 5 --batch-size 64
```

## Run CIFAR-10

```bash
python train_cifar10.py --epochs 5 --batch-size 64
```

## Run LFW Kaggle

First extract the Kaggle archive into this structure:

```text
data/
└── lfw-kaggle/
    ├── lfw-deepfunneled/
    ├── matchpairsDevTrain.csv
    ├── matchpairsDevTest.csv
    ├── mismatchpairsDevTrain.csv
    └── mismatchpairsDevTest.csv
```

Then run:

```bash
python train_lfw_kaggle.py --epochs 5 --batch-size 32
```

## Output files

Each script saves its own results:

```text
outputs/omniglot_results.csv
outputs/omniglot_accuracy_plot.png

outputs/cifar10_results.csv
outputs/cifar10_accuracy_plot.png

outputs/lfw_results.csv
outputs/lfw_accuracy_plot.png
```

The script also saves the best model:

```text
outputs/best_omniglot.pt
outputs/best_cifar10.pt
outputs/best_lfw.pt
```
