# Image Classifier with PyTorch

A CNN image classifier trained on CIFAR-10 with SQLite experiment tracking and Matplotlib visualization dashboards.

## Tech Stack

- **PyTorch** — model definition and training
- **Torchvision** — dataset loading and transforms
- **SQLite** — experiment tracking (runs, hyperparameters, metrics)
- **Matplotlib** — loss curves, accuracy plots, confusion matrices
- **scikit-learn** — evaluation metrics

## Project Structure

```
image-classifier-pytorch/
├── config.py            # Hyperparameters and paths
├── train.py             # Training loop
├── evaluate.py          # Model evaluation
├── models/
│   └── cnn.py           # CNN architecture
├── utils/
│   ├── dataset.py       # Data loading and transforms
│   ├── db.py            # SQLite experiment tracking
│   └── visualize.py     # Plotting utilities
├── data/                # Downloaded datasets (gitignored)
├── checkpoints/         # Saved model weights (gitignored)
├── outputs/             # Generated plots and reports
└── requirements.md
```

## Quickstart

```bash
# Install dependencies
pip install torch torchvision matplotlib numpy scikit-learn tqdm

# Train the model
python train.py

# Evaluate and generate plots
python evaluate.py
```

## Features

- Configurable CNN with adjustable depth and width
- Automatic experiment logging to SQLite (hyperparams, loss, accuracy per epoch)
- Training dashboard: loss curves, accuracy over epochs
- Evaluation dashboard: confusion matrix, per-class accuracy
