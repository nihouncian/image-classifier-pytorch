import torch
import numpy as np
from sklearn.metrics import confusion_matrix

import config
from models import CNN
from utils.dataset import get_loaders, CIFAR10_CLASSES
from utils.db import get_run_metrics
from utils.visualize import plot_confusion_matrix, plot_training_curves


def evaluate(run_id=1, checkpoint="best_model.pth"):
    device = config.DEVICE
    _, test_loader = get_loaders()

    model = CNN(
        num_classes=config.NUM_CLASSES,
        num_filters=config.NUM_FILTERS,
        dropout=config.DROPOUT
    ).to(device)
    model.load_state_dict(torch.load(f"{config.CHECKPOINT_DIR}/{checkpoint}", map_location=device))
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            preds = model(inputs).argmax(1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    accuracy = 100.0 * (all_preds == all_labels).mean()
    print(f"Test Accuracy: {accuracy:.2f}%")

    cm = confusion_matrix(all_labels, all_preds)
    plot_confusion_matrix(cm, CIFAR10_CLASSES, f"run_{run_id}")

    metrics = get_run_metrics(run_id)
    if metrics:
        plot_training_curves(metrics, f"run_{run_id}")


if __name__ == "__main__":
    evaluate()
