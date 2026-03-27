import matplotlib.pyplot as plt
import numpy as np
import os
import config


def plot_training_curves(metrics, run_name, output_dir=config.OUTPUT_DIR):
    epochs = [m[0] for m in metrics]
    train_loss = [m[1] for m in metrics]
    train_acc = [m[2] for m in metrics]
    val_loss = [m[3] for m in metrics]
    val_acc = [m[4] for m in metrics]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(epochs, train_loss, label="Train Loss", marker="o")
    ax1.plot(epochs, val_loss, label="Val Loss", marker="o")
    ax1.set_title("Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True)

    ax2.plot(epochs, train_acc, label="Train Acc", marker="o")
    ax2.plot(epochs, val_acc, label="Val Acc", marker="o")
    ax2.set_title("Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.legend()
    ax2.grid(True)

    fig.suptitle(f"Training Dashboard — {run_name}", fontsize=14)
    plt.tight_layout()
    path = os.path.join(output_dir, f"{run_name}_training.png")
    plt.savefig(path)
    plt.close()
    print(f"Saved training curves to {path}")


def plot_confusion_matrix(cm, class_names, run_name, output_dir=config.OUTPUT_DIR):
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax)

    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")

    ax.set_title(f"Confusion Matrix — {run_name}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    plt.tight_layout()
    path = os.path.join(output_dir, f"{run_name}_confusion.png")
    plt.savefig(path)
    plt.close()
    print(f"Saved confusion matrix to {path}")
