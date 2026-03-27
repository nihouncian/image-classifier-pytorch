import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

import config
from models import CNN
from utils.dataset import get_loaders
from utils.db import init_db, create_run, log_epoch
from utils.visualize import plot_training_curves


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * inputs.size(0)
        correct += outputs.argmax(1).eq(labels).sum().item()
        total += inputs.size(0)
    return total_loss / total, 100.0 * correct / total


def val_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * inputs.size(0)
            correct += outputs.argmax(1).eq(labels).sum().item()
            total += inputs.size(0)
    return total_loss / total, 100.0 * correct / total


def main():
    device = config.DEVICE
    print(f"Using device: {device}")

    train_loader, val_loader = get_loaders()
    model = CNN(
        num_classes=config.NUM_CLASSES,
        num_filters=config.NUM_FILTERS,
        dropout=config.DROPOUT
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.EPOCHS)

    init_db()
    hyperparams = {
        "epochs": config.EPOCHS,
        "batch_size": config.BATCH_SIZE,
        "lr": config.LEARNING_RATE,
        "weight_decay": config.WEIGHT_DECAY,
        "num_filters": config.NUM_FILTERS,
        "dropout": config.DROPOUT,
    }
    run_id = create_run("run_1", hyperparams)
    print(f"Started run ID: {run_id}")

    best_val_acc = 0.0
    all_metrics = []

    for epoch in range(1, config.EPOCHS + 1):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = val_epoch(model, val_loader, criterion, device)
        scheduler.step()

        log_epoch(run_id, epoch, train_loss, train_acc, val_loss, val_acc)
        all_metrics.append((epoch, train_loss, train_acc, val_loss, val_acc))

        print(f"Epoch {epoch:3d}/{config.EPOCHS} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.1f}% | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.1f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), f"{config.CHECKPOINT_DIR}/best_model.pth")

    print(f"\nBest Val Accuracy: {best_val_acc:.1f}%")
    plot_training_curves(all_metrics, "run_1")


if __name__ == "__main__":
    main()
