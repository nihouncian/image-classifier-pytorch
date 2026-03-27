import os

# Paths
DATA_DIR = "data"
CHECKPOINT_DIR = "checkpoints"
OUTPUT_DIR = "outputs"
DB_PATH = "experiments.db"

# Dataset
DATASET = "CIFAR10"
NUM_CLASSES = 10
IMAGE_SIZE = 32

# Training
BATCH_SIZE = 64
EPOCHS = 20
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

# Model
NUM_FILTERS = [32, 64, 128]
DROPOUT = 0.5

# Device
DEVICE = "cuda" if __import__("torch").cuda.is_available() else "cpu"

# Create directories if they don't exist
for d in [DATA_DIR, CHECKPOINT_DIR, OUTPUT_DIR]:
    os.makedirs(d, exist_ok=True)
