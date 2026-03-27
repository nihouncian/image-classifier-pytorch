import torch.nn as nn


class CNN(nn.Module):
    def __init__(self, num_classes=10, num_filters=None, dropout=0.5):
        super().__init__()
        if num_filters is None:
            num_filters = [32, 64, 128]

        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, num_filters[0], kernel_size=3, padding=1),
            nn.BatchNorm2d(num_filters[0]),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_filters[0], num_filters[0], kernel_size=3, padding=1),
            nn.BatchNorm2d(num_filters[0]),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 2
            nn.Conv2d(num_filters[0], num_filters[1], kernel_size=3, padding=1),
            nn.BatchNorm2d(num_filters[1]),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_filters[1], num_filters[1], kernel_size=3, padding=1),
            nn.BatchNorm2d(num_filters[1]),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 3
            nn.Conv2d(num_filters[1], num_filters[2], kernel_size=3, padding=1),
            nn.BatchNorm2d(num_filters[2]),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_filters[2], num_filters[2], kernel_size=3, padding=1),
            nn.BatchNorm2d(num_filters[2]),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(num_filters[2] * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
