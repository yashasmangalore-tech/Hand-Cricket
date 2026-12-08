# model_def.py
# Shared model definition for train_torch.py and detect_torch.py.
import torch.nn as nn

# Classes 0-5 = finger count, 6 = no hand. Set to 6 to ignore the no-hand class.
NUM_CLASSES = 7


def build_model(num_classes=NUM_CLASSES):
    """Same architecture as the Keras version, for 1x64x64 input images."""
    model= nn.Sequential(
        nn.Conv2d(1, 32, kernel_size=3),    # 64x64 -> 62x62
        nn.ReLU(),
        nn.BatchNorm2d(32),
        nn.MaxPool2d(2),                    # -> 31x31

        nn.Conv2d(32, 64, kernel_size=3),   # -> 29x29
        nn.ReLU(),
        nn.BatchNorm2d(64),
        nn.MaxPool2d(2),                    # -> 14x14

        nn.Conv2d(64, 128, kernel_size=3),  # -> 12x12
        nn.ReLU(),
        nn.BatchNorm2d(128),
        nn.MaxPool2d(2),                    # -> 6x6

        nn.Flatten(),
        nn.Linear(128 * 6 * 6, 128),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(128, num_classes),
    )
    return model
