import torch
from torch import nn
from config import FRAME_SIZE, FRAME_STACK


class QNetwork(nn.Module):
    def __init__(self, n_actions=2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(FRAME_STACK, 16, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            size = self.features(torch.zeros(1, FRAME_STACK, FRAME_SIZE, FRAME_SIZE)).shape[1]
        self.head = nn.Sequential(nn.Linear(size, 256), nn.ReLU(), nn.Linear(256, n_actions))

    def forward(self, x):
        # Store images as uint8 and normalize only when the network uses them.
        return self.head(self.features(x.float() / 255.0))

class DuelingQNetwork(nn.Module):
    def __init__(self, n_actions=2):
        super().__init__()

        # Shared convolutional feature extractor
        self.features = nn.Sequential(
            nn.Conv2d(FRAME_STACK, 16, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )

        with torch.no_grad():
            size = self.features(
                torch.zeros(1, FRAME_STACK, FRAME_SIZE, FRAME_SIZE)
            ).shape[1]

        # State value stream
        self.value_stream = nn.Sequential(
            nn.Linear(size, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

        # Action advantage stream
        self.advantage_stream = nn.Sequential(
            nn.Linear(size, 128),
            nn.ReLU(),
            nn.Linear(128, n_actions)
        )

    def forward(self, x):
        features = self.features(x.float() / 255.0)

        value = self.value_stream(features)
        advantage = self.advantage_stream(features)

        # Combine value and centred advantages
        q_values = value + (
            advantage - advantage.mean(dim=1, keepdim=True)
        )

        return q_values