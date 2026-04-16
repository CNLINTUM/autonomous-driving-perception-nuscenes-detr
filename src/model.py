from __future__ import annotations

import torch
from torch import nn


class MultiModalDrivingClassifier(nn.Module):
    def __init__(
        self,
        state_dim: int,
        num_classes: int = 4,
        image_feature_dim: int = 128,
        state_feature_dim: int = 64,
        fusion_dim: int = 128,
    ) -> None:
        super().__init__()

        self.image_encoder = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, image_feature_dim),
            nn.ReLU(inplace=True),
        )

        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim, state_feature_dim),
            nn.ReLU(inplace=True),
            nn.Linear(state_feature_dim, state_feature_dim),
            nn.ReLU(inplace=True),
        )

        self.classifier = nn.Sequential(
            nn.Linear(image_feature_dim + state_feature_dim, fusion_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(fusion_dim, num_classes),
        )

    def forward(self, image: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        image_features = self.image_encoder(image)
        state_features = self.state_encoder(state)
        fused_features = torch.cat([image_features, state_features], dim=1)
        return self.classifier(fused_features)
