import torch
from torch import nn
from torchvision.models import (
    mobilenet_v3_small,
    MobileNet_V3_Small_Weights
)


class TransferClassifier(nn.Module):

    def __init__(self, num_classes=10, pretrained=True):
        super().__init__()

        weights = (
            MobileNet_V3_Small_Weights.DEFAULT
            if pretrained else None
        )

        self.model = mobilenet_v3_small(
            weights=weights
        )

        # Freeze pretrained feature extractor
        for param in self.model.features.parameters():
            param.requires_grad = False

        in_features = self.model.classifier[-1].in_features

        self.model.classifier[-1] = nn.Linear(
            in_features,
            num_classes
        )

    def forward(self, x):
        return self.model(x)

    def train(self, mode=True):
        super().train(mode)

        if not any(
            p.requires_grad
            for p in self.model.features.parameters()
        ):
            self.model.features.eval()

        return self

    def unfreeze_backbone(self):

        for param in self.model.features.parameters():
            param.requires_grad = True

    def parameter_stats(self):

        total = sum(
            p.numel() for p in self.parameters()
        )

        trainable = sum(
            p.numel()
            for p in self.parameters()
            if p.requires_grad
        )

        return {
            "total": total,
            "trainable": trainable,
            "frozen": total - trainable
        }