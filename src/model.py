import torch
import torch.nn as nn
from torchvision import models


class ClipClassifier(nn.Module):
    """Frozen ImageNet backbone + trainable linear head.

    A clip is a stack of frames. Each frame is encoded by the backbone, the
    per-frame features are averaged over time (temporal mean pooling), and a
    single linear head produces the clip-level logits. Only the head is trained.
    """

    def __init__(self, name="resnet50", num_classes=2, pretrained=True):
        super().__init__()
        backbone = getattr(models, name)(weights="DEFAULT" if pretrained else None)
        self.feature_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.head = nn.Linear(self.feature_dim, num_classes)

    def forward(self, x):
        b, t, c, h, w = x.shape
        x = x.view(b * t, c, h, w)
        self.backbone.eval()  # keep frozen BatchNorm in inference mode
        with torch.no_grad():
            feats = self.backbone(x)
        feats = feats.view(b, t, -1).mean(dim=1)
        return self.head(feats)
