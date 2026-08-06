"""
changeunet.py
ChangeUNet: Change Detection with ResNet18 + UNet.

Architecture:
  1) Encoder   - a ResNet18 backbone (optionally ImageNet-pretrained) extracts
                 multi-scale features. The SAME encoder instance is run on the
                 old and the new image ("siamese" - shared weights).
  2) Fusion    - at each scale, the old/new features are fused via
                 concat([f_old, f_new, |f_old - f_new|]) -> 1x1 conv -> BN -> ReLU,
                 reducing back to that level's channel count.
  3) Decoder   - a UNet-style upsampling path with skip connections (from the
                 fused features at each level) reconstructs a full-resolution
                 feature map.
  4) Head      - a 1x1 conv produces a single-channel logit map; sigmoid +
                 threshold at inference time gives a binary change mask
                 (1 = changed, 0 = unchanged).

No trained checkpoint ships with this repo. `build_changeunet(pretrained_encoder=True)`
gives an ImageNet-pretrained ResNet18 encoder with a randomly-initialized (Kaiming)
fusion/decoder/head - meaningful change detection requires training the model on
labelled change-detection data and loading the resulting weights via `load_weights`.

This module is deliberately import-light at call sites: raster_utils.py imports it
lazily (function-local), so torch/torchvision are only required when Area-change
mode is actually used.
"""

from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn as nn
import torchvision


# --------------------------------------------------------------------------- #
#  Encoder
# --------------------------------------------------------------------------- #
class ResNet18Encoder(nn.Module):
    """Taps 5 multi-scale feature levels out of a torchvision ResNet18."""

    FEATURE_CHANNELS = (64, 64, 128, 256, 512)
    FEATURE_STRIDES = (2, 4, 8, 16, 32)

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = torchvision.models.resnet18(weights=weights)

        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)  # 64ch,  /2
        self.maxpool = backbone.maxpool                                        # /2 more (total /4)
        self.layer1 = backbone.layer1  # 64ch,  /4
        self.layer2 = backbone.layer2  # 128ch, /8
        self.layer3 = backbone.layer3  # 256ch, /16
        self.layer4 = backbone.layer4  # 512ch, /32

    def forward(self, x: torch.Tensor):
        f0 = self.stem(x)                  # (B, 64,  H/2,  W/2)
        f1 = self.layer1(self.maxpool(f0))  # (B, 64,  H/4,  W/4)
        f2 = self.layer2(f1)               # (B, 128, H/8,  W/8)
        f3 = self.layer3(f2)               # (B, 256, H/16, W/16)
        f4 = self.layer4(f3)               # (B, 512, H/32, W/32)
        return f0, f1, f2, f3, f4


# --------------------------------------------------------------------------- #
#  Feature fusion
# --------------------------------------------------------------------------- #
class FusionBlock(nn.Module):
    """Fuse old/new features at one scale: concat([fa, fb, |fa-fb|]) -> 1x1 conv."""

    def __init__(self, channels: int):
        super().__init__()
        self.reduce = nn.Sequential(
            nn.Conv2d(channels * 3, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, fa: torch.Tensor, fb: torch.Tensor) -> torch.Tensor:
        diff = torch.abs(fa - fb)
        return self.reduce(torch.cat([fa, fb, diff], dim=1))


# --------------------------------------------------------------------------- #
#  Decoder
# --------------------------------------------------------------------------- #
class DoubleConv(nn.Module):
    """Two 3x3 conv -> BN -> ReLU blocks (standard UNet building block)."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UpBlock(nn.Module):
    """Upsample x2, optionally concat a skip connection, then DoubleConv."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = DoubleConv(in_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        x = self.up(x)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


# --------------------------------------------------------------------------- #
#  Full model
# --------------------------------------------------------------------------- #
def _kaiming_init(module: nn.Module) -> None:
    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)


class ChangeUNet(nn.Module):
    """Siamese ResNet18 encoder + multi-scale feature fusion + UNet decoder."""

    def __init__(self, pretrained_encoder: bool = True):
        super().__init__()
        self.encoder = ResNet18Encoder(pretrained=pretrained_encoder)
        c0, c1, c2, c3, c4 = ResNet18Encoder.FEATURE_CHANNELS

        self.fuse0 = FusionBlock(c0)
        self.fuse1 = FusionBlock(c1)
        self.fuse2 = FusionBlock(c2)
        self.fuse3 = FusionBlock(c3)
        self.fuse4 = FusionBlock(c4)

        self.dec4 = UpBlock(c4, c3, c3)         # H/32 -> H/16, fuse with m3
        self.dec3 = UpBlock(c3, c2, c2)         # H/16 -> H/8,  fuse with m2
        self.dec2 = UpBlock(c2, c1, c1)         # H/8  -> H/4,  fuse with m1
        self.dec1 = UpBlock(c1, c0, c0)         # H/4  -> H/2,  fuse with m0
        self.dec0 = UpBlock(c0, 0, c0 // 2)     # H/2  -> H,    no skip (ResNet's stem has
                                                 # no stride-1 feature to skip-connect here)
        self.head = nn.Conv2d(c0 // 2, 1, kernel_size=1)

        for block in (self.fuse0, self.fuse1, self.fuse2, self.fuse3, self.fuse4,
                      self.dec4, self.dec3, self.dec2, self.dec1, self.dec0, self.head):
            _kaiming_init(block)

    def forward(self, x_old: torch.Tensor, x_new: torch.Tensor) -> torch.Tensor:
        a0, a1, a2, a3, a4 = self.encoder(x_old)
        b0, b1, b2, b3, b4 = self.encoder(x_new)

        m0 = self.fuse0(a0, b0)
        m1 = self.fuse1(a1, b1)
        m2 = self.fuse2(a2, b2)
        m3 = self.fuse3(a3, b3)
        m4 = self.fuse4(a4, b4)

        d4 = self.dec4(m4, m3)
        d3 = self.dec3(d4, m2)
        d2 = self.dec2(d3, m1)
        d1 = self.dec1(d2, m0)
        d0 = self.dec0(d1)

        return self.head(d0)  # (B, 1, H, W) raw logits - no sigmoid here


def build_changeunet(pretrained_encoder: bool = True) -> ChangeUNet:
    """
    Factory for a ChangeUNet model.

    pretrained_encoder=True loads ImageNet weights into the ResNet18 encoder;
    the fusion/decoder/head are always randomly (Kaiming) initialized, since no
    trained change-detection checkpoint ships with this repo. Call load_weights()
    afterwards to restore a trained checkpoint.
    """
    return ChangeUNet(pretrained_encoder=pretrained_encoder)


def load_weights(model: nn.Module, weights_path: str, device: str) -> nn.Module:
    """Load a trained state dict (a plain state_dict, or {"state_dict": ...}) into model."""
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(f"ChangeUNet weights not found: {weights_path}")
    try:
        state = torch.load(weights_path, map_location=device)
    except Exception as e:
        raise RuntimeError(f"Failed to read ChangeUNet weights at {weights_path}: {e}") from e

    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    try:
        model.load_state_dict(state)
    except Exception as e:
        raise RuntimeError(
            f"Checkpoint at {weights_path} is not compatible with the ChangeUNet architecture: {e}"
        ) from e
    return model


# --------------------------------------------------------------------------- #
#  Inference
# --------------------------------------------------------------------------- #
DEFAULT_INPUT_SIZE = 384  # multiple of 32 - exact feature sizes at all 5 encoder taps

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _preprocess(rgb_u8: np.ndarray, size: int, device: str) -> torch.Tensor:
    """(H,W,3) uint8 -> normalized (1,3,size,size) float32 tensor on device."""
    import cv2

    h, w = rgb_u8.shape[:2]
    interp = cv2.INTER_AREA if size < max(h, w) else cv2.INTER_LINEAR
    resized = cv2.resize(rgb_u8, (size, size), interpolation=interp)
    arr = resized.astype("float32") / 255.0
    arr = (arr - np.array(IMAGENET_MEAN, dtype="float32")) / np.array(IMAGENET_STD, dtype="float32")
    tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)
    return tensor.to(device)


def predict_change_mask(
    model: nn.Module,
    old_rgb_u8: np.ndarray,
    new_rgb_u8: np.ndarray,
    device: str = "cpu",
    input_size: int = DEFAULT_INPUT_SIZE,
    mask_threshold: float = 0.5,
) -> np.ndarray:
    """
    Run ChangeUNet on an (old, new) uint8 RGB pair and return a binary change mask.

    Pure-numpy in, pure-numpy out - no torch object escapes this function, so
    callers (raster_utils.py) never need to import torch themselves.

    Returns a (H, W) uint8 array of {0, 1}, with H, W matching old_rgb_u8's shape.
    """
    import cv2

    h, w = old_rgb_u8.shape[:2]
    x_old = _preprocess(old_rgb_u8, input_size, device)
    x_new = _preprocess(new_rgb_u8, input_size, device)

    model.eval()
    with torch.no_grad():
        logit = model(x_old, x_new)                      # (1, 1, size, size)
        prob = torch.sigmoid(logit)[0, 0].cpu().numpy()   # (size, size) float32

    mask_small = (prob >= mask_threshold).astype("uint8")
    mask_full = cv2.resize(mask_small, (w, h), interpolation=cv2.INTER_NEAREST)
    return mask_full


if __name__ == "__main__":
    model = build_changeunet(pretrained_encoder=False)
    dummy = torch.randn(1, 3, DEFAULT_INPUT_SIZE, DEFAULT_INPUT_SIZE)
    out = model(dummy, dummy)
    n_params = sum(p.numel() for p in model.parameters())
    print("output shape:", tuple(out.shape))
    print("params:", f"{n_params:,}")
