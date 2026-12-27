"""A 3D U-Net sized for a single 16 GB GPU."""

import torch
from torch import nn


def block(inputs: int, outputs: int) -> nn.Sequential:
    layers = []
    for channels in (inputs, outputs):
        # InstanceNorm: with two patches per batch, BatchNorm statistics are too noisy.
        layers += [nn.Conv3d(channels, outputs, 3, padding=1, bias=False),
                   nn.InstanceNorm3d(outputs, affine=True), nn.LeakyReLU(.01, inplace=True)]
    return nn.Sequential(*layers)


class UNet3D(nn.Module):
    def __init__(self, inputs: int = 4, classes: int = 4, widths: tuple[int, ...] = (32, 64, 128, 256)):
        super().__init__()
        self.widths = widths
        self.encoders = nn.ModuleList(block(a, b) for a, b in zip((inputs, *widths[:-1]), widths))
        self.pool = nn.MaxPool3d(2)
        pairs = list(zip(widths[::-1], widths[-2::-1]))  # (256, 128), (128, 64), (64, 32)
        self.ups = nn.ModuleList(nn.ConvTranspose3d(deep, skip, 2, stride=2) for deep, skip in pairs)
        self.decoders = nn.ModuleList(block(2 * skip, skip) for _, skip in pairs)
        self.head = nn.Conv3d(widths[0], classes, 1)

    def forward(self, x):
        # x: (B, 4, S, S, S). Each level halves S and widens the channels.
        skips = []
        for level, encoder in enumerate(self.encoders):
            x = encoder(x if level == 0 else self.pool(x))
            skips.append(x)
        skips.pop()
        for up, decoder in zip(self.ups, self.decoders):
            x = decoder(torch.cat([up(x), skips.pop()], dim=1))
        return self.head(x)  # (B, 4, S, S, S) logits


class DiceCELoss(nn.Module):
    """Cross-entropy plus soft Dice over the three tumour classes.

    Dice handles class imbalance. Cross-entropy gives useful gradients early on, when
    Dice is close to flat. Background is left out of Dice because it would dominate.
    """

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth
        self.ce = nn.CrossEntropyLoss()

    def forward(self, logits, target):
        logits = logits.float()  # Sums over 10^6 voxels overflow in float16.
        probabilities = logits.softmax(1)[:, 1:]
        truth = nn.functional.one_hot(target, logits.shape[1]).movedim(-1, 1)[:, 1:].float()
        # Sum over the batch too, so a patch with no enhancing tumour does not add noise.
        axes = (0, 2, 3, 4)
        overlap = (probabilities * truth).sum(axes)
        total = probabilities.sum(axes) + truth.sum(axes)
        dice = (2 * overlap + self.smooth) / (total + self.smooth)
        return self.ce(logits, target) + 1 - dice.mean()
