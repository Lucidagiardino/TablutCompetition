"""
This file defines the neural network architecture
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    """One residual block: two 3×3 convs with a skip connection."""
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return F.relu(x + residual)


class TablutNet(nn.Module):
    """
    AlphaZero-style network for Tablut.

    Input:  flat float[B, 405]  (5 planes × 9×9 board)
    Output:
      policy_logits  float[B, 2592]  — un-normalised; apply softmax for probabilities
      value          float[B, 1]     — in [-1, +1], positive = good for current player
    """

    def __init__(self, num_res_blocks: int = 5, channels: int = 128):
        super().__init__()

        # ── Input stem ─────────────────────────────────────────────────────
        self.stem = nn.Sequential(
            nn.Conv2d(5, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        # ── Residual tower ─────────────────────────────────────────────────
        self.res_blocks = nn.Sequential(
            *[ResBlock(channels) for _ in range(num_res_blocks)]
        )

        # ── Policy head ────────────────────────────────────────────────────
        # 1×1 conv compresses channels → 2 feature maps, then FC → 2592 actions
        self.policy_conv = nn.Conv2d(channels, 2, kernel_size=1, bias=False)
        self.policy_bn   = nn.BatchNorm2d(2)
        self.policy_fc   = nn.Linear(2 * 9 * 9, 2592)

        # ── Value head ─────────────────────────────────────────────────────
        # 1×1 conv → flatten → two FC layers → tanh scalar
        self.value_conv  = nn.Conv2d(channels, 1, kernel_size=1, bias=False)
        self.value_bn    = nn.BatchNorm2d(1)
        self.value_fc1   = nn.Linear(9 * 9, 64)
        self.value_fc2   = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor):
        # Accept flat [B, 405] or already-shaped [B, 5, 9, 9]
        if x.dim() == 2:
            x = x.view(-1, 5, 9, 9)

        x = self.stem(x)
        x = self.res_blocks(x)

        # Policy
        p = F.relu(self.policy_bn(self.policy_conv(x)))
        p = p.flatten(1)
        policy_logits = self.policy_fc(p)

        # Value
        v = F.relu(self.value_bn(self.value_conv(x)))
        v = v.flatten(1)
        v = F.relu(self.value_fc1(v))
        value = torch.tanh(self.value_fc2(v))

        return policy_logits, value
