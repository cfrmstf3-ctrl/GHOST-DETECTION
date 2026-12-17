"""GhostMotionNet: gated two-stream SlowFast network for concealment detection.

Written from scratch for Ghost Detection from published ideas only; it contains no
third-party project code or weights apart from torchvision's MobileNetV3 (BSD-3):
  - slow/fast pathways with lateral connections: Feichtenhofer et al., "SlowFast
    Networks for Video Recognition", ICCV 2019
  - optical-flow branch that gates the RGB branch: Cheng et al., "RWF-2000", ICPR 2020
  - depthwise-separable convolutions: Howard et al., "MobileNets", 2017

Input : rgb  (B, 3, 64, S, S), ImageNet-normalised
        flow (B, 2, 64, S, S), see data.compute_flow
Output: (B,) logit; sigmoid(logit) = probability of concealment
"""
from __future__ import annotations

import torch
import torch.nn as nn

FRAMES = 64
SLOW_FRAMES = 4
SIZE = 128


class SepConv3d(nn.Module):
    """Spatial depthwise -> temporal depthwise -> pointwise, residual when shapes allow."""

    def __init__(self, cin: int, cout: int, spatial_stride: int = 1, act: bool = True) -> None:
        super().__init__()
        s = spatial_stride
        self.body = nn.Sequential(
            nn.Conv3d(cin, cin, (1, 3, 3), (1, s, s), (0, 1, 1), groups=cin, bias=False),
            nn.Conv3d(cin, cin, (3, 1, 1), 1, (1, 0, 0), groups=cin, bias=False),
            nn.BatchNorm3d(cin),
            nn.ReLU(inplace=True),
            nn.Conv3d(cin, cout, 1, bias=False),
            nn.BatchNorm3d(cout),
        )
        self.act = nn.ReLU(inplace=True) if act else nn.Identity()
        self.residual = cin == cout and s == 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.body(x)
        return self.act(x + y if self.residual else y)


class FastStream(nn.Module):
    """64-frame stream. Returns features at 1/4, 1/8 and 1/16 resolution, time kept."""

    def __init__(self, cin: int, widths=(16, 32, 64)) -> None:
        super().__init__()
        a, b, c = widths
        self.stem = nn.Sequential(
            nn.Conv3d(cin, a, (3, 5, 5), (1, 2, 2), (1, 2, 2), bias=False),
            nn.BatchNorm3d(a),
            nn.ReLU(inplace=True),
        )
        self.stage1 = nn.Sequential(SepConv3d(a, a, 2), SepConv3d(a, a))
        self.stage2 = nn.Sequential(SepConv3d(a, b, 2), SepConv3d(b, b))
        # Last activation is applied by the gate: ReLU for RGB, sigmoid for flow.
        self.stage3 = nn.Sequential(SepConv3d(b, c, 2), SepConv3d(c, c, act=False))

    def forward(self, x: torch.Tensor):
        s1 = self.stage1(self.stem(x))
        s2 = self.stage2(s1)
        return s1, s2, self.stage3(s2)


class Lateral(nn.Module):
    """Fast -> slow connection: time-strided conv, zero-initialised so that training
    starts from the intact pretrained slow pathway."""

    def __init__(self, cin: int, cout: int) -> None:
        super().__init__()
        step = FRAMES // SLOW_FRAMES
        self.conv = nn.Conv3d(cin, cout, (step, 1, 1), (step, 1, 1))
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class GhostMotionNet(nn.Module):
    def __init__(self, pretrained: bool = True, dropout: float = 0.4) -> None:
        super().__init__()
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        feats = mobilenet_v3_small(weights=weights).features
        # Split where the resolution is 1/4, 1/8, 1/16, then the 1/32 tail.
        self.slow1, self.slow2 = feats[:2], feats[2:4]
        self.slow3, self.slow4 = feats[4:9], feats[9:]
        self.fast_rgb = FastStream(3)
        self.fast_flow = FastStream(2)
        self.lat1, self.lat2, self.lat3 = Lateral(16, 16), Lateral(32, 24), Lateral(64, 48)
        self.gate_pool = nn.MaxPool3d((8, 1, 1))  # 64 -> 8 steps, strongest gated response
        self.fast_merge = nn.Sequential(SepConv3d(64, 128, 2), SepConv3d(128, 128), nn.MaxPool3d((2, 1, 1)))
        self.slow_proj = nn.Sequential(nn.Conv3d(576, 128, 1, bias=False), nn.BatchNorm3d(128), nn.ReLU(inplace=True))
        self.merge = nn.Sequential(SepConv3d(256, 256), SepConv3d(256, 256))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(512, 128), nn.ReLU(inplace=True),
                                  nn.Dropout(dropout), nn.Linear(128, 1))

    @staticmethod
    def _add_lateral(x: torch.Tensor, lateral: torch.Tensor) -> torch.Tensor:
        # lateral (B, C, T, H, W) -> (B*T, C, H, W), the layout of the 2D slow pathway
        return x + lateral.transpose(1, 2).flatten(0, 1)

    def forward(self, rgb: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        r1, r2, r3 = self.fast_rgb(rgb)
        _, _, f3 = self.fast_flow(flow)
        gated = torch.relu(r3) * torch.sigmoid(f3)

        step = FRAMES // SLOW_FRAMES
        slow = rgb[:, :, step // 2::step].transpose(1, 2).flatten(0, 1)
        slow = self._add_lateral(self.slow1(slow), self.lat1(r1))
        slow = self._add_lateral(self.slow2(slow), self.lat2(r2))
        slow = self._add_lateral(self.slow3(slow), self.lat3(gated))
        slow = self.slow4(slow)
        slow = slow.unflatten(0, (-1, SLOW_FRAMES)).transpose(1, 2)

        fast = self.fast_merge(self.gate_pool(gated))
        x = self.merge(torch.cat([self.slow_proj(slow), fast], dim=1))
        pooled = torch.cat([x.mean((2, 3, 4)), x.amax((2, 3, 4))], dim=1)
        return self.head(pooled).squeeze(1)
