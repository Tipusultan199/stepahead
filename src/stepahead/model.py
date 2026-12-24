"""StepNet: one small causal network for any set of EMG + motion modules, optionally with EEG (teacher only)."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .data import EMG_SLICE, IMU_SLICE, N_WEAR

STRIDE = 2  # one output every two input frames: 50 decisions per second


class CausalConv(nn.Conv1d):
    """Convolution over the past only. With stride 2, output j has seen input frames up to 2 j + 1 and none later."""

    def __init__(self, inputs: int, outputs: int, kernel: int, dilation: int = 1, stride: int = 1, groups: int = 1):
        super().__init__(inputs, outputs, kernel, stride=stride, dilation=dilation, groups=groups, bias=False)
        self.left = (kernel - 1) * dilation - (stride - 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(F.pad(x, (self.left, 0)))


class Residual(nn.Module):
    """Depthwise dilated convolution over time, then mixing across channels."""

    def __init__(self, width: int, dilation: int, dropout: float, kernel: int = 5):
        super().__init__()
        self.net = nn.Sequential(
            CausalConv(width, width, kernel, dilation, groups=width), nn.BatchNorm1d(width),
            nn.Conv1d(width, width, 1, bias=False), nn.BatchNorm1d(width), nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(width, width, 1, bias=False), nn.BatchNorm1d(width),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x + self.net(x))


class EEGBranch(nn.Module):
    """Learned spatial filters, then slow potentials and short-time power side by side."""

    def __init__(self, electrodes: int, width: int, spatial: int = 24):
        super().__init__()
        self.spatial = nn.Sequential(nn.Conv1d(electrodes, spatial, 1, bias=False), nn.BatchNorm1d(spatial))
        self.temporal = CausalConv(spatial, spatial, 32, groups=spatial)
        self.out = nn.Sequential(nn.Conv1d(2 * spatial, width, 1, bias=False), nn.BatchNorm1d(width), nn.GELU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.spatial(x)
        z = self.temporal(x)
        power = F.avg_pool1d(F.pad(z**2, (24, 0)), 25, 1)
        return self.out(torch.cat([z, torch.log(power + 1e-3)], dim=1)[:, :, STRIDE - 1 :: STRIDE])


class StepNet(nn.Module):
    def __init__(self, modules: tuple[int, ...], signals: tuple[str, ...] = ("imu", "emg"), n_classes: int = 4,
                 width: int = 48, dropout: float = 0.2, dilations: tuple[int, ...] = (1, 2, 4, 8),
                 electrodes: int = 59):
        super().__init__()
        self.modules_used = tuple(modules)
        self.width = width
        self.signals = tuple(signals)
        keep = torch.zeros(N_WEAR)
        if "imu" in signals:
            keep[IMU_SLICE] = 1
        if "emg" in signals:
            keep[EMG_SLICE] = 1
        self.register_buffer("feature_mask", keep[None, None, :, None])
        self.wearables = "imu" in signals or "emg" in signals
        fused = 0
        if self.wearables:
            self.encoder = nn.Sequential(
                CausalConv(N_WEAR, width, 5), nn.BatchNorm1d(width), nn.GELU(),
                CausalConv(width, width, 4, stride=STRIDE), nn.BatchNorm1d(width), nn.GELU(),
            )
            self.muscle = nn.Embedding(4, width)
            nn.init.normal_(self.muscle.weight, std=0.1)
            self.register_buffer("muscle_id", torch.tensor([m % 4 for m in modules]))
            self.register_buffer("is_left", torch.tensor([m < 4 for m in modules]))
            fused += 2 * width
        if "eeg" in signals:
            self.eeg = EEGBranch(electrodes, width)
            fused += width
        self.fuse = nn.Sequential(nn.Conv1d(fused, 2 * width, 1, bias=False), nn.BatchNorm1d(2 * width), nn.GELU())
        self.body = nn.Sequential(*[Residual(2 * width, d, dropout) for d in dilations])
        self.head = nn.Conv1d(2 * width, n_classes, 1)

    def forward(self, wear: torch.Tensor, eeg: torch.Tensor | None = None, on: torch.Tensor | None = None) -> torch.Tensor:
        """wear: batch x modules x features x frames; on: batch x modules, 0 for a missing module. -> batch x classes x outputs"""
        parts = []
        if self.wearables:
            b, m, f, t = wear.shape
            z = self.encoder((wear * self.feature_mask).reshape(b * m, f, t)).reshape(b, m, -1, t // STRIDE)
            z = z + self.muscle(self.muscle_id)[None, :, :, None]
            weight = torch.ones(b, m, device=z.device, dtype=z.dtype) if on is None else on.to(z.dtype)
            for side in (self.is_left, ~self.is_left):  # average the modules of each leg
                w = weight * side.to(z.dtype)
                parts.append((z * w[:, :, None, None]).sum(1) / w.sum(1).clamp(min=1.0)[:, None, None])
        if "eeg" in self.signals:
            parts.append(self.eeg(eeg))
        return self.head(self.body(self.fuse(torch.cat(parts, dim=1))))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def load_model(path) -> tuple[StepNet, list[str]]:
    """The saved network and the people it was tested on (it never saw them in training)."""
    d = torch.load(path, map_location="cpu", weights_only=True)
    net = StepNet(tuple(d["modules"]), tuple(d["signals"]), d["outputs"], d["width"])
    net.load_state_dict(d["state"])
    return net.eval(), list(d["test_people"])
