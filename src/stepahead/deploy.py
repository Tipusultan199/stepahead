"""The network as it would run on a device: every 20 ms, two new frames in, one decision out.

``StreamingStep`` does the same arithmetic as ``StepNet`` but keeps what the convolutions need from the past in one state
vector, so nothing is ever computed twice. It takes physical units (g and degrees per second) from the two shin sensors.
``export`` writes it as ONNX, checks it against the original network on a real recording and measures its speed.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval

from .constants import GYR_SCALE, MIRROR_SIGN
from .data import N_WEAR, load_person
from .model import STRIDE, StepNet, count_parameters, load_model

MOVEMENTS = ("none", "walk", "obstacle", "ascent", "descent")


class StreamingStep(nn.Module):
    """motion: 1 x sensors x 6 x 2 (ACC xyz in g, GYR xyz in deg/s; oldest frame first), worn: 1 x sensors, state: 1 x size
    -> movement probabilities, muscle activity (calibration SDs) and the state for the next call."""

    def __init__(self, net: StepNet):
        super().__init__()
        if net.signals != ("imu",):
            raise ValueError("only the motion-only network runs on the device")
        net = net.eval()
        self.modules_used, self.width = net.modules_used, net.width
        self.first = fuse_conv_bn_eval(net.encoder[0], net.encoder[1])
        self.second = fuse_conv_bn_eval(net.encoder[3], net.encoder[4])
        self.fuse = fuse_conv_bn_eval(net.fuse[0], net.fuse[1])
        self.head = net.head
        self.blocks = nn.ModuleList()
        for block in net.body:
            n = block.net
            self.blocks.append(nn.ModuleList([fuse_conv_bn_eval(n[0], n[1]), fuse_conv_bn_eval(n[2], n[3]), fuse_conv_bn_eval(n[6], n[7])]))
        side = net.is_left
        self.register_buffer("muscle", net.muscle(net.muscle_id).detach()[None])  # 1 x sensors x width
        self.register_buffer("leg", torch.stack([side, ~side]).float())  # 2 x sensors
        sign = torch.ones(1, len(side), 6, 1)
        sign[:, ~side] = torch.tensor(MIRROR_SIGN)[:, None]
        scale = torch.tensor([1.0, 1.0, 1.0] + [1 / GYR_SCALE] * 3)[None, None, :, None]
        self.register_buffer("scale", sign * scale)
        m, w = len(self.modules_used), self.width
        self.dilations = [b[0].dilation[0] for b in self.blocks]
        self.parts = [m * N_WEAR * 4, m * w * 2] + [2 * w * 4 * d for d in self.dilations]
        self.state_size = sum(self.parts)

    @staticmethod
    def _conv(layer: nn.Conv1d, x: torch.Tensor) -> torch.Tensor:
        return F.conv1d(x, layer.weight, layer.bias, layer.stride, 0, layer.dilation, layer.groups)

    def forward(self, motion: torch.Tensor, worn: torch.Tensor, state: torch.Tensor):
        m, w = len(self.modules_used), self.width
        past = torch.split(state, self.parts, dim=1)
        x = motion * self.scale
        acc, gyr = x[:, :, 0:3], x[:, :, 3:6]
        norms = torch.cat([(acc**2).sum(2, keepdim=True).sqrt(), (gyr**2).sum(2, keepdim=True).sqrt()], dim=2)
        x = torch.cat([acc, gyr, norms, torch.zeros_like(x[:, :, 0:4])], dim=2).reshape(m, N_WEAR, 2)
        x = torch.cat([past[0].reshape(m, N_WEAR, 4), x], dim=2)
        new = [x[:, :, 2:].reshape(1, -1)]
        z = F.gelu(self._conv(self.first, x))
        z = torch.cat([past[1].reshape(m, w, 2), z], dim=2)
        new.append(z[:, :, 2:].reshape(1, -1))
        z = F.gelu(self._conv(self.second, z)).reshape(1, m, w) + self.muscle
        share = self.leg * worn  # 2 legs x sensors
        z = torch.matmul(share[None], z) / share.sum(1).clamp(min=1.0)[None, :, None]
        z = F.gelu(self._conv(self.fuse, z.reshape(1, 2 * w, 1)))
        for block, d, old in zip(self.blocks, self.dilations, past[2:], strict=True):
            line = torch.cat([old.reshape(1, 2 * w, 4 * d), z], dim=2)
            new.append(line[:, :, 1:].reshape(1, -1))
            z = F.gelu(z + self._conv(block[2], F.gelu(self._conv(block[1], self._conv(block[0], line)))))
        out = self._conv(self.head, z)[:, :, 0]
        return out[:, :5].softmax(1), out[:, 5:], torch.cat(new, dim=1)


def raw_motion(person: dict, modules: tuple[int, ...]) -> np.ndarray:
    """The person's motion signals in g and deg/s as the sensors report them: frames x sensors x 6."""
    acc, gyr = (person[k][:, list(modules)].astype(np.float32).copy() for k in ("acc", "gyr"))
    return np.concatenate([acc, gyr * GYR_SCALE], axis=-1)


@torch.no_grad()
def run_offline(net: StepNet, person: dict, frames: int) -> np.ndarray:
    """Movement probabilities and muscle activity from the original network, given all frames at once: outputs x 13."""
    x = torch.from_numpy(person["wear"][:frames].transpose(1, 2, 0)[None, list(net.modules_used)])
    out = net(x)[0]
    return torch.cat([out[:5].softmax(0), out[5:]]).T.numpy()


def run_steps(step, motion: np.ndarray, state_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Feed a recording two frames at a time through ``step(motion, worn, state)``; also returns seconds per decision."""
    state, out, seconds = np.zeros((1, state_size), np.float32), [], []
    worn = np.ones((1, motion.shape[1]), np.float32)
    for j in range(len(motion) // STRIDE):
        x = motion[STRIDE * j : STRIDE * (j + 1)].transpose(1, 2, 0)[None]
        t = time.perf_counter()
        prob, muscle, state = step(x, worn, state)
        seconds.append(time.perf_counter() - t)
        out.append(np.concatenate([prob[0], muscle[0]]))
    return np.array(out), np.array(seconds)


def multiply_adds(step: StreamingStep) -> int:
    """Multiplications per decision."""
    m = len(step.modules_used)
    total = m * (step.first.weight.numel() * STRIDE + step.second.weight.numel()) + step.fuse.weight.numel() + step.head.weight.numel()
    return total + sum(layer.weight.numel() for b in step.blocks for layer in b)


def write_onnx(step: StreamingStep, path: Path) -> None:
    m = len(step.modules_used)
    args = (torch.zeros(1, m, 6, 2), torch.ones(1, m), torch.zeros(1, step.state_size))
    names = dict(input_names=["motion", "worn", "state"], output_names=["movement", "muscles", "new_state"], opset_version=17)
    try:
        torch.onnx.export(step, args, str(path), dynamo=False, **names)
    except Exception:  # newer PyTorch versions drop the first exporter, older ones lack the second
        torch.onnx.export(step, args, str(path), dynamo=True, external_data=False, **{**names, "opset_version": 18})


def onnx_step(path: Path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    return lambda x, worn, state: session.run(None, {"motion": x, "worn": worn, "state": state})


def export(run: str, cache: str, model: str | None = None, seconds: int = 60) -> dict:
    """Write model.onnx for one trained streaming network, and compare it with the original on a person it never saw."""
    folder = Path(run)
    chosen = Path(model) if model else sorted((folder / "raw" / "stream_shin").glob("f*_s*.pt"))[0]
    net, unseen = load_model(chosen)
    step = StreamingStep(net).eval()
    person = load_person(Path(cache) / f"{unseen[0]}.npz")
    motion = raw_motion(person, net.modules_used)[: seconds * 100]
    expected = run_offline(net, person, len(motion))

    def torch_step(x, worn, state):
        with torch.no_grad():
            return [v.numpy() for v in step(torch.from_numpy(x), torch.from_numpy(worn), torch.from_numpy(state))]

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    got, took = run_steps(torch_step, motion, step.state_size)
    torch.set_num_threads(threads)
    runs, where = {"PyTorch, step by step": (got, took)}, folder / "stepahead.onnx"
    problem = None
    try:
        write_onnx(step, where)
        runs["ONNX Runtime"] = run_steps(onnx_step(where), motion, step.state_size)
    except Exception as error:  # the study must not fail because of a packaging problem; the page says what happened
        problem = f"{type(error).__name__}: {error}"
    d: dict = {
        "model": str(chosen.name), "tested_on": unseen[0], "decisions": len(expected), "parameters": count_parameters(net),
        "multiply_adds_per_decision": multiply_adds(step), "state_bytes": 4 * step.state_size, "onnx_problem": problem,
        "cpu": platform.processor() or platform.machine(),
        "runs": {k: {"largest_difference": float(np.abs(o - expected).max()), "ms_median": float(np.median(t) * 1000),
                     "ms_p99": float(np.quantile(t, 0.99) * 1000)} for k, (o, t) in runs.items()},
    }
    if problem is None:
        d["onnx_bytes"] = where.stat().st_size
    d["readable"] = {
        "Weights": f"{d['parameters']:,}", "Multiply-adds per decision": f"{d['multiply_adds_per_decision']:,}",
        "Memory carried between decisions": f"{d['state_bytes'] / 1024:.1f} kB",
        **({"ONNX file": f"{d['onnx_bytes'] / 1024:.0f} kB"} if problem is None else {"ONNX": f"failed ({problem})"}),
        **{f"{k}, one CPU thread": f"median {v['ms_median']:.3f} ms, 99th percentile {v['ms_p99']:.3f} ms per decision; "
           f"largest difference to the original network {v['largest_difference']:.1e}" for k, v in d["runs"].items()},
    }
    (folder / "export.json").write_text(json.dumps(d, indent=1), encoding="utf-8")
    for k, v in d["readable"].items():
        print(f"  {k}: {v}", flush=True)
    return d
