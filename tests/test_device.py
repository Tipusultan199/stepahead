"""The device version must give the same answers as the network that was evaluated."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from stepahead.data import load_person
from stepahead.demo import pack_weights
from stepahead.deploy import StreamingStep, multiply_adds, onnx_step, raw_motion, run_offline, run_steps, write_onnx
from stepahead.model import StepNet


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(0)
    net = StepNet((0, 4), ("imu",), 13, 16)
    for m in net.modules():  # training would have moved these away from 0 and 1
        if isinstance(m, torch.nn.BatchNorm1d):
            m.running_mean.normal_(0, 0.2)
            m.running_var.uniform_(0.5, 1.5)
    return net.eval()


@pytest.fixture(scope="module")
def person(cache):
    return load_person(Path(cache) / "sub-st03.npz")  # both legs, so the mirrored right side is tested too


def _torch_step(step):
    def call(x, worn, state):
        with torch.no_grad():
            return [v.numpy() for v in step(torch.from_numpy(x), torch.from_numpy(worn), torch.from_numpy(state))]
    return call


def test_step_by_step_equals_all_at_once(net, person):
    step, motion = StreamingStep(net), raw_motion(person, net.modules_used)[:3000]
    got, _ = run_steps(_torch_step(step), motion, step.state_size)
    assert np.abs(got - run_offline(net, person, 3000)).max() < 2e-4


def test_onnx_file_equals_the_network(net, person, tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    step, motion = StreamingStep(net).eval(), raw_motion(person, net.modules_used)[:2000]
    write_onnx(step, tmp_path / "net.onnx")
    got, _ = run_steps(onnx_step(tmp_path / "net.onnx"), motion, step.state_size)
    assert np.abs(got - run_offline(net, person, 2000)).max() < 1e-3


def test_only_motion_networks_can_be_exported():
    with pytest.raises(ValueError, match="motion"):
        StreamingStep(StepNet((0, 4), ("imu", "emg"), width=8))


def test_weights_fill_the_javascript_network_exactly(net):
    step, w = StreamingStep(net), net.width
    d = 2 * w
    expected = w * 8 * 5 + w + w * w * 4 + w + 2 * w + d * d + d + 4 * (d * 5 + d + 2 * (d * d + d)) + 13 * d + 13
    assert len(pack_weights(step)) == expected
    assert multiply_adds(step) > 0


def test_javascript_network_equals_the_network(net, person, tmp_path):
    """Runs the network code of the demo page in Node.js (skipped where Node.js is not installed; GitHub has it)."""
    if shutil.which("node") is None:
        pytest.skip("Node.js is not installed")
    from stepahead.constants import GYR_SCALE, MIRROR_SIGN
    from stepahead.demo import _b64

    page = Path(__file__).resolve().parents[1].joinpath("src/stepahead/demo.html").read_text(encoding="utf-8")
    code = page[page.index("const bytes ="): page.index("// ------------------------------------------------------------------------------------------------ one clip")]
    step = StreamingStep(net)
    with torch.no_grad():
        for p in step.parameters():
            p.copy_(p.half().float())
        step.muscle.copy_(step.muscle.half().float())
    motion = raw_motion(person, net.modules_used)[:600]
    expected, _ = run_steps(_torch_step(step), motion, step.state_size)
    spec = {"sensors": 2, "width": net.width, "outputs": 13, "dilations": step.dilations, "gyrScale": GYR_SCALE,
            "sign": [[1] * 6, [int(v) for v in MIRROR_SIGN]], "weights": _b64(pack_weights(step))}
    script = tmp_path / "net.js"
    script.write_text(f"{code}\nconst net = new StepNet({json.dumps(spec)}), x = {json.dumps(motion.reshape(-1, 24).tolist())};\n"
                      "console.log(JSON.stringify(x.map(v => Array.from(net.step(v, [1, 1])))));\n", encoding="utf-8")
    got = np.array(json.loads(subprocess.run(["node", str(script)], capture_output=True, text=True, check=True).stdout))
    assert np.abs(got - expected).max() < 1e-3


def test_demo_page_loads_nothing_from_the_internet():
    page = Path(__file__).resolve().parents[1].joinpath("src/stepahead/demo.html").read_text(encoding="utf-8")
    assert not re.findall(r"(?:src|href)=[\"']?https?://", page)
    assert "fetch(" not in page and "@import" not in page and "innerHTML" not in page
