# StepAhead

[![tests](https://github.com/Tipusultan199/stepahead/actions/workflows/ci.yml/badge.svg)](https://github.com/Tipusultan199/stepahead/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Two small motion sensors on the shins can tell which step a stroke patient is taking, before the step is over.**

StepAhead recognizes a walking step, an obstacle, a step up and a step down within fractions of a second after the foot leaves the ground. It works for people it has never seen, without calibration, with 100,000 weights.

![Moving picture of the demo: the movement marked by the researchers, what the network says, the two motion signals and four muscles](docs/demo.gif)

*Eight seconds of the [demo](#try-it) at real speed: a stroke patient the network never saw. The bars show the movement marked by the researchers and, below it, what the network says from the two shin sensors. The lower rows show muscle activity, measured by electrodes (gray) and estimated from motion alone (line). This patient has the median detection rate of all test patients. Over their whole recording there are also 1.8 false alarms per minute.*

## Results

Tested on 58 people the network never saw: 34 patients in the first two weeks after a stroke and 24 healthy adults. This is half a second after the foot leaves the ground; guessing gives 25%.

| Balanced accuracy, 4 movements (95% interval) | Everyone | Stroke patients |
|---|---:|---:|
| **StepAhead, 2 shin motion sensors** | **91.7%** (89.2 to 93.8) | **89.4%** (85.7 to 92.7) |
| The dataset authors' method, re-created, same 2 sensors | 84.7% (81.8 to 87.1) | 82.4% (77.7 to 86.5) |
| StepAhead, 8 motion sensors | 91.9% (89.5 to 93.9) | 89.6% (86.1 to 92.8) |
| StepAhead, 8 muscle sensors only | 72.2% (69.1 to 75.3) | 69.3% (64.6 to 73.7) |
| StepAhead, 59 EEG electrodes only | 35.8% (34.4 to 37.2) | 36.1% (34.3 to 38.0) |

> Everyone in this dataset did the tasks in the same order, and the motion signals hold a small trace of it: from a turn, the task block can be guessed in 40% of cases, where chance is 33%. A model that knew only this would reach about 30%. The trained networks show no clear sign of using it: given turns, they favor the right block 51.5% of the time (49.7 to 53.3), where chance is 50%, against 98.7% for real movements. A small effect on the accuracies cannot be ruled out. See the [shortcut check](docs/results/RESULTS.md#shortcut-check).

![Accuracy over time after foot lift, for motion, muscle and EEG signals](docs/results/figures/time_curve.png)

**Four questions were fixed before the test.** Two answers are yes, two are no.

| Question | Answer |
|---|---|
| Is it better than the dataset authors' method on the same two sensors? | **Yes.** +7.0 points (5.4 to 8.6), better for 53 of 58 people |
| Does learning from muscle signals help the two-sensor network? | **No clear difference.** +0.1 points (−0.2 to +0.4) |
| Does EEG in a teacher network help it? | **No clear difference.** −0.2 points (−0.5 to +0.2) |
| Can two motion sensors estimate the activity of eight leg muscles? | **Yes.** Correlation 0.65, against 0.49 for the average curve of the true movement; better for all 58 people |

**Also worth knowing**

- Two sensors are as good as eight: −0.2 points (−1.1 to +0.7).
- EEG did not help anywhere. With all sensors worn, real EEG was even worse than shuffled EEG: −1.7 points (−2.5 to −1.0).
- When the network may decide as soon as it is 80% sure, it does so 0.19 s after foot lift (median) and is right 87.6% of the time.
- One decision takes 0.09 ms on one CPU core with ONNX Runtime. It makes one every 20 ms.

**Not solved yet**

- *Continuous use.* In whole recordings it detects 98% of obstacles and steps, but it also announces a wrong movement during 10% of them and gives 1.4 false alarms per minute.
- *Some people.* 7 of the 58 are below 80%, and one patient is at 51%.
- *One sensor.* With a single strap it reaches 82%.

All tables, figures and intervals: [docs/results/RESULTS.md](docs/results/RESULTS.md).

## Why this problem

Falls are common after a stroke, and obstacles and stairs are among the harder parts of walking. A powered brace, an exoskeleton or muscle stimulation can help only if it knows early enough which movement is coming. Lab systems recognize movements with many electrodes, a cap and a long setup. That is not something to wear at home.

A useful device has to pass a harder test:

- **a new person**, not the people it was trained on;
- **few, comfortable sensors**;
- **early**, during the movement and not after it;
- **on the device**, in real time.

## How it works

**Record everything, wear almost nothing.** The dataset has 59 EEG electrodes, 8 muscle sensors and 8 motion sensors. The project measures what each of them is worth, and whether a two-sensor network can learn from signals it will never have.

| Question | How it is answered |
|---|---|
| How early can the movement be recognized? | a causal network with a new decision every 20 ms |
| Which sensors are really needed? | the same network with 8 sensor sets, from one motion sensor to everything |
| Does learning from muscle and brain signals help the two-sensor network? | teacher networks and muscle prediction, each with a shuffled-signal control |
| Can motion replace muscle electrodes? | the activity of 8 muscles estimated from 2 motion sensors |
| Does it hold up in continuous use? | whole recordings, with false alarms per minute |
| Could the network be cheating? | tests for clock and session shortcuts, in the data and in the trained networks |

Every decision about the method was made on 12 people. The other 58 are only used for the final test, and the [questions, the main outcome and the statistics](docs/ANALYSIS_PLAN.md) were written down before that test. Details are in [docs/METHODS.md](docs/METHODS.md).

## The same problem in industry

Wearable teams work on the same three difficulties. This project is independent and not affiliated with any of them.

| Difficulty | Example from industry | Here |
|---|---|---|
| Work for a new person without calibration | Meta's wrist EMG interface ([Nature, 2025](https://www.nature.com/articles/s41586-025-09255-w)) | every number is from people the model never saw |
| Learn from a rich sensor, ship a cheap one | Apple's accelerometer models trained with optical heart signals ([2024](https://arxiv.org/abs/2412.11276)) and EMG models trained with hand poses ([ICLR 2026](https://machinelearning.apple.com/research/embridge)) | tested with shuffled controls: it did not improve recognition, but motion sensors can learn to estimate muscle activity |
| Small enough for the device | Meta's distilled EMG models ([2025](https://arxiv.org/abs/2507.22094)), Microsoft's compact EEG codes ([2026](https://arxiv.org/abs/2610.29320)) | 100,000 weights, runs live in a browser |

The muscle work above is about hands and wrists, mostly of healthy people. This project is about the legs of people in the first two weeks after a stroke.

## Try it

**The demo.** The study writes `results/main/demo.html`, one file. The network runs in it live, in plain JavaScript, on the recording of a patient it never saw. You can take a sensor off and see what happens. The patient is the one with the median result, not the best one.

**The trained network** is one file, [docs/results/stepahead.onnx](docs/results/stepahead.onnx) (410 kB). It takes two new readings from each shin sensor every 20 ms and carries its own memory of the past:

```python
import numpy as np
import onnxruntime as ort

net = ort.InferenceSession("docs/results/stepahead.onnx")
worn = np.ones((1, 2), np.float32)  # left and right shin; 0 for a sensor that is not worn
state = np.zeros((1, 6048), np.float32)  # what the network remembers, empty at the start

for _ in range(50):  # one second
    # shins x channels x readings, the older reading first
    # channels: acceleration x, y, z in g, then rotation x, y, z in degrees per second
    motion = np.zeros((1, 2, 6, 2), np.float32)  # put the sensor readings here
    movement, muscles, state = net.run(None, {"motion": motion, "worn": worn, "state": state})

print(movement.round(2))  # probability of: no step, walking step, obstacle, step up, step down
```

The readings come at 100 Hz after a 30 Hz low-pass filter, in the sensor axes of the dataset.

**The code, on made-up data** (a few minutes on a laptop, without the dataset):

```bash
git clone https://github.com/Tipusultan199/stepahead
cd stepahead
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[export,dev]"
pytest
```

**The full study** (one GPU, 7 GB download), step by step in [docs/HPC.md](docs/HPC.md):

```bash
bash hpc/download.sh
bash hpc/setup_env.sh
bash hpc/run_here.sh          # or: sbatch hpc/run.sbatch
```

## Where things are

| | |
|---|---|
| `src/stepahead/prepare.py`, `bdf.py`, `signals.py`, `eeg.py` | raw recordings to causal 100 Hz frames |
| `model.py`, `train.py`, `variants.py`, `experiment.py` | the network, the training, the 24 compared versions, cross-validation |
| `baselines.py`, `audit.py`, `clock.py` | the dataset authors' method, and the search for shortcuts |
| `stream.py`, `deploy.py`, `demo.py` | continuous use, the device version (ONNX), the browser demo |
| `evaluate.py`, `report.py` | statistics per person, figures, `RESULTS.md` |
| `tests/` | among others: no use of future samples, no training on test people |
| `docs/results/` | the results of the main run |

## Limits

One hospital, one sensor system, one indoor course, and patients who could already walk. The movements were cued. How well this works at home, with other sensors, is not known. This is research code, not a medical device. More in [docs/METHODS.md](docs/METHODS.md#limits).

## Data, license, citation

The recordings are from *A multimodal EEG–EMG–IMU dataset of lower-limb locomotion in stroke patients and healthy adults*, [doi:10.6084/m9.figshare.32002830.v1](https://doi.org/10.6084/m9.figshare.32002830.v1), CC BY 4.0. The recordings are not part of this repository; the moving picture at the top shows eight seconds of one of them. The code is under the MIT license; see [CITATION.cff](CITATION.cff).

---

Author: Tipu Sultan ([website](https://tipusultan199.github.io))
