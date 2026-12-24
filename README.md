# StepAhead

**Can two small motion sensors on the shins tell what a stroke patient is about to do, while the foot is still in the air?**

StepAhead recognizes a walking step, an obstacle, a step up and a step down within fractions of a second after the foot leaves the ground. It works for people it has never seen, without calibration. It learns from a rich lab recording (59 EEG electrodes, 8 muscle sensors, 8 motion sensors) and then runs on two motion sensors and 100,000 weights.

> **Status:** the code is complete and tested. The main run on 58 held-out people has not finished, so this page has no results yet. They will be copied from the generated `results/main/RESULTS.md`.

## Why this problem

Falls are common after a stroke, and obstacles and stairs are among the harder parts of walking. A powered brace, an exoskeleton or muscle stimulation can help only if it knows early enough which movement is coming. Lab systems recognize movements with many electrodes, a cap and a long setup. That is not something to wear at home.

A useful device has to pass a harder test:

- **a new person**, not the people it was trained on;
- **few, comfortable sensors**;
- **early**, during the movement and not after it;
- **on the device**, in real time.

## How it works

**Train with everything, wear almost nothing.** The project measures what each rich signal is worth, and whether a two-sensor model can learn from signals it will never have.

| Question | How it is answered |
|---|---|
| How early can the movement be recognized? | a causal network with a new decision every 20 ms |
| Which sensors are really needed? | the same network with 8 sensor sets, from one motion sensor to everything |
| Does learning from muscle and brain signals help the two-sensor model? | teacher networks and muscle prediction, each with a shuffled-signal control |
| Can motion replace muscle electrodes? | the activity of 8 muscles estimated from 2 motion sensors |
| Does it hold up in continuous use? | whole recordings, with false alarms per minute |
| Could the model be cheating? | a test for clock and session shortcuts in the data |

Every decision about the method was made on 12 people. The other 58 are only used for the final test, and the [questions, the main outcome and the statistics](docs/ANALYSIS_PLAN.md) were written down before that test. Details are in [docs/METHODS.md](docs/METHODS.md).

## The same problem in industry

Wearable teams work on the same three difficulties. This project is independent and not affiliated with any of them.

| Difficulty | Example from industry | Here |
|---|---|---|
| Work for a new person without calibration | Meta's wrist EMG interface ([Nature, 2025](https://www.nature.com/articles/s41586-025-09255-w)) | every number is from people the model never saw |
| Learn from a rich sensor, ship a cheap one | Apple's accelerometer models trained with optical heart signals ([2024](https://arxiv.org/abs/2412.11276)) and EMG models trained with hand poses ([ICLR 2026](https://machinelearning.apple.com/research/embridge)) | EEG and EMG are used in training only |
| Small enough for the device | Meta's distilled EMG models ([2025](https://arxiv.org/abs/2507.22094)), Microsoft's compact EEG codes ([2026](https://arxiv.org/abs/2610.29320)) | 100,000 weights, runs live in a browser |

The muscle work above is about hands and wrists, mostly of healthy people. This project is about the legs of people in the first two weeks after a stroke.

## Try it

**The demo.** `results/<name>/demo.html` is one file. The network runs in it live, in plain JavaScript, on the recording of a patient it never saw. You can take a sensor off and see what happens. The patient is the one with the median result, not the best one.

**The code, on made-up data** (a few minutes on a laptop, no download):

```bash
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
| `baselines.py`, `audit.py` | the dataset authors' method, and the search for shortcuts |
| `stream.py`, `deploy.py`, `demo.py` | continuous use, the device version (ONNX), the browser demo |
| `evaluate.py`, `report.py` | statistics per person, figures, `RESULTS.md` |
| `tests/` | among others: no use of future samples, no training on test people |

## Limits

One hospital, one sensor system, one indoor course, and patients who could already walk. The movements were cued. How well this works at home, with other sensors, is not known. This is research code, not a medical device. More in [docs/METHODS.md](docs/METHODS.md#limits).

## Data, license, citation

The recordings are from *A multimodal EEG–EMG–IMU dataset of lower-limb locomotion in stroke patients and healthy adults*, [doi:10.6084/m9.figshare.32002830.v1](https://doi.org/10.6084/m9.figshare.32002830.v1), CC BY 4.0. They are not part of this repository. The code is under the MIT license; see [CITATION.cff](CITATION.cff).
