# Results

This page is written by `stepahead score` from `summary.json`. No number was typed by hand.

Tested on 58 people (34 stroke patients, 24 healthy adults) that the models never saw in training. 3 random seeds. Numbers are averages over people with 95% bootstrap intervals.

## The questions fixed in advance

| Question | Difference | p (Holm) | People better / worse | Answer |
|---|---:|---:|---:|---:|
| **H1** Better than the dataset authors' method on the same two sensors? | +7.0 (+5.4 to +8.6) points | < 0.001 | 53 / 5 | Yes |
| **H2** Does learning from real muscle activity help the motion-only model? | +0.1 (-0.2 to +0.4) points | 1.000 | 28 / 26 | No clear difference |
| **H3** Does real EEG in the teacher help the motion-only model? | -0.2 (-0.5 to +0.2) points | 1.000 | 23 / 30 | No clear difference |
| **H4** Can two motion sensors estimate muscle activity better than the average curve of the true movement? | +0.16 (+0.14 to +0.18) in correlation | < 0.001 | 58 / 0 | Yes |

> **Read these numbers together with the [shortcut check](#shortcut-check).** Everyone did the tasks in the same order, and motion signals give a little of that away: from a turn, the task block can be guessed in 40.3% (38.3 to 42.4) of cases, where chance is 33.3%. The accuracies may partly reflect this. A model that knew only this would reach about 30%, and the two-sensor network reaches 92%. Two checks on the trained networks find no clear sign that they use it.

![Paired differences with intervals](figures/questions.png)

## How early

| Two shin motion sensors, time after foot lift | Everyone (n = 58) | Stroke patients (n = 34) | Healthy adults (n = 24) |
|---|---:|---:|---:|
| 100 ms | 60.3% (58.1 to 62.3) | 60.0% (56.6 to 63.1) | 60.7% (58.4 to 63.0) |
| 250 ms | 78.3% (75.4 to 81.0) | 76.5% (72.2 to 80.6) | 80.8% (77.8 to 83.5) |
| 500 ms | 91.7% (89.2 to 93.8) | 89.4% (85.7 to 92.7) | 94.8% (92.8 to 96.4) |
| 750 ms | 96.5% (95.0 to 97.7) | 95.2% (92.8 to 97.1) | 98.4% (97.5 to 99.1) |
| 1000 ms | 98.7% (97.8 to 99.3) | 98.2% (96.9 to 99.2) | 99.3% (98.7 to 99.7) |
| 1240 ms | 99.0% (98.1 to 99.6) | 98.7% (97.3 to 99.6) | 99.5% (98.8 to 99.9) |

![Accuracy over time for motion, muscle and EEG](figures/time_curve.png)

At 500 ms the random seeds, one by one, give 91.9%, 91.6%, 91.5%.

Deciding as soon as the model is 80% sure: median 194 ms after foot lift, balanced accuracy 87.6% (85.8 to 89.3) (patients: 187 ms, 87.7% (85.3 to 90.0)). In 99.9% (99.8 to 100.0) of the movements this is before the mark that ends the movement.

![Accuracy against decision time](figures/commit.png)

## Every model, 0.5 s after foot lift

| Model | Everyone (n = 58) | Stroke patients (n = 34) | Healthy adults (n = 24) |
|---|---:|---:|---:|
| 2 shin motion sensors | 91.7% (89.2 to 93.8) | 89.4% (85.7 to 92.7) | 94.8% (92.8 to 96.4) |
| 2 shin sensors, motion + muscle | 91.4% (88.9 to 93.5) | 88.9% (85.1 to 92.2) | 94.8% (93.1 to 96.3) |
| 8 motion sensors | 91.9% (89.5 to 93.9) | 89.6% (86.1 to 92.8) | 95.0% (93.0 to 96.7) |
| 8 sensors, motion + muscle | 92.0% (89.7 to 94.0) | 89.7% (86.2 to 92.7) | 95.2% (93.3 to 96.9) |
| 8 muscle sensors only | 72.2% (69.1 to 75.3) | 69.3% (64.6 to 73.7) | 76.4% (73.8 to 78.9) |
| 59 EEG electrodes only | 35.8% (34.4 to 37.2) | 36.1% (34.3 to 38.0) | 35.3% (33.3 to 37.4) |
| Everything: motion + muscle + EEG | 88.5% (86.2 to 90.7) | 86.6% (82.9 to 89.8) | 91.2% (88.8 to 93.4) |
| Everything, EEG shuffled | 90.2% (88.0 to 92.3) | 88.0% (84.5 to 91.1) | 93.4% (91.5 to 95.2) |
| 2 shin sensors, taught by motion + muscle | 91.3% (88.8 to 93.4) | 88.9% (85.2 to 92.2) | 94.7% (92.4 to 96.5) |
| 2 shin sensors, taught by motion + muscle + EEG | 91.0% (88.6 to 93.1) | 88.8% (85.2 to 92.1) | 94.2% (91.9 to 96.0) |
| 2 shin sensors, taught with shuffled EEG | 91.2% (88.7 to 93.3) | 88.8% (85.1 to 92.2) | 94.5% (92.3 to 96.3) |
| 2 shin sensors, also predicting muscle activity | 91.6% (89.3 to 93.7) | 89.5% (85.9 to 92.7) | 94.6% (92.7 to 96.2) |
| 2 shin sensors, also predicting shuffled muscle activity | 91.5% (89.1 to 93.6) | 89.2% (85.6 to 92.5) | 94.7% (92.8 to 96.3) |
| 2 shin sensors, trained on healthy adults only | 90.2% (87.5 to 92.5) | 87.0% (82.9 to 90.7) | 94.6% (92.9 to 95.9) |
| 2 shin sensors, trained on patients only | 90.3% (88.0 to 92.4) | 88.5% (84.9 to 91.7) | 93.0% (91.1 to 94.5) |
| 2 shin sensors, plus 1 s before foot lift | 92.8% (90.6 to 94.6) | 91.0% (87.7 to 93.9) | 95.4% (93.4 to 96.9) |
| Authors' method, re-created: 8 muscle sensors (band-passed EMG) | 41.7% (39.4 to 44.1) | 41.5% (37.8 to 45.2) | 42.1% (39.7 to 44.3) |
| Authors' method, re-created: 8 muscle sensors (envelope) | 46.9% (44.3 to 49.4) | 46.6% (43.0 to 50.0) | 47.2% (43.6 to 50.7) |
| Authors' method, re-created: 8 motion sensors | 80.3% (77.6 to 82.8) | 78.6% (74.7 to 82.3) | 82.7% (79.5 to 85.8) |
| Authors' method, re-created: 8 motion sensors with magnetometer | 80.8% (78.3 to 83.2) | 79.4% (75.5 to 83.0) | 82.9% (80.2 to 85.5) |
| Authors' method, re-created: 8 magnetometers | 66.3% (63.2 to 69.1) | 63.1% (58.5 to 67.3) | 70.7% (67.7 to 73.6) |
| Authors' method, re-created: 2 shin motion sensors | 84.7% (81.8 to 87.1) | 82.4% (77.7 to 86.5) | 87.9% (86.0 to 89.7) |
| Authors' method, re-created: 2 shin sensors, motion + muscle | 85.1% (82.2 to 87.6) | 82.6% (78.1 to 86.5) | 88.5% (86.1 to 90.7) |
| Authors' method, re-created: 59 EEG electrodes | 31.0% (28.6 to 33.5) | 32.3% (29.0 to 35.9) | 29.2% (26.1 to 32.5) |

![Accuracy by sensor set](figures/sensors.png)

Two motion sensors against eight: -0.2 (-1.1 to +0.7) points. Two are as good as eight, by the limit set in advance (at most 3 points worse).

![Confusion matrices](figures/confusion.png)

## Only one strap

|  | Either leg, everyone | Patients, affected leg | Patients, other leg |
|---|---:|---:|---:|
| Trained with two straps, one is lost | 80.7% (78.9 to 82.4) | 83.2% (78.5 to 87.7) | 74.7% (72.4 to 77.0) |
| Trained for one strap | 82.0% (80.3 to 83.6) | 84.8% (80.6 to 88.8) | 76.1% (73.8 to 78.4) |

## A little personal data

| Examples per movement | Everyone (n = 58) | Stroke patients (n = 34) | Healthy adults (n = 24) |
|---|---:|---:|---:|
| 0 | 92.4% (89.9 to 94.5) | 90.1% (86.4 to 93.5) | 95.5% (93.5 to 97.0) |
| 1 | 91.2% (89.4 to 92.9) | 91.0% (88.5 to 93.5) | 91.4% (88.7 to 93.6) |
| 3 | 93.5% (92.0 to 94.9) | 92.7% (90.4 to 94.8) | 94.6% (92.8 to 96.1) |
| 5 | 94.9% (93.6 to 96.0) | 94.2% (92.4 to 96.0) | 95.8% (94.4 to 97.0) |

![Accuracy against personal examples](figures/personal.png)

## Whose data is needed for patients

| Trained on | Accuracy in patients |
|---|---:|
| Patients and healthy adults | 89.4% (85.7 to 92.7) |
| Healthy adults only | 87.0% (82.9 to 90.7) |
| Patients only | 88.5% (84.9 to 91.7) |

## Muscle activity without electrodes

Correlation over time with the activity measured by EMG electrodes. The comparison curve is told the true movement, leg and timing.

| Estimated from | Everyone (n = 58) | Stroke patients (n = 34) | Healthy adults (n = 24) | Average curve, everyone | People better |
|---|---:|---:|---:|---:|---:|
| 2 shin motion sensors | 0.65 (0.62 to 0.67) | 0.64 (0.60 to 0.66) | 0.66 (0.63 to 0.69) | 0.49 (0.46 to 0.51) | 58 / 58 |
| 8 motion sensors | 0.65 (0.62 to 0.67) | 0.64 (0.61 to 0.67) | 0.66 (0.63 to 0.68) | 0.49 (0.46 to 0.51) | 58 / 58 |

![Measured and estimated muscle activity](figures/muscle.png)

## Before the foot moves

| Obstacle or step up, decided at foot lift | Everyone (n = 58) | Stroke patients (n = 34) | Healthy adults (n = 24) |
|---|---:|---:|---:|
| 8 motion sensors | 60.4% (57.5 to 63.4) | 57.6% (54.3 to 61.2) | 64.3% (59.3 to 69.3) |
| 8 muscle sensors | 55.7% (53.7 to 57.7) | 53.5% (51.1 to 55.9) | 58.8% (55.7 to 61.7) |
| 59 EEG electrodes | 51.7% (50.2 to 53.3) | 51.6% (49.6 to 53.7) | 51.9% (49.5 to 54.2) |
| Everything | 55.9% (53.6 to 58.4) | 54.2% (51.1 to 57.3) | 58.5% (55.0 to 62.2) |

![Accuracy before foot lift](figures/before.png)

## Running all the time

Whole recordings, without being told when a step starts. The 80% threshold was fixed in advance.

| Threshold | Detected | Wrong movement | Delay after foot lift (ms) | False alarms per minute |
|---|---:|---:|---:|---:|
| 50% | 99.5% (99.0 to 99.9) | 34.5% (31.1 to 38.2) | 153 (135 to 172) | 4.74 (4.29 to 5.23) |
| 60% | 99.3% (98.5 to 99.7) | 24.2% (21.4 to 27.3) | 184 (164 to 206) | 3.12 (2.77 to 3.49) |
| 70% | 98.8% (97.8 to 99.5) | 15.8% (13.3 to 18.5) | 218 (195 to 242) | 2.07 (1.78 to 2.39) |
| 80% | 98.2% (97.0 to 99.1) | 10.1% (7.9 to 12.4) | 257 (232 to 284) | 1.39 (1.14 to 1.65) |
| 90% | 96.4% (94.6 to 97.8) | 4.4% (3.0 to 5.9) | 327 (298 to 357) | 0.77 (0.59 to 0.97) |
| 95% | 90.3% (87.3 to 92.9) | 1.5% (0.9 to 2.4) | 419 (385 to 454) | 0.41 (0.29 to 0.55) |

![Detection against false alarms](figures/stream.png)

## Every person

![Accuracy of every person](figures/people.png)

| In patients, accuracy and | Rank correlation | p | n |
|---|---:|---:|---:|
| Fugl-Meyer, leg | +0.00 | 0.992 | 34 |
| Berg balance | -0.01 | 0.972 | 34 |
| Walking independence | +0.05 | 0.780 | 34 |
| Age | +0.06 | 0.750 | 34 |

## Shortcut check

Everyone walked first, then stepped over obstacles, then stepped up and down. Is there anything in the signals that gives this order away?

![Task order and the turn test](figures/audit.png)

| From a turn, guess the task block (chance 33.3%) | Accuracy | With shuffled labels |
|---|---:|---:|
| Motion | 40.3% (38.3 to 42.4) | 34.0% |
| Magnetometer | 38.0% (36.6 to 39.4) | 34.1% |
| Muscle | 40.3% (38.2 to 42.4) | 34.1% |
| Muscle envelope | 37.7% (35.5 to 39.8) | 34.6% |
| EEG | 36.7% (34.5 to 39.2) | 33.4% |

**The trained two-sensor networks.** Two checks on the trained networks find no clear sign that they use it. The numbers are from their answers 500 ms after the start of a turn or movement.

| Check on the trained networks | Everyone (n = 58) | Stroke patients (n = 34) | Healthy adults (n = 24) | Without a clock |
|---|---:|---:|---:|---:|
| Given a turn, they favor the block it came from | 51.5% (49.7 to 53.3) | 52.1% (49.3 to 54.9) | 50.6% (48.9 to 52.2) | 50% |
| The same for the real movements, for comparison | 98.7% (97.6 to 99.4) | 98.0% (96.2 to 99.2) | 99.6% (99.4 to 99.8) | – |
| Obstacle and step-up mix-ups that follow the task order, minus those against it (points) | -1.2 (-3.7 to +1.1) | -1.7 (-5.4 to +1.8) | -0.6 (-3.0 to +2.0) | 0 |

## On the device

|  |  |
|---|---:|
| Weights | 101,101 |
| Multiply-adds per decision | 116,064 |
| Memory carried between decisions | 23.6 kB |
| ONNX file | 410 kB |
| PyTorch, step by step, one CPU thread | median 0.686 ms, 99th percentile 0.711 ms per decision; largest difference to the original network 2.6e-06 |
| ONNX Runtime, one CPU thread | median 0.095 ms, 99th percentile 0.100 ms per decision; largest difference to the original network 2.6e-06 |

## Run

|  |  |
|---|---:|
| GPU | NVIDIA L40S |
| CPU cores used | 8 |
| Python | 3.13.0 |
| PyTorch | 2.16.0+cu132 |
| NumPy | 2.5.5 |
| Code fingerprint | f785843d87 |
| Training time | 2.1 h |
| EEG cleaning | ICA with ICLabel (70 people) |
