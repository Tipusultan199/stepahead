# Methods

This page says exactly what the code does and why. The questions, the main outcome and the statistics are in [ANALYSIS_PLAN.md](ANALYSIS_PLAN.md).

## Data

Public dataset: *A multimodal EEG–EMG–IMU dataset of lower-limb locomotion in stroke patients and healthy adults* (Figshare, [doi:10.6084/m9.figshare.32002830.v1](https://doi.org/10.6084/m9.figshare.32002830.v1), CC BY 4.0).

- 40 people 1 to 13 days after an ischemic stroke, and 30 healthy adults. Everyone walked, stepped over obstacles, and stepped up and down a box.
- 59 EEG electrodes, 8 EMG channels and 8 motion sensors (acceleration, angular velocity, magnetic field), all at 1,000 Hz. The EMG and motion sensors sit on the same four muscles of each lower leg.
- The dataset authors marked the start and end of each movement. The start is the moment the foot leaves the ground. The dataset does not say what exactly the end mark stands for, so no accuracy depends on it, except the scoring of continuous mode.

The code reads the recordings straight from the downloaded ZIP.

**What this dataset cannot answer.** The two groups differ in sex (34 of 40 patients are men, 8 of 30 healthy adults are) and age. A model that tells "patient" from "healthy" could simply be reading sex or age, so this project never tries that.

## Time and causality

Every signal that a wearable model sees is filtered with past samples only. One *frame* summarizes 10 ms. The network gives one decision every 20 ms. A result "at 500 ms" uses nothing later than 500 ms after foot lift. `tests/test_no_peeking.py` checks this by changing future samples and confirming that earlier outputs stay the same.

| Signal | Preparation |
|---|---|
| Motion | 30 Hz low-pass; acceleration in g, angular velocity in units of 100°/s; plus the length of each vector |
| EMG | 50 Hz notch and harmonics; log power in 4 bands (20 to 400 Hz) over the last 50 ms |
| EEG | bad electrodes interpolated, average reference, ICA with ICLabel to remove eye, muscle, heart and line components; 1 to 35 Hz |

If ICA fails on a recording, only the average reference is applied to it; the last table of `RESULTS.md` says for how many people that happened. EEG cleaning is estimated on the whole recording. That would not be possible on a device, and it does not need to be: EEG is only used by teacher networks and in comparisons, never by the wearable model.

**No calibration for the wearable model.** Motion signals stay in physical units, so nothing has to be measured on a new person. EMG and EEG have no common scale across people. They are scaled with the opening rest and the first walking pass, without labels, and that first pass is never scored.

## The network

`StepNet` is one small causal network used for every sensor set.

1. The same small encoder reads each sensor. A learned tag tells it which muscle the sensor sits on.
2. The sensors of each leg are averaged. A missing sensor is simply left out of the average, so the network keeps working when a strap is lost.
3. Four dilated depthwise convolution blocks look back 1.3 s.
4. A linear layer gives the class probabilities at every output.

With two motion sensors it has 100,228 weights.

**The right leg is mirrored.** A reflection flips one axis of acceleration and two axes of angular velocity. The dataset documentation says the axis directions could not be recovered, so `audit.py` checks this in the data: average left and right waveforms must agree with exactly those signs.

**Training.** Class-balanced batches, AdamW, one-cycle learning rate, averaged weights. Augmentation: swapping left and right, small random rotations of each sensor (a strap put on slightly differently), amplitude changes, noise, a jitter of ±40 ms on the foot-lift mark, and random loss of sensors. All settings are in `train.Recipe`.

## Learning from signals the wearable does not have

Three ways are compared, each with the control that would expose a false gain.

| Way | Control |
|---|---|
| A teacher that sees motion and muscle signals gives soft labels | the same student without a teacher |
| A teacher that also sees EEG | the same teacher with each movement's EEG replaced by the EEG of another movement of the same person |
| The motion-only network must also predict the measured muscle activity | the target comes from another movement of the same person |

Teachers are trained out of fold: the soft label for a training person always comes from a teacher that never saw that person. Otherwise the student would learn from answers that are too good.

## The dataset authors' method

The authors released a baseline with the dataset: hand-made features and a linear support vector machine. It is re-created here from their MIT-licensed code (`signals.recipe_features`, `baselines.py`). Five things differ:

- the folds are the ones the networks use;
- patients and healthy adults are trained together;
- step down is a fourth class;
- windows of 250 and 500 ms are evaluated as well as their 1,250 ms (EEG: 500 and 1,250 ms);
- for EEG, their four joint spatial filters per frequency band are replaced by one filter per class, which gives the same number of features.

Their filters run forward and backward, so they use a little signal from after the window. This favors their method slightly.

The published dataset does not list their accuracy, so this is "their method, re-created", not "their result".

## Continuous mode

One more network runs through whole recordings without being told when a step starts. It has two shin sensors as input, and it outputs the current movement and the activity of eight muscles. It commits to a movement when the average probability over 60 ms reaches a threshold, and lets go when it falls below half of it.

- *Detected*: it commits to the right movement between 100 ms before foot lift and the end of the movement.
- *False alarm*: it commits to an obstacle, step up or step down that touches no such movement.
- Most unmarked time is walking between obstacles or boxes. The training loss there only says "no obstacle, no step up, no step down".

## Muscle activity without electrodes

A network estimates the activity of eight muscles from the motion sensors. The score is the correlation over time with the measured activity in people it never saw. The comparison is strict: an average curve that is told the true movement, the leg and the exact time. A model that only recognizes the movement cannot beat it.

## Looking for shortcuts

Everyone did walking first, then obstacles, then steps. The class is therefore also a clock, and anything that drifts during a session could give it away. People turn around in all three blocks, and a turn is the same movement each time. If a classifier can tell from a turn which block it belongs to, the signals carry the time of recording. `stepahead run` measures this for each signal type (`audit.py`).

On all 70 people, turns did give their block away a little: 40.3% for motion signals, where chance is 33.3%. This can be a trace of the clock, such as a strap that slips or tiredness. It can also be a real difference, because people may turn differently next to a box. The test cannot tell the two apart. The note next to the main result says what a model would reach with this knowledge alone: if it guesses the block right in a share *a* of cases, it gets 0.75 *a*, because step up and step down share a block.

Two more checks ask whether the evaluated two-sensor networks use the clock (`clock.py`). They were added after the main run; see the end of [ANALYSIS_PLAN.md](ANALYSIS_PLAN.md).

- *Turns.* The networks are given turns instead of movements. The number is how often a block gets a higher probability for one of its own turns than for a turn from another block. Without a clock it is 50%.
- *Mix-ups.* Most errors are between obstacles and step ups, and the obstacles came right before the steps. If the clock mattered, the last obstacles would be taken for step ups more often than the first ones, and the first step ups for obstacles more often than the last ones. The number is the difference, and without a clock it is 0.

## On the device

`deploy.StreamingStep` keeps what the convolutions need from the past in one vector, so each decision only processes the two newest frames. It is exported as ONNX and compared with the evaluated network on a recording of a person it never saw. The demo page contains a separate JavaScript version, which shows its own largest difference from PyTorch.

## Limits

- One hospital, one set of sensors, one indoor course. How well the model works with other sensors or outdoors is unknown.
- The patients were mildly to moderately affected and could walk (Fugl-Meyer leg score 18 to 34).
- The movements were cued and repeated. Daily life is messier.
- Muscle activity is a smoothed log power relative to each person's own walking, not muscle force.
- The marks for step down and turns were not reviewed offline by the dataset authors.
- This is research code, not a medical device.
