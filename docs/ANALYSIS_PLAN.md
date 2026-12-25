# Analysis plan

Written on 2026-12-24, before any signal of the 58 held-out people was opened. Changes after that date are listed at the end.

## What had been seen before this plan

- The signals of **12 people** (6 patients, 6 healthy adults; listed in `constants.DEV_SUBJECTS`). Every choice about filters, network, training and scoring was made on them. In the study they are always in the training set and never in a reported number.
- For everyone: the small text files of the dataset (event times, channel quality, age, sex, clinical scores), to check that they can be read. The held-out signals had not been downloaded.

What the 12 people showed, with a smaller network and short training:

| Observation | Consequence |
|---|---|
| Two motion sensors on the shins were about as accurate as eight | the two-sensor network is the main model |
| Real EEG made the all-sensor teacher worse than shuffled EEG | question 3 below, with the shuffled control |
| Rotating sensors slightly and mirroring left and right during training helped most | both are in the recipe |
| Aligning the sensors to gravity did not help | left out |
| Whitening each person's EEG with their own resting data did not help | left out; EEG is scaled per electrode |
| Magnetometers and turns gave away little about the session | no sensor had to be excluded; the check is repeated on everyone |

## Main outcome

**Balanced accuracy over the four movements, 500 ms after foot lift, for each held-out person.** It is computed for each of 3 random seeds and then averaged. Networks are never combined into an ensemble. The unit of analysis is the person.

Ten folds over people: a held-out person is tested by networks that never saw that person.

## The four main questions

| | Comparison | Question |
|---|---|---|
| **H1** | `shin_imu` against the re-created method of the dataset authors, both with two shin motion sensors | Is the network better? |
| **H2** | `shin_muscle` against `shin_muscle_shuffled` | Does learning from real muscle activity help a model that only has motion sensors? |
| **H3** | `shin_kd_full` against `shin_kd_shuffled` | Does real EEG in the teacher help that model? |
| **H4** | `muscle_shin` against the average curve that is told the true movement, leg and time; correlation with measured activity | Can motion sensors estimate muscle activity in a new person? |

Paired differences per person, 95% bootstrap interval over people (10,000 draws), two-sided Wilcoxon signed-rank test, Holm correction for four tests. The answer is "yes" if the corrected p is below 0.05 and the difference is positive. It is "no, it was worse" if it is below 0.05 and negative. Otherwise it is "no clear difference". All four answers are reported, whatever they are.

## Everything else is descriptive

These results are shown with intervals and without claims of significance:

- accuracy at 100, 250, 500, 750, 1,000 and 1,240 ms, and the full curve;
- every sensor set; "two sensors are as good as eight" is only said if the lower end of the interval of the difference is above −3 points;
- deciding as soon as the network is sure enough: accuracy against time, and how often the decision comes before the end mark of the movement;
- one strap lost, or only one strap worn, on the weaker or the stronger leg;
- 1, 3 or 5 examples of each movement from the new person;
- training on healthy adults only, or on patients only;
- the second before foot lift;
- continuous use at a threshold of **80%**, fixed here;
- how accuracy relates to leg function, balance, walking independence and age in patients.

## What would make the results invalid

- If turns reveal the task block clearly above chance for motion signals, the accuracies may partly reflect the time of recording. This would be stated next to the main result.
- If the left-right mirror check fails on all 70 people, the mirroring step is wrong and the study has to be repeated without it.

## Changes after the main run (finished on 2026-12-24)

- **Two checks on the trained networks were added** (`src/stepahead/clock.py`). The reason: the turn test above came out above chance for motion signals (40.3%, chance is 33.3%). The checks, and the wording for either outcome, were written and tried on the 12 development people before their results on the 58 held-out people were seen. They change no other number. Afterwards "no sign" became "no clear sign" in that wording, because the interval of the first check only just includes chance (51.5%, 49.7 to 53.3).
- The statement that this plan asks for in that case now stands next to the main result.
- Figures: rounded axis labels in one figure were corrected, and a few labels were moved.

The networks, their predictions and the statistics are the ones of the main run.
