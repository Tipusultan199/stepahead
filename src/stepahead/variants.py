"""Every network in the study, by name. Names are used for result files, tables and figures."""

from __future__ import annotations

from dataclasses import dataclass

from .constants import SHIN

ALL = tuple(range(8))


@dataclass(frozen=True)
class Variant:
    name: str
    title: str
    modules: tuple[int, ...] = SHIN
    signals: tuple[str, ...] = ("imu",)
    task: str = "movement"  # movement | before | muscle | stream
    teacher: str | None = None  # learn from this network's answers as well
    eeg_shuffled: bool = False  # control: every movement gets the EEG of another movement of the same person
    muscle_loss: str | None = None  # "real" or "shuffled": also predict the measured muscle activity during training
    train_on: str = "all"  # all | healthy | stroke
    one_strap: bool = False  # trained with exactly one of its modules on
    history: int = 0  # input frames before foot lift


MOVEMENT = [
    # which sensors are needed
    Variant("shin_imu", "2 shin motion sensors"),
    Variant("shin_imu_emg", "2 shin sensors, motion + muscle", signals=("imu", "emg")),
    Variant("all_imu", "8 motion sensors", ALL),
    Variant("all_imu_emg", "8 sensors, motion + muscle", ALL, ("imu", "emg")),
    Variant("all_emg", "8 muscle sensors only", ALL, ("emg",)),
    Variant("eeg", "59 EEG electrodes only", ALL, ("eeg",)),
    Variant("full", "Everything: motion + muscle + EEG", ALL, ("imu", "emg", "eeg")),
    Variant("full_shuffled", "Everything, EEG shuffled", ALL, ("imu", "emg", "eeg"), eeg_shuffled=True),
    Variant("one_strap", "1 shin motion sensor", one_strap=True),
    # does learning from richer signals help the two shin motion sensors
    Variant("shin_kd_wear", "2 shin sensors, taught by motion + muscle", teacher="all_imu_emg"),
    Variant("shin_kd_full", "2 shin sensors, taught by motion + muscle + EEG", teacher="full"),
    Variant("shin_kd_shuffled", "2 shin sensors, taught with shuffled EEG", teacher="full_shuffled"),
    Variant("shin_muscle", "2 shin sensors, also predicting muscle activity", muscle_loss="real"),
    Variant("shin_muscle_shuffled", "2 shin sensors, also predicting shuffled muscle activity", muscle_loss="shuffled"),
    # whose data is needed
    Variant("shin_healthy", "2 shin sensors, trained on healthy adults only", train_on="healthy"),
    Variant("shin_stroke", "2 shin sensors, trained on patients only", train_on="stroke"),
    # what if the model also sees the second before foot lift
    Variant("shin_history", "2 shin sensors, plus 1 s before foot lift", history=100),
]
BEFORE = [
    Variant("before_imu", "8 motion sensors", ALL, ("imu",), "before", history=124),
    Variant("before_emg", "8 muscle sensors", ALL, ("emg",), "before", history=124),
    Variant("before_eeg", "59 EEG electrodes", ALL, ("eeg",), "before", history=124),
    Variant("before_full", "Everything", ALL, ("imu", "emg", "eeg"), "before", history=124),
]
MUSCLE = [
    Variant("muscle_shin", "2 shin motion sensors", task="muscle", history=50),
    Variant("muscle_all", "8 motion sensors", ALL, task="muscle", history=50),
]
STREAM = [Variant("stream_shin", "2 shin motion sensors, continuous", task="stream")]

VARIANTS = {v.name: v for v in [*MOVEMENT, *BEFORE, *MUSCLE, *STREAM]}
TEACHERS = tuple(sorted({v.teacher for v in VARIANTS.values() if v.teacher}))
