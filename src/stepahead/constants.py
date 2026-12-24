"""Facts about the dataset that the rest of the code relies on."""

from __future__ import annotations

import numpy as np

DATA_URL = "https://ndownloader.figshare.com/files/71930398"
DATA_ZIP = "locomotion-bids-v1.0.3.zip"
DATA_MD5 = "07635ec4d9a2aed1cbf2c403b8838f51"
DATA_BYTES = 7088449836
DATA_DOI = "10.6084/m9.figshare.32002830.v1"

FS_RAW = 1000  # Hz, all channels
FS = 100  # Hz, the frame rate every model works at

CLASSES = ("walk", "obstacle", "ascent", "descent")
EVENT_CLASS = {"2": 0, "10": 0, "4": 1, "5": 1, "6": 2, "8": 2, "7": 3, "9": 3}
EVENT_SIDE = {"2": 0, "4": 0, "6": 0, "9": 0, "10": 1, "5": 1, "8": 1, "7": 1}  # leading or lifted leg: 0 left, 1 right
TURN_CODES = ("3", "11")
REST_CODE = "0"

# Eight combined EMG + motion modules. Index 0-3 left leg, 4-7 right leg, same muscle order on both legs.
MODULES = (9, 10, 11, 12, 13, 14, 15, 16)
MODULE_NAMES = ("L-TA", "L-LG", "L-MG", "L-SO", "R-TA", "R-LG", "R-MG", "R-SO")
MUSCLES = ("tibialis anterior", "lateral gastrocnemius", "medial gastrocnemius", "soleus")
SHIN = (0, 4)  # the two modules over the tibialis anterior, at the front of the shin
MIRROR_ORDER = (4, 5, 6, 7, 0, 1, 2, 3)

# Sign of each motion axis under a left-right reflection, in the order ACC-X, ACC-Y, ACC-Z, GYR-X, GYR-Y, GYR-Z.
# The dataset documentation says the axis directions could not be recovered. A reflection x -> -x flips the first
# component of a vector (acceleration) and the last two of a rotation vector (angular velocity). `stepahead audit`
# checks this against the recordings: average left-leg and right-leg waveforms agree with exactly these signs.
MIRROR_SIGN = np.array([-1, 1, 1, 1, -1, -1], dtype=np.float32)

EMG_BANDS = ((20, 60), (60, 110), (110, 200), (200, 400))
ACC_SCALE = 1.0  # g
GYR_SCALE = 100.0  # deg/s per unit
EEG_SCALE = 20.0  # microvolt per unit

# People whose recordings were inspected while the method was being designed. Every design choice was made on these
# twelve. They always stay in the training set, and no headline number includes them.
DEV_SUBJECTS = (
    "sub-hc01", "sub-hc07", "sub-hc13", "sub-hc19", "sub-hc25", "sub-hc30",
    "sub-st01", "sub-st07", "sub-st13", "sub-st19", "sub-st25", "sub-st31",
)
