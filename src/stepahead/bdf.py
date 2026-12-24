"""A small reader for BioSemi-style 24-bit BDF files and for the dataset archive that holds them.

Recordings are read straight out of the downloaded ZIP, so the 19 GB of BDF files never have to be unpacked.
"""

from __future__ import annotations

import csv
import io
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Recording:
    data: np.ndarray  # channels x samples, physical units
    names: list[str]
    fs: float


def _fields(head: bytes, n: int, offset: int, width: int) -> list[str]:
    start = 256 + offset * n
    return [head[start + i * width : start + (i + 1) * width].decode("latin-1").strip() for i in range(n)]


def parse_bdf(buffer: bytes) -> Recording:
    """Decode a whole BDF file held in memory. All signal channels must share one sampling rate."""
    n = int(buffer[252:256])
    head = buffer[: 256 * (n + 1)]
    header_bytes = int(head[184:192])
    n_records = int(head[236:244])
    seconds = float(head[244:252])
    names = _fields(head, n, 0, 16)
    pmin, pmax, dmin, dmax = (np.array([float(v) for v in _fields(head, n, o, 8)]) for o in (104, 112, 120, 128))
    per_record = np.array([int(v) for v in _fields(head, n, 216, 8)])

    raw = np.frombuffer(buffer, dtype=np.uint8, offset=header_bytes)
    size = int(per_record.sum()) * 3
    if n_records < 0:  # -1 means "unknown": use what is there
        n_records = raw.size // size
    if raw.size < n_records * size:
        raise ValueError(f"truncated BDF: header promises {n_records} records, file holds {raw.size // size}")
    raw = raw[: n_records * size].reshape(n_records, -1, 3)

    keep = [i for i in range(n) if "Annotations" not in names[i]]
    rates = {int(per_record[i]) for i in keep}
    if len(rates) != 1:
        raise ValueError(f"channels have different sampling rates: {sorted(rates)}")
    k = rates.pop()
    offset = np.concatenate([[0], np.cumsum(per_record)])
    out = np.empty((len(keep), n_records * k), dtype=np.float32)
    for row, i in enumerate(keep):
        b = raw[:, offset[i] : offset[i + 1]].astype(np.int32)
        value = b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16)
        value = np.where(value & 0x800000, value - 0x1000000, value)
        gain = (pmax[i] - pmin[i]) / (dmax[i] - dmin[i])
        out[row] = ((value - dmin[i]) * gain + pmin[i]).reshape(-1)
    return Recording(out, [names[i] for i in keep], k / seconds)


def write_bdf(data: np.ndarray, names: list[str], fs: int, limits: np.ndarray) -> bytes:
    """Encode channels x samples as BDF with 1-second records. Only used to build synthetic test recordings."""
    n, total = data.shape
    records = total // fs
    dmin, dmax = -8388608, 8388607
    head = b"\xffBIOSEMI" + b" " * 80 + b" " * 80 + b"01.01.00" + b"00.00.00"
    head += str(256 * (n + 1)).ljust(8).encode() + b"24BIT".ljust(44) + str(records).ljust(8).encode()
    head += b"1".ljust(8) + str(n).ljust(4).encode()

    def column(values, width):
        return b"".join(str(v)[:width].ljust(width).encode() for v in values)

    head += column(names, 16) + column([""] * n, 80) + column(["uV"] * n, 8)
    head += column([-limits[i] for i in range(n)], 8) + column([limits[i] for i in range(n)], 8)
    head += column([dmin] * n, 8) + column([dmax] * n, 8) + column([""] * n, 80) + column([fs] * n, 8) + column([""] * n, 32)
    gain = (2.0 * limits[:, None]) / (dmax - dmin)
    code = np.clip(np.round((data[:, : records * fs] + limits[:, None]) / gain) + dmin, dmin, dmax).astype(np.int32)
    code = code.reshape(n, records, fs).transpose(1, 0, 2)
    b = np.stack([code & 0xFF, (code >> 8) & 0xFF, (code >> 16) & 0xFF], axis=-1).astype(np.uint8)
    return head + b.tobytes()


class Dataset:
    """Read-only access to the dataset, from the ZIP as downloaded or from an unpacked BIDS folder."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"{self.path} does not exist. Download the dataset first: bash hpc/download.sh")
        if self.path.is_dir():
            roots = [self.path, *self.path.glob("*/")]
            root = next((r for r in roots if (r / "participants.tsv").exists()), None)
            if root is None:
                raise FileNotFoundError(f"no participants.tsv in {self.path}")
            self.root, self.zip = root, None
        else:
            self.zip = zipfile.ZipFile(self.path)
            name = next(n for n in self.zip.namelist() if n.endswith("participants.tsv"))
            self.root = name[: -len("participants.tsv")]

    def _read(self, relative: str) -> bytes:
        if self.zip is not None:
            return self.zip.read(self.root + relative)
        return (self.root / relative).read_bytes()

    def table(self, relative: str) -> list[dict[str, str]]:
        return list(csv.DictReader(io.StringIO(self._read(relative).decode("utf-8-sig")), delimiter="\t"))

    def participants(self) -> list[dict[str, str]]:
        return self.table("participants.tsv")

    def subjects(self) -> list[str]:
        """People whose signal file is actually present (a partial download of single recordings also works)."""
        listed = [r["participant_id"] for r in self.participants()]
        if self.zip is not None:
            have = set(self.zip.namelist())
            return [s for s in listed if self.root + self._stem(s) + "_eeg.bdf" in have]
        return [s for s in listed if (self.root / (self._stem(s) + "_eeg.bdf")).exists()]

    @staticmethod
    def _stem(subject: str) -> str:
        return f"{subject}/ses-01/eeg/{subject}_ses-01_task-locomotion"

    def events(self, subject: str) -> list[tuple[float, str]]:
        rows = [(float(r["onset"]), r["trial_type"]) for r in self.table(self._stem(subject) + "_events.tsv")]
        return sorted(rows, key=lambda r: r[0])

    def channels(self, subject: str) -> list[dict[str, str]]:
        return self.table(self._stem(subject) + "_channels.tsv")

    def recording(self, subject: str) -> Recording:
        rec = parse_bdf(self._read(self._stem(subject) + "_eeg.bdf"))
        listed = [c["name"] for c in self.channels(subject)]
        if listed != rec.names:
            raise ValueError(f"{subject}: channel names in the BDF header and in channels.tsv differ")
        return rec
