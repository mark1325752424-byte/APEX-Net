import csv
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import NamedTuple

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class Domain(NamedTuple):
    dates: tuple[str, str, str, str]
    size: int
    inputs: int
    leads: int


DOMAINS = {
    "sichuan": Domain(("2010-01", "2013-01", "2014-01", "2015-01"), 101, 24, 8),
    "hebei": Domain(("2019-01", "2022-01", "2023-01", "2024-01"), 101, 24, 8),
    "chengdu": Domain(("2023-01", "2024-07", "2025-01", "2026-01"), 224, 24, 8),
    "sevir-lr": Domain(("2017-06", "2018-07", "2019-01", "2020-01"), 128, 12, 12),
}


class Statistics(NamedTuple):
    mean: float
    std: float
    threshold: float


def hours(start, end):
    return int((end - start).total_seconds() // 3600)


def hourly_data(root, start, end, size):
    data = np.empty((hours(start, end), size, size), dtype=np.float32)
    cursor = start
    while cursor < end:
        january = datetime(cursor.year, 1, 1)
        following = datetime(cursor.year + 1, 1, 1)
        stop = min(end, following)
        path = root / f"{cursor.year}.npy"
        year = np.load(path, mmap_mode="r", allow_pickle=False)
        if year.shape != (hours(january, following), size, size):
            raise ValueError(path, year.shape)
        data[hours(start, cursor):hours(start, stop)] = year[hours(january, cursor):hours(january, stop)]
        cursor = stop
    if not np.isfinite(data).all():
        raise ValueError(root, start, end)
    return data


def radar_data(root, start, end, domain):
    with (root / "CATALOG.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["img_type"] == "vil"]
    counts = Counter(r["id"] for r in rows)
    steps = domain.inputs + domain.leads
    events = []
    for r in rows:
        if counts[r["id"]] != 1:
            continue
        offsets = list(map(int, r["minute_offsets"].split(":")))
        if len(offsets) == 49:
            if any(b - a != 5 for a, b in zip(offsets, offsets[1:])):
                continue
            offsets = offsets[::2]
        if len(offsets) < steps or any(b - a != 10 for a, b in zip(offsets, offsets[1:])):
            continue
        time = datetime.fromisoformat(r["time_utc"])
        first = time + timedelta(minutes=offsets[0])
        last = time + timedelta(minutes=offsets[steps - 1])
        if start <= first and last < end:
            events.append((first, r["file_name"], int(r["file_index"])))

    groups = defaultdict(list)
    for i, (_, name, index) in enumerate(sorted(events)):
        groups[name].append((index, i))
    data = np.empty((len(events), steps, domain.size, domain.size), dtype=np.uint8)
    folder = (root / "data").resolve()
    for name, indices in groups.items():
        path = (folder / name).resolve()
        if not path.is_relative_to(folder):
            raise ValueError(name)
        with h5py.File(path, "r") as f:
            vil = f["vil"]
            if vil.shape[1:3] != (domain.size, domain.size) or vil.shape[3] not in (24, 25):
                raise ValueError(path, vil.shape)
            for j, i in sorted(indices):
                sequence = vil[j, :, :, :steps]
                sequence[sequence == 255] = 0
                data[i] = sequence.transpose(2, 0, 1)
    return data


def fit_statistics(data, radar):
    total = squares = 0.0
    hist = np.zeros(256, dtype=np.int64)
    wet = []
    for i in range(0, len(data), 32):
        block = data[i:i + 32]
        total += block.sum(dtype=np.float64)
        squares += np.square(block, dtype=np.float64).sum()
        if radar:
            hist += np.bincount(block.ravel(), minlength=256)
        else:
            wet.append(block[block >= 0.1])
    mean = total / data.size
    std = np.sqrt(squares / data.size - mean ** 2)
    if not std > 0:
        raise ValueError(std)
    if radar:
        rank = 0.95 * (data.size - 1)
        lo, hi = np.searchsorted(hist.cumsum(), [int(rank), int(np.ceil(rank))], side="right")
        threshold = lo + (hi - lo) * (rank - int(rank))
    else:
        threshold = np.percentile(np.concatenate(wet), 95, overwrite_input=True)
    return Statistics(float(mean), float(std), float(threshold))


class ForecastDataset(Dataset):
    def __init__(self, root, dataset, split, statistics=None):
        self.domain = DOMAINS[dataset]
        self.radar = dataset == "sevir-lr"
        self.steps = self.domain.inputs + self.domain.leads
        i = ("train", "val", "test").index(split)
        start, end = (datetime.strptime(s, "%Y-%m") for s in self.domain.dates[i:i + 2])
        folder = Path(root) / dataset
        if self.radar:
            self.data = radar_data(folder, start, end, self.domain)
        else:
            self.data = hourly_data(folder, start, end, self.domain.size)
        if len(self) == 0:
            raise ValueError(dataset, split)
        if split == "train":
            statistics = fit_statistics(self.data, self.radar)
        elif statistics is None:
            raise ValueError(split)
        self.statistics = Statistics(*statistics)

    def __len__(self):
        return len(self.data) if self.radar else max(0, len(self.data) - self.steps + 1)

    def __getitem__(self, index):
        frames = self.data[index] if self.radar else self.data[index:index + self.steps]
        n = self.domain.inputs
        mean, std, threshold = self.statistics
        x = frames[:n].astype(np.float32)
        x -= mean
        x /= std
        y = (frames[n:] >= threshold).astype(np.float32)
        return torch.from_numpy(x), torch.from_numpy(y)
