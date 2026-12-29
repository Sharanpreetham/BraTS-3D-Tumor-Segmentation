"""Find BraTS 2020 cases, preprocess them once, and sample training patches."""

import csv
import os
import random
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset

MODALITIES = ("t1", "t1ce", "t2", "flair")


def find_cases(root: Path) -> dict[str, Path]:
    cases = {path.name: path for path in sorted(root.rglob("BraTS20_Training_*")) if path.is_dir()}
    if not cases:
        raise FileNotFoundError(f"No BraTS20_Training_* folders under {root}")
    return cases


def volume_path(folder: Path, kind: str) -> Path:
    for suffix in (".nii", ".nii.gz"):
        path = folder / f"{folder.name}_{kind}{suffix}"
        if path.exists():
            return path
    # Case 355 ships with its mask under the original site name, "..._Segm.nii".
    if kind == "seg":
        renamed = sorted(folder.glob("*[Ss]egm.nii*"))
        if len(renamed) == 1:
            return renamed[0]
    raise FileNotFoundError(f"{folder.name} has no {kind} volume")


def remap_labels(mask: np.ndarray) -> np.ndarray:
    """Map BraTS labels {0, 1, 2, 4} to contiguous classes {0, 1, 2, 3}.

    A loss that compares against class index 3 never sees enhancing tumour without this.
    """
    unexpected = set(np.unique(mask).astype(int)) - {0, 1, 2, 4}
    if unexpected:
        raise ValueError(f"Unexpected segmentation labels: {sorted(unexpected)}")
    result = mask.astype(np.uint8)
    result[result == 4] = 3
    return result


def load_case(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return a z-scored image (4, X, Y, Z) and mask (X, Y, Z), cropped to the brain."""
    image = np.stack([
        np.asarray(nib.load(volume_path(folder, name)).dataobj, dtype=np.float32) for name in MODALITIES
    ])
    mask = remap_labels(np.asarray(nib.load(volume_path(folder, "seg")).dataobj))
    brain = (image != 0).any(axis=0)
    # Statistics come from this scan alone, so nothing leaks between patients.
    for channel in image:
        voxels = channel[brain]
        channel[brain] = (voxels - voxels.mean()) / (voxels.std() + 1e-8)
    # Keep any labelled voxel inside the crop: cropping must never remove tumour from the score.
    occupied = np.where(brain | (mask > 0))
    box = tuple(slice(axis.min(), axis.max() + 1) for axis in occupied)
    return image[(slice(None), *box)], mask[box]


def cache_case(name: str, folder: Path, cache: Path) -> None:
    image, mask = load_case(folder)
    # The mask is written last, so it marks a finished case. Write then rename, so a
    # second training process that shares the cache never reads half a file.
    for kind, array in (("img", image.astype(np.float16)), ("seg", mask)):
        temporary = cache / f"{name}_{kind}.{os.getpid()}.tmp"
        with temporary.open("wb") as handle:
            np.save(handle, array)
        temporary.replace(cache / f"{name}_{kind}.npy")


def cache_cases(cases: dict[str, Path], cache: Path, workers: int = 0) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    missing = [(name, folder) for name, folder in cases.items() if not (cache / f"{name}_seg.npy").exists()]
    if workers < 2 or len(missing) < 2:
        for name, folder in missing:
            cache_case(name, folder, cache)
        return
    # Spawn: torch is already running threads here, and forking them can deadlock.
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        for job in [pool.submit(cache_case, name, folder, cache) for name, folder in missing]:
            job.result()  # Raises here if a scan could not be read.


def load_cached(cache: Path, name: str, mmap: bool = False):
    mode = "r" if mmap else None
    return np.load(cache / f"{name}_img.npy", mmap_mode=mode), np.load(cache / f"{name}_seg.npy", mmap_mode=mode)


def split_patients(names: list[str], seed: int, grades: dict[str, str] | None = None) -> dict[str, list[str]]:
    """70/15/15 split of patients, stratified by tumour grade when it is known.

    BraTS 2020 has one scan per case ID, so splitting IDs splits patients. Patches are
    sampled later, inside one split, so one patient cannot appear on both sides.
    """
    groups: dict[str, list[str]] = {}
    for name in sorted(names):
        groups.setdefault((grades or {}).get(name, "unknown"), []).append(name)
    split = {"train": [], "val": [], "test": []}
    rng = random.Random(seed)
    for _, members in sorted(groups.items()):
        rng.shuffle(members)
        held_out = round(len(members) * .15)
        split["test"] += members[:held_out]
        split["val"] += members[held_out:2 * held_out]
        split["train"] += members[2 * held_out:]
    return {key: sorted(value) for key, value in split.items()}


def read_grades(root: Path) -> dict[str, str]:
    files = sorted(root.rglob("name_mapping.csv"))
    if not files:
        return {}
    with files[0].open(newline="") as handle:
        return {row["BraTS_2020_subject_ID"]: row["Grade"] for row in csv.DictReader(handle)}


def augment_intensity(image: np.ndarray, uniform) -> np.ndarray:
    """Vary contrast, brightness and noise separately for each sequence, inside the brain.

    MRI intensities have no fixed unit, and scanners differ. Background stays exactly 0, as
    it is at test time. `uniform(low, high)` returns one random number.
    """
    result = image.copy()
    for channel in result:
        brain = channel != 0
        if uniform(0, 1) < .5:
            channel[brain] = channel[brain] * uniform(.75, 1.25) + uniform(-.2, .2)
        if uniform(0, 1) < .15:
            noise = torch.randn(int(brain.sum())).numpy()
            channel[brain] += noise * uniform(0, .15)
    return result


class PatchDataset(Dataset):
    """Random crops: two thirds centred on a tumour voxel, one third anywhere, with flips."""

    def __init__(self, cache: Path, names: list[str], patch: int, per_patient: int = 2,
                 augment: bool = False):
        self.cache, self.names, self.patch, self.per_patient = cache, names, patch, per_patient
        self.augment = augment

    def __len__(self):
        return len(self.names) * self.per_patient

    def __getitem__(self, position):
        image, mask = load_cached(self.cache, self.names[position % len(self.names)], mmap=True)
        size = self.patch
        # torch's generator is seeded differently in every worker and epoch; numpy's global one is not.
        rand = lambda high: int(torch.randint(high, (1,)))
        centre = None
        if rand(3) < 2:
            tumour = np.flatnonzero(mask)
            if len(tumour):
                centre = np.unravel_index(tumour[rand(len(tumour))], mask.shape)
        starts = []
        for axis, length in enumerate(mask.shape):
            limit = max(length - size, 0)
            starts.append(rand(limit + 1) if centre is None else min(max(int(centre[axis]) - size // 2, 0), limit))
        box = tuple(slice(start, start + size) for start in starts)
        image = np.array(image[(slice(None), *box)], dtype=np.float32)
        mask = np.array(mask[box], dtype=np.int64)
        short = [(0, size - length) for length in mask.shape]
        image, mask = np.pad(image, [(0, 0), *short]), np.pad(mask, short)
        for axis in range(3):
            if rand(2):
                image, mask = np.flip(image, axis + 1), np.flip(mask, axis)
        if self.augment:
            image = augment_intensity(image, lambda low, high: low + (high - low) * float(torch.rand(1)))
        return torch.from_numpy(image.copy()), torch.from_numpy(mask.copy())
