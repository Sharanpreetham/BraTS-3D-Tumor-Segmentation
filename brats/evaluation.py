"""Full-volume inference and the standard BraTS region metrics."""

import itertools

import numpy as np
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt

# Classes after remapping: 1 necrotic core, 2 oedema, 3 enhancing tumour.
REGIONS = {"WT": (1, 2, 3), "TC": (1, 3), "ET": (3,)}
# BraTS penalty when exactly one of the masks is empty: the diagonal of a 240 x 240 x 155 volume.
MISSED_HD95 = 373.13


def dice(prediction: np.ndarray, truth: np.ndarray) -> float:
    total = prediction.sum() + truth.sum()
    # Both empty is correct. This matters for ET, which some patients do not have.
    return 1.0 if total == 0 else float(2 * (prediction & truth).sum() / total)


def hd95(prediction: np.ndarray, truth: np.ndarray) -> float:
    """95th percentile of surface distances, in mm (BraTS voxels are 1 mm)."""
    if not prediction.any() and not truth.any():
        return 0.0
    if not prediction.any() or not truth.any():
        return MISSED_HD95
    # Work inside the joint bounding box, padded so that erosion sees background at the edge.
    box = tuple(slice(axis.min(), axis.max() + 1) for axis in np.where(prediction | truth))
    masks = [np.pad(mask[box], 1) for mask in (prediction, truth)]
    surfaces = [mask & ~binary_erosion(mask) for mask in masks]
    first = distance_transform_edt(~surfaces[1])[surfaces[0]]
    second = distance_transform_edt(~surfaces[0])[surfaces[1]]
    return float(max(np.percentile(first, 95), np.percentile(second, 95)))


def remove_small_enhancing(prediction: np.ndarray, cutoff: int) -> np.ndarray:
    """Relabel enhancing tumour as necrotic core when the whole scan has fewer than `cutoff` voxels.

    Both classes belong to TC and WT, so only the ET score can change.
    """
    enhancing = prediction == 3
    return np.where(enhancing, 1, prediction).astype(prediction.dtype) if enhancing.sum() < cutoff else prediction


def score(prediction: np.ndarray, truth: np.ndarray, distances: bool = True) -> dict[str, float]:
    result = {}
    for region, classes in REGIONS.items():
        p, t = np.isin(prediction, classes), np.isin(truth, classes)
        result[f"dice_{region}"] = dice(p, t)
        if distances:
            result[f"hd95_{region}"] = hd95(p, t)
    return result


@torch.no_grad()
def predict_volume(model, image: np.ndarray, patch: int, device, overlap: float = .5) -> np.ndarray:
    """Slide a window over the whole volume and blend overlapping logits.

    Predictions near a patch edge lack context, so a Gaussian weights the centre more.
    """
    shape = image.shape[1:]
    padded = [max(size, patch) for size in shape]
    volume = np.zeros((image.shape[0], *padded), dtype=np.float32)
    volume[(slice(None), *(slice(size) for size in shape))] = image
    volume = torch.from_numpy(volume)
    line = torch.exp(-.5 * ((torch.arange(patch) - (patch - 1) / 2) / (patch / 8)) ** 2)
    weight = torch.einsum("i,j,k->ijk", line, line, line).clamp_min(1e-3).to(device)
    step = max(int(patch * (1 - overlap)), 1)
    starts = [sorted({*range(0, size - patch, step), size - patch}) for size in padded]
    logits = None
    amp = torch.device(device).type == "cuda"
    for corner in itertools.product(*starts):
        box = (slice(None), *(slice(start, start + patch) for start in corner))
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            output = model(volume[box][None].to(device))[0]
        if logits is None:
            logits = torch.zeros((output.shape[0], *padded), device=device)
        logits[box] += output.float() * weight
    # Every class at a voxel has the same total weight, so argmax needs no division.
    return logits.argmax(0).cpu().numpy()[tuple(slice(size) for size in shape)].astype(np.uint8)


def summarize(rows: list[dict], seed: int = 0, rounds: int = 10_000) -> dict:
    """Mean, median and a 95% bootstrap interval that resamples patients, not patches."""
    rng = np.random.default_rng(seed)
    result = {}
    for key in [key for key in rows[0] if key != "patient"]:
        values = np.array([row[key] for row in rows])
        means = values[rng.integers(len(values), size=(rounds, len(values)))].mean(1)
        low, high = np.percentile(means, [2.5, 97.5])
        result[key] = {"mean": round(float(values.mean()), 4), "median": round(float(np.median(values)), 4),
                       "ci95": [round(float(low), 4), round(float(high), 4)]}
    return result
