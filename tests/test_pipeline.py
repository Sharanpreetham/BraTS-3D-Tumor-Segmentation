"""Checks on synthetic scans. No patient data is needed."""

import json
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch

from brats.data import PatchDataset, augment_intensity, cache_cases, find_cases, load_case, remap_labels, split_patients
from brats.evaluation import MISSED_HD95, dice, hd95, predict_volume, remove_small_enhancing, score
from brats.model import DiceCELoss, UNet3D
from tune_cleanup import CUTOFFS, choose, cleaned_dice

ROOT = Path(__file__).resolve().parents[1]


def write_case(root, number, size=40):
    """A bright nested sphere, so a small model can learn it."""
    name = f"BraTS20_Training_{number:03d}"
    (root / name).mkdir(parents=True)
    rng = np.random.default_rng(number)
    grid = np.stack(np.meshgrid(*[np.arange(size)] * 3, indexing="ij"))
    distance = np.linalg.norm(grid - rng.integers(16, 24, 3)[:, None, None, None], axis=0)
    mask = np.zeros((size,) * 3, np.uint8)
    for radius, label in ((10, 2), (7, 4), (4, 1)):
        mask[distance < radius] = label
    brain = np.linalg.norm(grid - size / 2, axis=0) < size / 2 - 2
    for channel, kind in enumerate(("t1", "t1ce", "t2", "flair")):
        image = (100 + 40 * mask * (channel + 1) + rng.normal(0, 5, mask.shape)) * brain
        nib.save(nib.Nifti1Image(image.astype(np.float32), np.eye(4)), root / name / f"{name}_{kind}.nii")
    nib.save(nib.Nifti1Image(mask, np.eye(4)), root / name / f"{name}_seg.nii")
    return name


def test_label_four_becomes_class_three():
    assert remap_labels(np.array([0, 1, 2, 4])).tolist() == [0, 1, 2, 3]
    with pytest.raises(ValueError):
        remap_labels(np.array([3]))


def test_split_is_disjoint_complete_and_stratified():
    names = [f"p{i:03d}" for i in range(369)]
    grades = {name: "HGG" if i < 293 else "LGG" for i, name in enumerate(names)}
    split = split_patients(names, 0, grades)
    assert sorted(sum(split.values(), [])) == names
    assert [len(split[key]) for key in ("train", "val", "test")] == [259, 55, 55]
    assert sum(grades[name] == "LGG" for name in split["test"]) == 11
    assert split == split_patients(names[::-1], 0, grades)


def test_misnamed_mask_and_crop(tmp_path):
    name = write_case(tmp_path, 355)
    _, before = load_case(tmp_path / name)
    (tmp_path / name / f"{name}_seg.nii").rename(tmp_path / name / "W39_1998.09.19_Segm.nii")
    image, after = load_case(tmp_path / name)
    assert (before == after).all() and image.shape[1:] == after.shape and set(np.unique(after)) == {0, 1, 2, 3}
    raw = np.asarray(nib.load(tmp_path / name / "W39_1998.09.19_Segm.nii").dataobj)
    assert (raw > 0).sum() == (after > 0).sum()


def test_patches_keep_image_and_mask_aligned(tmp_path):
    write_case(tmp_path / "raw", 1)
    cache_cases(find_cases(tmp_path / "raw"), tmp_path / "cache")
    dataset = PatchDataset(tmp_path / "cache", ["BraTS20_Training_001"], 16, per_patient=12)
    for i in range(len(dataset)):
        image, mask = dataset[i]
        assert image.shape == (4, 16, 16, 16) and mask.shape == (16, 16, 16)
        if (mask == 3).any() and (mask == 0).any():
            assert image[3][mask == 3].min() > image[3][mask == 0].max()


def test_intensity_augmentation_leaves_background_and_source_alone():
    torch.manual_seed(0)
    image = np.random.default_rng(0).normal(size=(4, 8, 8, 8)).astype(np.float32)
    image[:, :2] = 0
    before = image.copy()
    # 0.1 is below both probabilities, so every change is applied.
    result = augment_intensity(image, lambda low, high: low + .1 * (high - low))
    assert (image == before).all() and (result[:, :2] == 0).all()
    assert result.dtype == np.float32 and (result[:, 2:] != before[:, 2:]).mean() > .99


def test_parallel_cache_equals_serial_cache(tmp_path):
    for number in range(3):
        write_case(tmp_path / "raw", number)
    cases = find_cases(tmp_path / "raw")
    cache_cases(cases, tmp_path / "serial")
    cache_cases(cases, tmp_path / "parallel", workers=2)
    files = sorted(path.name for path in (tmp_path / "serial").iterdir())
    assert files == sorted(path.name for path in (tmp_path / "parallel").iterdir()) and len(files) == 6
    assert all((tmp_path / "serial" / f).read_bytes() == (tmp_path / "parallel" / f).read_bytes() for f in files)


def test_metrics_on_known_shapes():
    cube = np.zeros((20, 20, 20), bool)
    cube[5:10, 5:10, 5:10] = True
    shifted = np.roll(cube, 3, axis=0)
    empty = np.zeros_like(cube)
    assert dice(cube, cube) == 1 and hd95(cube, cube) == 0
    assert dice(cube, shifted) == pytest.approx(.4) and hd95(cube, shifted) == 3
    assert dice(empty, empty) == 1 and hd95(empty, empty) == 0
    assert dice(cube, empty) == 0 and hd95(cube, empty) == MISSED_HD95
    # Core missed entirely: whole tumour stays perfect, so WT alone would hide the error.
    assert score(np.where(cube, 2, 0), np.where(cube, 3, 0), False) == {"dice_WT": 1, "dice_TC": 0, "dice_ET": 0}


def test_cleanup_counts_match_real_masks():
    # tune_cleanup.py works from voxel counts. It must agree with editing and rescoring the masks.
    rng = np.random.default_rng(0)
    for enhancing in (0, 30, 150):
        truth, prediction = rng.integers(0, 3, (2, 12, 12, 12)).astype(np.uint8)
        truth.flat[:enhancing] = 3
        prediction.flat[10:70] = 3
        raw = score(prediction, truth, False)
        row = {**raw, "et_predicted": int((prediction == 3).sum()), "et_true": int((truth == 3).sum())}
        for cutoff in CUTOFFS:
            after = score(remove_small_enhancing(prediction, cutoff), truth, False)
            assert after == {**raw, "dice_ET": cleaned_dice(row, cutoff)}


def test_cleanup_is_kept_only_when_it_generalises():
    real = [{"et_predicted": 5000, "et_true": 5000, "dice_ET": .8}] * 20
    stray = {"et_predicted": 40, "et_true": 0, "dice_ET": 0.}
    small = {"et_predicted": 40, "et_true": 60, "dice_ET": .7}
    kept = choose(real + [stray] * 3)
    assert kept["adopted"] and kept["cutoff"] == 50 and kept["dice_ET_leave_one_out"] > kept["dice_ET_before"]
    # One patient alone cannot justify a cutoff: the others would not have picked it.
    alone = choose(real + [stray])
    assert alone["best_cutoff"] == 50 and not alone["adopted"] and alone["cutoff"] == 0
    assert choose(real + [small] * 3)["cutoff"] == 0


def test_sliding_window_matches_voxelwise_model():
    class Threshold(torch.nn.Module):
        def forward(self, x):
            return torch.stack([-x[:, 0], x[:, 0], x[:, 0] * 0 - 9, x[:, 0] * 0 - 9], 1)
    for shape in ((37, 20, 50), (10, 33, 16)):
        image = np.random.default_rng(0).normal(size=(4, *shape)).astype(np.float32)
        assert (predict_volume(Threshold(), image, 16, "cpu") == (image[0] > 0)).all()


def test_loss_prefers_the_right_answer():
    target = torch.randint(0, 4, (1, 8, 8, 8))
    right = torch.nn.functional.one_hot(target, 4).movedim(-1, 1).float() * 20
    loss = DiceCELoss()
    assert loss(right, target) < .01 < 1 < loss(-right, target)
    assert UNet3D(widths=(4, 8, 16, 32))(torch.zeros(1, 4, 16, 16, 16)).shape == (1, 4, 16, 16, 16)


def test_train_resume_and_evaluate(tmp_path):
    for number in range(14):
        write_case(tmp_path / "raw", number)
    run = tmp_path / "run"
    common = ["--data-root", str(tmp_path / "raw"), "--run", str(run)]
    train = [sys.executable, "train.py", *common, "--cache", str(tmp_path / "cache"), "--patch", "32", "--width", "4",
             "--workers", "0", "--lr", "0.01", "--validate-every", "5"]
    subprocess.run([*train, "--prepare-only"], cwd=ROOT, check=True)
    assert not (run / "last.pt").exists() and len(list((tmp_path / "cache").glob("*_seg.npy"))) == 12
    subprocess.run([*train, "--epochs", "5", "--augment"], cwd=ROOT, check=True)
    subprocess.run([*train, "--epochs", "15"], cwd=ROOT, check=True)
    split = json.loads((run / "split.json").read_text())
    # Training must not have touched a test patient.
    assert not any((tmp_path / "cache" / f"{name}_seg.npy").exists() for name in split["test"])
    assert [entry["epoch"] for entry in json.loads((run / "history.json").read_text())] == list(range(1, 16))
    evaluate = [sys.executable, "evaluate.py", *common]
    assert subprocess.run(evaluate, cwd=ROOT).returncode != 0 and not (run / "test_results.json").exists()
    subprocess.run([sys.executable, "tune_cleanup.py", *common], cwd=ROOT, check=True)
    tuned = json.loads((run / "cleanup.json").read_text())
    assert [row["patient"] for row in tuned["patients"]] == split["val"]
    subprocess.run(evaluate, cwd=ROOT, check=True)
    results = json.loads((run / "test_results.json").read_text())
    assert [row["patient"] for row in results["patients"]] == split["test"]
    assert results["summary"]["dice_WT"]["mean"] > .8
