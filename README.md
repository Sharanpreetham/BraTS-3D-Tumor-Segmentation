# BraTS: 3D brain tumour segmentation

![Schematic of four MRI modalities entering a 3D U-Net](docs/cover.png)

A PyTorch 3D U-Net that segments brain tumours from four MRI sequences. It trains, selects and tests on separate patients, and scores whole volumes with the standard BraTS regions.

> **Status:** both recipes are trained on BraTS 2020. On the 55 validation patients, `baseline` reached a mean Dice of 0.855 (WT 0.910, TC 0.876, ET 0.779) and `large` 0.837, so `baseline` goes forward. These patients also chose the checkpoint, so the scores are optimistic. The test patients have not been scored yet. The earlier 0.716 Dice came from training patches and is explained in [legacy](legacy/README.md).

## Protocol

| Step | Choice | Why |
| --- | --- | --- |
| Split | 70/15/15 by patient, stratified by tumour grade, fixed seed | Splitting patches would put the same patient on both sides |
| Labels | {0, 1, 2, 4} mapped to {0, 1, 2, 3} | Without this the loss never sees enhancing tumour |
| Normalisation | Z-score per scan and per sequence, inside the brain | Uses no statistics from other patients |
| Recipes | `baseline`: 96³ patches, flips. `large`: 128³ patches, flips and intensity changes | Two candidates on one split; validation patients decide between them |
| Selection | Best mean validation Dice over WT, TC and ET | Test patients are never opened during training |
| Inference | Overlapping windows over the full volume, Gaussian blending | Empty tissue counts, so false positives cost score |
| Clean-up | Enhancing tumour below a voxel cutoff becomes necrotic core. The cutoff is tuned on validation patients and dropped if it fails leave-one-out | Some patients have no enhancing tumour, and a few stray voxels turn a Dice of 1 into 0 |
| Metrics | Dice and HD95 for whole tumour, tumour core and enhancing tumour | Matches how BraTS results are reported |
| Uncertainty | 95% bootstrap interval over patients | Patches from one patient are not independent |

If a region is empty in both masks, Dice is 1 and HD95 is 0. If only one is empty, Dice is 0 and HD95 is 373.13 mm, the BraTS penalty.

## Model

A four-level U-Net (32, 64, 128, 256 channels) with instance normalisation, trained on 96³ or 128³ patches in mixed precision. The loss is cross-entropy plus soft Dice over the three tumour classes. For an input of shape `(B, 4, 96, 96, 96)`, the bottleneck is `(B, 256, 12, 12, 12)` and the output is `(B, 4, 96, 96, 96)` logits.

```mermaid
flowchart LR
    A[T1 / T1ce / T2 / FLAIR] --> B[Crop to brain and z-score]
    B --> C[Patient split]
    C -->|train| D[Patches, 3D U-Net]
    C -->|validation| E[Full volumes, choose checkpoint]
    D --> E
    C -->|test, once| F[Full volumes, Dice and HD95]
    E --> F
```

## Run it

On Kaggle, import [`kaggle.ipynb`](kaggle.ipynb), choose GPU T4 x2 and turn on internet. It trains both recipes at once, one per GPU. Then import [`kaggle_cleanup.ipynb`](kaggle_cleanup.ipynb), which tunes the clean-up and scores the test patients once. Locally:

```shell
python -m pip install -r requirements.txt
python -m pytest -q
python train.py --data-root /path/to/MICCAI_BraTS2020_TrainingData
python tune_cleanup.py --data-root /path/to/MICCAI_BraTS2020_TrainingData
python evaluate.py --data-root /path/to/MICCAI_BraTS2020_TrainingData
```

`train.py` stops cleanly before a session limit and continues when you run it again. `evaluate.py` writes per-patient scores to `runs/unet/test_results.json`. Get the data through the [official BraTS 2020 page](https://www.med.upenn.edu/cbica/brats2020/data.html). It is not included.

## Limits

- The test patients come from the same cohort as the training patients. This does not measure performance on scans from another hospital.
- One split and one seed. The interval covers which patients were drawn for the test, not variation between training runs.
- This is not an official BraTS challenge submission, so scores are not directly comparable with the leaderboard.
- Research and learning project, not a clinical tool.
