# BraTS: 3D brain tumor segmentation

![Schematic of four MRI modalities entering a 3D U-Net](docs/cover.png)

**Four MRI channels. Volumetric patches. A transparent evaluation story.**

An educational PyTorch implementation of a 3D U-Net for tumor-region segmentation. The repository includes a four-channel data loader, model, Dice loss, checkpoint, evaluation script and saved visual examples.

![Saved MRI, prediction and reference-mask comparison](assets/ai_prediction.png)

**[Explore the prediction gallery](docs/index.html)** · **[Inspect the model](model.py)** · **[Inspect evaluation](evaluate.py)**

Download the repository and open `docs/index.html` for the browser gallery. It displays the existing saved figures; it does not run inference or upload MRI data.

## Result, with its scope

The historical project reports **approximately 0.716 whole-tumor Dice on sampled, tumor-containing patches from the training cohort**. This is an **in-sample result**, not held-out patient performance or a BraTS challenge score.

The supplied evaluation selects up to 20 patient folders, samples three 64³ patches per patient and excludes patches with fewer than 50 foreground voxels. It averages the binary foreground Dice of the retained patches. Tumor-aware patch sampling and exclusion of mostly empty patches affect the result; a patch average is not a full-volume patient average. The original unseeded run is not exactly reproducible from the reported number alone.

The current script accepts a seed, sorts patient discovery, and writes patient IDs, per-patch scores, skip counts and protocol settings to JSON. This improves traceability without changing the historical result into a valid holdout benchmark.

## Pipeline

```mermaid
flowchart LR
    A[T1 / T1ce / T2 / FLAIR] --> B[Per-modality normalization]
    B --> C[64 x 64 x 64 patches]
    C --> D[3D U-Net with skip connections]
    D --> E[Four output channels]
    E --> F[Binary foreground Dice on sampled patches]
```

Input channels are ordered **T1, T1ce, T2, FLAIR**, matching `dataset.py`. The network has two downsampling stages, a bottleneck, transposed-convolution upsampling and skip connections.

## Run evaluation

Use Python 3.12 and obtain the [BraTS 2020 dataset through its official access process](https://www.med.upenn.edu/cbica/brats2020/data.html). Patient data is not included.

```shell
python -m pip install -r requirements.txt
python -m unittest -v
python evaluate.py --data-root /path/to/MICCAI_BraTS2020_TrainingData --seed 42 --patients 20 --output evaluation.json
```

The default checkpoint is `brats_latest_4ch.pth`. A CPU is supported for evaluation; 3D inference is slower without a GPU. `--help` lists the options. A missing dataset produces a clear error.

## What still needs work

- A patient-disjoint train/validation/test protocol and full-volume evaluation are needed before claiming generalization.
- `training.py` is the original one-patient plumbing test, not a reproducible 100-epoch training recipe. The checkpoint's full training provenance is not included.
- BraTS source labels include 4, while the supplied four-channel loss compares class indices 0–3. The original data loader does not remap label 4. Resolve label mapping and checkpoint provenance before retraining or claiming tumor-subregion performance. Binary foreground Dice does not validate those class semantics.
- Saved images are qualitative examples. They do not establish specificity or prove an absence of false positives.

This is a research/learning project, not a clinical diagnostic system.
