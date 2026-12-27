# The first version (April 2026)

Kept so the original 0.716 figure can be traced. Use the code in the parent folder instead.

`evaluate.py` averages binary whole-tumour Dice over sampled 64³ patches that contain tumour, from the training cohort. It is not a held-out score. Two problems led to the rewrite:

- `dataset.py` leaves BraTS label 4 as 4, while `loss.py` compares against classes 0 to 3. The loss therefore never received an enhancing-tumour target.
- `training.py` is a one-patient check. The script that produced the checkpoint is not in this repository.

```shell
cd legacy
python -m unittest -v test_legacy
python evaluate.py --data-root /path/to/MICCAI_BraTS2020_TrainingData --seed 42 --patients 20
```
