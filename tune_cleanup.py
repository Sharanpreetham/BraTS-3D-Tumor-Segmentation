"""Choose the enhancing-tumour clean-up cutoff on validation patients. No training.

Some patients have no enhancing tumour. A few stray voxels then turn an ET Dice of 1 into 0.
The clean-up relabels ET as necrotic core when a scan has fewer ET voxels than the cutoff.
This script never opens a test patient. Run it before evaluate.py.
"""

import argparse
import json
from pathlib import Path

import torch

from brats.data import find_cases, load_case
from brats.evaluation import predict_volume, score
from brats.model import UNet3D

# Fixed before looking at any result. BraTS voxels are 1 mm^3, so 1000 voxels is 1 ml.
CUTOFFS = (0, 25, 50, 100, 200, 300, 500, 750, 1000)


def cleaned_dice(row: dict, cutoff: int) -> float:
    """ET Dice after the clean-up, from the voxel counts. WT and TC never change."""
    if row["et_predicted"] >= cutoff:
        return row["dice_ET"]
    return float(row["et_true"] == 0)


def best_cutoff(rows: list[dict]) -> int:
    """The cutoff with the best mean ET Dice. On a tie, the smallest, which changes least."""
    return max(CUTOFFS, key=lambda cutoff: (round(sum(cleaned_dice(row, cutoff) for row in rows), 9), -cutoff))


def choose(rows: list[dict]) -> dict:
    """Pick a cutoff, and keep it only if it also helps patients that did not pick it.

    The best of several cutoffs always looks at least as good as none on the patients used to
    pick it. So each patient is also scored with the cutoff picked from all the others.
    """
    before = sum(row["dice_ET"] for row in rows) / len(rows)
    best = best_cutoff(rows)
    held_out = sum(cleaned_dice(row, best_cutoff(rows[:i] + rows[i + 1:])) for i, row in enumerate(rows)) / len(rows)
    adopted = best > 0 and held_out > before
    return {
        "cutoff": best if adopted else 0, "best_cutoff": best, "adopted": adopted, "dice_ET_before": before,
        "dice_ET_after": sum(cleaned_dice(row, best) for row in rows) / len(rows),
        "dice_ET_leave_one_out": held_out,
        "curve": {str(cutoff): sum(cleaned_dice(row, cutoff) for row in rows) / len(rows) for cutoff in CUTOFFS},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run", type=Path, default=Path("runs/unet"))
    args = parser.parse_args()
    if (args.run / "test_results.json").exists():
        raise SystemExit("The test patients are already scored for this run. It is too late to tune.")
    split = json.loads((args.run / "split.json").read_text())
    if set(split["val"]) & (set(split["train"]) | set(split["test"])):
        raise SystemExit("A validation patient is also in the training or test split.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(args.run / "best.pt", map_location=device, weights_only=True)
    model = UNet3D(widths=tuple(state["widths"])).to(device).eval()
    model.load_state_dict(state["model"])
    cases = find_cases(args.data_root)
    rows = []
    for name in split["val"]:
        image, mask = load_case(cases[name])
        prediction = predict_volume(model, image, state["patch"], device)
        rows.append({"patient": name, "et_predicted": int((prediction == 3).sum()), "et_true": int((mask == 3).sum()),
                     **score(prediction, mask, distances=False)})
        print({key: round(value, 3) if isinstance(value, float) else value for key, value in rows[-1].items()},
              flush=True)

    mean = sum(row[f"dice_{region}"] for row in rows for region in ("WT", "TC", "ET")) / 3 / len(rows)
    print(f"\nMean validation Dice {mean:.4f}. Training recorded {state['val_dice']:.4f}.")
    if abs(mean - state["val_dice"]) > .01:
        raise SystemExit("These should match. The weights, split or data are not the ones from training.")
    result = choose(rows)
    print(f"\n{sum(row['et_true'] == 0 for row in rows)} of {len(rows)} patients have no enhancing tumour.")
    print("Cutoff (voxels)  mean ET Dice  lost  fixed")
    for cutoff in CUTOFFS:
        removed = [row for row in rows if 0 < row["et_predicted"] < cutoff]
        lost = sum(row["et_true"] > 0 for row in removed)
        print(f"{cutoff:15}  {result['curve'][str(cutoff)]:12.4f}  {lost:4}  {len(removed) - lost:5}")
    print("lost: patients whose real enhancing tumour was removed. fixed: patients whose false one was removed.")
    print(f"\nBest cutoff {result['best_cutoff']}: ET Dice {result['dice_ET_before']:.4f} before,"
          f" {result['dice_ET_after']:.4f} after, {result['dice_ET_leave_one_out']:.4f} leave-one-out.")
    print(f"KEEP the clean-up with cutoff {result['cutoff']}." if result["adopted"]
          else "DROP the clean-up. It does not help patients that were not used to pick it.")
    (args.run / "cleanup.json").write_text(json.dumps(
        {**result, "checkpoint_epoch": state["epoch"], "validation_patients": len(rows), "patients": rows}, indent=1))


if __name__ == "__main__":
    main()
