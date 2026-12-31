"""Score the selected checkpoint on the held-out test patients, using full volumes."""

import argparse
import json
from pathlib import Path

import torch

from brats.data import find_cases, load_case
from brats.evaluation import predict_volume, remove_small_enhancing, score, summarize
from brats.model import UNet3D


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run", type=Path, default=Path("runs/unet"))
    parser.add_argument("--no-cleanup", action="store_true", help="score without running tune_cleanup.py first")
    args = parser.parse_args()
    # Settle the clean-up before any test patient is opened.
    tuned = args.run / "cleanup.json"
    if not args.no_cleanup and not tuned.exists():
        raise SystemExit("Run tune_cleanup.py first, or pass --no-cleanup.")
    cleanup = {"cutoff": 0} if args.no_cleanup else json.loads(tuned.read_text())
    split = json.loads((args.run / "split.json").read_text())
    if set(split["test"]) & (set(split["train"]) | set(split["val"])):
        raise SystemExit("A test patient is also in the training or validation split.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(args.run / "best.pt", map_location=device, weights_only=True)
    if cleanup.get("checkpoint_epoch", state["epoch"]) != state["epoch"]:
        raise SystemExit("cleanup.json was tuned on a different checkpoint.")
    model = UNet3D(widths=tuple(state["widths"])).to(device).eval()
    model.load_state_dict(state["model"])
    cases = find_cases(args.data_root)
    rows, raw_rows = [], []
    for name in split["test"]:
        image, mask = load_case(cases[name])
        raw = predict_volume(model, image, state["patch"], device)
        raw_rows.append({"patient": name, **score(raw, mask)})
        rows.append({"patient": name, **score(remove_small_enhancing(raw, cleanup["cutoff"]), mask)})
        print(name, {key: round(value, 3) for key, value in rows[-1].items() if key != "patient"}, flush=True)
    summary = summarize(rows)
    (args.run / "test_results.json").write_text(json.dumps({
        "protocol": "patient-disjoint test split, full-volume sliding window, checkpoint chosen on validation",
        "test_patients": len(rows), "checkpoint_epoch": state["epoch"], "cleanup_cutoff": cleanup["cutoff"],
        "summary": summary, "summary_without_cleanup": summarize(raw_rows),
        "patients": rows, "patients_without_cleanup": raw_rows,
    }, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
