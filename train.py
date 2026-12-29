"""Train on training patients and choose the checkpoint on validation patients.

This script never opens a test patient. evaluate.py does that, once, at the end.
"""

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from brats.data import PatchDataset, cache_cases, find_cases, load_cached, read_grades, split_patients
from brats.evaluation import predict_volume, score
from brats.model import DiceCELoss, UNet3D


def validate(model, cache, names, patch, device):
    model.eval()
    rows = []
    for name in names:
        image, mask = load_cached(cache, name)
        rows.append(score(predict_volume(model, image, patch, device), mask, distances=False))
    return {key: sum(row[key] for row in rows) / len(rows) for key in rows[0]}


def save(path, **state):
    # Write then rename, so an interrupted session cannot leave a broken checkpoint.
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("cache"), help="about 10 GB for all patients")
    parser.add_argument("--run", type=Path, default=Path("runs/unet"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patch", type=int, default=96, help="must be divisible by 8")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--validate-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-hours", type=float, default=11, help="stop cleanly before a session limit")
    parser.add_argument("--augment", action="store_true", help="also vary contrast, brightness and noise")
    parser.add_argument("--prepare-only", action="store_true", help="write the split and the cache, then stop")
    parser.add_argument("--limit", type=int, help="use only this many patients, for a quick check")
    args = parser.parse_args()
    if args.patch % 8:
        parser.error("--patch must be divisible by 8")
    started = time.time()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.run.mkdir(parents=True, exist_ok=True)

    cases = find_cases(args.data_root)
    if args.limit:
        cases = dict(list(cases.items())[:args.limit])
    split_file = args.run / "split.json"
    if split_file.exists():
        split = json.loads(split_file.read_text())
    else:
        split = split_patients(list(cases), args.seed, read_grades(args.data_root))
        split_file.write_text(json.dumps(split, indent=1))
    print({key: len(value) for key, value in split.items()}, "patients on", device)
    # Test patients are deliberately not cached here.
    cache_cases({name: cases[name] for name in split["train"] + split["val"]}, args.cache, args.workers)
    if args.prepare_only:
        print(f"Cache ready after {time.time() - started:.0f}s")
        return

    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    (args.run / "config.json").write_text(json.dumps(settings, indent=1))

    model = UNet3D(widths=tuple(args.width * 2 ** level for level in range(4))).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.PolynomialLR(optimizer, args.epochs, power=.9)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    criterion = DiceCELoss()
    epoch, best, history = 0, -1.0, []
    last = args.run / "last.pt"
    if last.exists():
        state = torch.load(last, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        scaler.load_state_dict(state["scaler"])
        epoch, best, history = state["epoch"], state["best"], state["history"]
        torch.manual_seed(args.seed + epoch)  # Otherwise a resumed run repeats its first patches.
        print("Resumed after epoch", epoch)

    loader = DataLoader(PatchDataset(args.cache, split["train"], args.patch, augment=args.augment),
                        batch_size=args.batch, shuffle=True, drop_last=True, num_workers=args.workers,
                        pin_memory=device.type == "cuda")
    slowest = 0.0
    while epoch < args.epochs and time.time() - started + slowest < args.max_hours * 3600:
        tick = time.time()
        model.train()
        total = torch.zeros((), device=device)
        for image, mask in loader:
            image, mask = image.to(device, non_blocking=True), mask.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(image)
            loss = criterion(logits, mask)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total += loss.detach()
        schedule.step()
        epoch += 1
        entry = {"epoch": epoch, "loss": total.item() / len(loader)}
        entry["train_seconds"] = time.time() - tick
        if epoch % args.validate_every == 0 or epoch == args.epochs:
            tock = time.time()
            entry.update(validate(model, args.cache, split["val"], args.patch, device))
            entry["val_seconds"] = time.time() - tock
            mean = sum(entry[f"dice_{region}"] for region in ("WT", "TC", "ET")) / 3
            if mean > best:
                best = mean
                save(args.run / "best.pt", model=model.state_dict(), widths=list(model.widths), patch=args.patch,
                     epoch=epoch, val_dice=mean, seed=args.seed)
        history.append(entry)
        slowest = max(slowest, time.time() - tick)
        print({key: round(value, 4) for key, value in entry.items()}, f"{time.time() - tick:.0f}s", flush=True)
        (args.run / "history.json").write_text(json.dumps(history, indent=1))
        save(last, model=model.state_dict(), optimizer=optimizer.state_dict(), schedule=schedule.state_dict(),
             scaler=scaler.state_dict(), epoch=epoch, best=best, history=history)
    print(f"Finished {epoch}/{args.epochs} epochs. Best validation mean Dice {best:.4f}.",
          "" if epoch >= args.epochs else "Run the same command again to continue.")


if __name__ == "__main__":
    main()
