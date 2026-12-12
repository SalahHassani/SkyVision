"""Tune an ImageNet ResNet-18 on labeled SkyVision PNGs and evaluate once."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

HERE = Path(__file__).resolve().parent
SEED = 42
CLASSES = list(range(7))
SIZE = 128
BATCH = 32


def load_data(root):
    with (root / "manifest.csv").open(newline="", encoding="utf-8-sig") as file:
        rows = [row for row in csv.DictReader(file) if row["split"] == "train"]
    labels = np.array([int(row["label"]) for row in rows])
    with (HERE / "train_clean.csv").open(newline="", encoding="utf-8-sig") as file:
        cleaned = {(r["image_id"], r["path"], int(r["label"])) for r in csv.DictReader(file)}
    if cleaned != {(r["image_id"], r["path"], int(r["label"])) for r in rows}:
        raise ValueError("The cleaned index differs from the labeled manifest.")
    images, hashes = [], []
    for row in rows:
        try:
            with Image.open(root / row["path"]) as source:
                image = source.convert("RGBA")
                hashes.append(hashlib.sha256(image.tobytes()).hexdigest())
                background = Image.new("RGBA", image.size, (124, 116, 104, 255))
                rgb = Image.alpha_composite(background, image).convert("RGB")
                images.append(rgb.resize((SIZE, SIZE), Image.Resampling.BILINEAR))
        except OSError as error:
            raise ValueError(f"Cannot decode {row['path']}") from error
    return rows, labels, images, hashes


def split_data(labels, hashes):
    indices = np.arange(len(labels))
    if len(set(hashes)) != len(hashes):
        folds = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEED)
        parts = [holdout for _, holdout in folds.split(indices, labels, hashes)]
        return np.concatenate(parts[:14]), np.concatenate(parts[14:17]), np.concatenate(parts[17:])
    train, held = train_test_split(indices, test_size=round(len(labels) * 0.30),
                                   stratify=labels, random_state=SEED)
    val, test = train_test_split(held, test_size=0.5, stratify=labels[held], random_state=SEED)
    return train, val, test


def extract(stem, images, indices, device, flip=False):
    selected = (ImageOps.mirror(images[i]) if flip else images[i] for i in indices)
    pixels = torch.from_numpy(np.stack([np.asarray(image) for image in selected]))
    mean = torch.tensor([.485, .456, .406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([.229, .224, .225], device=device).view(1, 3, 1, 1)
    with torch.inference_mode():
        maps = []
        for batch in pixels.split(BATCH):
            x = batch.to(device).permute(0, 3, 1, 2).float() / 255
            maps.append(stem((x - mean) / std).cpu())
    return torch.cat(maps).to(device)


def score(model, features, labels):
    model.eval()
    with torch.no_grad():
        predictions = torch.cat([model(x).argmax(1) for x in features.split(BATCH)]).cpu().numpy()
    return {
        "accuracy": accuracy_score(labels, predictions),
        "macro_f1": f1_score(labels, predictions, labels=CLASSES, average="macro", zero_division=0),
    }, predictions


def make_head(backbone, device):
    return nn.Sequential(backbone.layer4, backbone.avgpool, nn.Flatten(), nn.Linear(512, 7)).to(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE.parent / "skyclass-dataset")
    parser.add_argument("--weights", type=Path, help="Local ImageNet ResNet-18 weights")
    args = parser.parse_args()
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows, labels, images, hashes = load_data(args.data)
    train, val, test = split_data(labels, hashes)
    splits = {"train": train, "validation": val, "test": test}
    print(f"{device} split sizes: {[(name, len(ids)) for name, ids in splits.items()]}", flush=True)

    backbone = resnet18(weights=None if args.weights else ResNet18_Weights.DEFAULT)
    if args.weights:
        backbone.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    stem = nn.Sequential(*list(backbone.children())[:7]).to(device).eval()
    model = make_head(backbone, device)
    initial_block = {key: value.detach().clone() for key, value in model[0].state_dict().items()}
    training = torch.cat([extract(stem, images, train, device),
                          extract(stem, images, train, device, flip=True)])
    targets = torch.tensor(np.tile(labels[train], 2), device=device)
    validation = extract(stem, images, val, device)
    counts = np.bincount(labels[train], minlength=7)
    weights = torch.tensor(np.sqrt(counts.max() / counts), dtype=torch.float32, device=device)

    trials = []
    best_key = (-1, -1)
    for tune_block, rate, decay, weighted, epochs in [
        (False, .003, .001, False, 10),
        (False, .001, .01, True, 10),
        (True, .0003, .01, True, 6),
        (True, .0001, .001, False, 6),
    ]:
        torch.manual_seed(SEED)
        model[0].load_state_dict(initial_block)
        model[0].requires_grad_(tune_block)
        model[-1].reset_parameters()
        groups = [{"params": model[-1].parameters(), "lr": rate}]
        if tune_block:
            groups.append({"params": model[0].parameters(), "lr": rate / 3})
        optimizer = torch.optim.AdamW(groups, weight_decay=decay)
        loss = nn.CrossEntropyLoss(weight=weights if weighted else None)
        model[0].eval()
        with torch.no_grad():
            frozen = (torch.cat([model[:-1](x) for x in training.split(BATCH)])
                      if not tune_block else None)
        settings = {"fine_tune_layer4": tune_block, "head_lr": rate, "weight_decay": decay,
                    "class_weighted": weighted}
        for epoch in range(1, epochs + 1):
            model.train()
            model[0].eval()
            for ids in torch.randperm(len(targets), device=device).split(BATCH):
                optimizer.zero_grad(set_to_none=True)
                output = model(training[ids]) if tune_block else model[-1](frozen[ids])
                loss(output, targets[ids]).backward()
                optimizer.step()
            metrics, _ = score(model, validation, labels[val])
            result = {**settings, "epoch": epoch, **metrics}
            trials.append(result)
            key = metrics["macro_f1"], metrics["accuracy"]
            if key > best_key:
                best_key = key
                best = result
                best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            print(json.dumps(result), flush=True)

    model.load_state_dict(best_state)
    test_metrics, predictions = score(model, extract(stem, images, test, device), labels[test])
    test_metrics["per_class_f1"] = f1_score(labels[test], predictions, labels=CLASSES,
                                           average=None, zero_division=0).tolist()
    test_metrics["confusion_matrix"] = confusion_matrix(labels[test], predictions,
                                                        labels=CLASSES).tolist()
    results = {
        "architecture": "ImageNet ResNet-18", "seed": SEED, "input_size": SIZE,
        "split_sizes": {name: len(ids) for name, ids in splits.items()},
        "class_counts": {name: np.bincount(labels[ids], minlength=7).tolist()
                         for name, ids in splits.items()},
        "exact_duplicate_images": len(hashes) - len(set(hashes)),
        "best_validation": best, "test": test_metrics, "validation_history": trials,
    }
    directory = HERE / "checkpoints"
    directory.mkdir(exist_ok=True)
    torch.save({"stem": stem.state_dict(), "head": model.state_dict(),
                "input_size": SIZE, "classes": CLASSES}, directory / "resnet18_best.pt")
    with (HERE / "resnet_split.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image_id", "local_split"])
        for name, ids in splits.items():
            writer.writerows((rows[i]["image_id"], name) for i in sorted(ids))
    (HERE / "resnet_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"best_validation": best, "test": test_metrics}), flush=True)


if __name__ == "__main__":
    main()
