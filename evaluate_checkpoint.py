import argparse
import hashlib
import json
from math import isclose
from pathlib import Path

import pandas as pd
import torch
from omegaconf import OmegaConf

from finetune import metrics, predict
from models import MODELS

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type = Path)
    parser.add_argument("--data-dir", type = Path, default = Path("data"))
    parser.add_argument("--split", choices = ("val", "test"), default = "val")
    parser.add_argument("--test-hash")
    args = parser.parse_args()

    if args.split == "test" and not args.test_hash:
        raise SystemExit("--split test requires the agreed --test-hash")

    run = args.run
    meta = json.loads((run / "config.json").read_text())
    task, targets = meta["task"], meta["targets"]
    data = args.data_dir
    task_dir = data / task
 
    for split in ("train", "val"):
        if sha256(task_dir / f"{split}.csv") != meta["split_sha256"][split]:
            raise ValueError(f"{split} split differs from the original run")

    if args.split == "test" and sha256(task_dir / "test.csv") != args.test_hash:
        raise ValueError("Test split differs from the agreed hash")

    saved = torch.load(run / "best.pt", map_location = "cpu", weights_only = True)
    cfg = OmegaConf.create(saved["config"])
    model = MODELS[cfg.model.type](
        cfg.model, cfg.readout, len(targets), data, cfg.device
    )

    model.load_state_dict(saved["model"])

    train = pd.read_csv(task_dir / "train.csv")
    train = train[train[targets].notna().any(axis = 1)]
    model.fit_preprocessing(train)

    frame = pd.read_csv(task_dir / f"{args.split}.csv")
    
    if args.split == "val":
        frame = frame[frame[targets].notna().any(axis = 1)]

    loader = model.loader(frame, targets, cfg.train.batch_size)
    mean, std = (saved[name].to(model.device) for name in ("mean", "std"))
    predictions = predict(model, loader, task, mean, std)
    scores = metrics(frame, predictions, targets, task)

    metric = "macro_ST-RAE" if task == "regression" else "macro_MCC"

    if args.split == "val":
        original = json.loads((run / "validation_metrics.json").read_text())
        if not isclose(scores[metric], original[metric], rel_tol = 0, abs_tol = 1e-6):
            raise ValueError("Validation scores do not match the original")

    out = run / "evaluation"
    out.mkdir(exist_ok = True)
    (out / f"{args.split}_metrics.json").write_text(json.dumps(scores, indent=2) + "\n")
    output = frame[["SMILES", "Molecule_Name"]].copy()
    output[targets] = predictions
    output.to_csv(out / f"{args.split}_predictions.csv", index=False)
    print(f"{cfg.model.name} {task}, epoch {saved['epoch']}: {metric}={scores[metric]:.6f}")


if __name__ == "__main__":
    main()

    
