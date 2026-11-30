#!/bin/bash
#BSUB -q gpuv100
#BSUB -J cyp_baseline_sweep
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8GB]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 01:00
#BSUB -o outputs/cyp_%J.out
#BSUB -e outputs/cyp_%J.err

set -euo pipefail
cd "${LS_SUBCWD:?Submit from repo folder}"
source .venv/bin/activate
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

for task in regression classification; do 
    sweep_dir="runs/sweeps/$task/$LSB_JOBID"

    python -u finetunne.py --multirun \
        model=morgan_rdkit_mlp "task=$task" data=data seed=42 \
        evaluate_test_false readout.hidden_dim=512 train.epochs=100 \
        model.readout_lr=3e-4,1e-3 \
        train.weight_decay=1e-4,1e-3 \
        train.batch_size=32,64 \
        "hydra.sweep.dir=$sweep_dir"

    python - "$task" "$sweep_dir" <<'PY'

import json 
import sys
from pathlib import Path

task, folder = sys.argv[1:]
root = Path(folder)
metric = "macro_ST-RAE" if task == "regression" else "macro_MCC"
trials = []

for scores_file in root.glob("*/validation_metrics.json"):
    run = scores_file.parent
    config = json.loads((run / "config.json").read_text())
    scores = json.loads(scores_file.read_text())
    trials.append({
        "run": str(run),
        "score": scores[metric],
        "learning_rate": config["model"]["readout_lr"],
        "weight_decay": config["train"]["weight_decay"],
        "batch_size": config["train"]["batch_size"],
    })

if len(trials) != 8:
    raise RuntimeError(f"No trials found in {root}")

trials.sort(key=lambda t: t["score"], reverse=(task == "classification"))
summary = {"task": task, "metric": metric, "best": trials[0], "ranked_trails": trials}
(root / "sweep_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(f"Best {task} trial: {trials[0]}")

PY
done