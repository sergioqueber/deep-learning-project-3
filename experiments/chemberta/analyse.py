import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[2]
folder = Path(__file__).resolve().parent
results = folder / "results"
results.mkdir(exist_ok=True)

experiments = pd.read_csv(folder / "experiments.csv")

summary = []
per_target = []

# loop through each row in the csv and read the validation metrics and history
for _, exp in experiments.iterrows():
    if pd.isna(exp["run_dir"]):
        continue

    run = root / exp["run_dir"]

    if not (run / "validation_metrics.json").exists():
        continue

    with open(run / "validation_metrics.json") as f:
        metrics = json.load(f)

    history = pd.read_json(run / "history.jsonl", lines=True)

    metric = (
        "macro_ST-RAE"
        if exp["task"] == "regression"
        else "macro_MCC"
    )

    best = (
        history[metric].idxmin()
        if exp["task"] == "regression" # for regression
        else history[metric].idxmax() # for classification
    )

    summary.append({
        **exp.to_dict(),
        "best_epoch": history.loc[best, "epoch"],
        "score": metrics[metric]
    })

    for target, scores in metrics.items():
        if isinstance(scores, dict):
            per_target.append({
                "experiment": exp["id"],
                "target": target,
                **scores
            })

    if exp["epochs"] > 1:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        axes[0].plot(history["epoch"], history["train_loss"])
        axes[0].set_title("Training loss")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")

        axes[1].plot(history["epoch"], history[metric])
        axes[1].set_title("Validation performance")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel(metric)

        axes[1].axvline(
            history.loc[best, "epoch"],
            linestyle="--",
            color="grey",
            label="Best epoch"
        )
        axes[1].legend()

        fig.suptitle(exp["id"])
        fig.tight_layout()
        fig.savefig(results / f"{exp['id']}.png")
        plt.close(fig)

summary = pd.DataFrame(summary)
summary.to_csv(results / "summary.csv", index=False)

pd.DataFrame(per_target).to_csv(
    results / "per_target.csv", index=False
)

print(summary.to_string(index=False))