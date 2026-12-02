import argparse
import json
import tarfile
from pathlib import Path
from collections import defaultdict
import matplotlib.pyplot as plt

def load_runs(source):
    runs = defaultdict(dict)
    names = {"config.json", "history.jsonl", "validation_metrics.json"}
    def add(name, content):
        path = Path(name)
        if path.name not in names:
            return
        runs[str(path.parent)][path.name] = (
            [json.loads(line) for line in content.splitlines() if line.strip()]
            if path.name == "history.jsonl" else json.loads(content)
        )
    if source.is_dir():
        for path in source.rglob("*"):
            if path.is_file() and path.name in names:
                add(str(path.relative_to(source)), path.read_text(encoding="utf-8"))
    else:
        with tarfile.open(source, "r:gz") as archive:
            for member in archive:
                if member.isfile() and Path(member.name).name in names:
                    add(member.name, archive.extractfile(member).read().decode("utf-8"))
    return [r for _, r in sorted(runs.items()) if "config.json" in r and r["config.json"].get("model", {}).get("name") == "atom_jepa"]

def label(run):
    c = run["config.json"]
    m = c["model"]
    head = c["readout"]["type"].replace("_", "-").title()
    strategy = ("Frozen" if m.get("freeze_encoder") else
                f"Unfreeze after {m['freeze_epochs']} epochs" if m.get("freeze_epochs", 0)
                else "Full fine-tuning")
    return f"{head} | {strategy}"

def main():
    root = Path(__file__).resolve().parent
    default_folder = root / "outputs" / "atomjepa"
    parser = argparse.ArgumentParser(description="Plot Atom-JEPA validation experiments.")
    parser.add_argument("source", type=Path, nargs="?", default=default_folder / "cyp-validation-results.tar.gz", help="Exported tar.gz archive or extracted folder")
    parser.add_argument("--output", type=Path, default=default_folder / "figures")
    args = parser.parse_args()
    if not args.source.exists():
        parser.error(f"Results not found: {args.source}")
    runs = load_runs(args.source)
    if not runs:
        parser.error("No Atom-JEPA runs found in the supplied results.")
    args.output.mkdir(parents=True, exist_ok=True)
    for task, metric, ylabel, higher in [
        ("regression", "macro_ST-RAE", "Validation MA-ST-RAE (lower is better)", False),
        ("classification", "macro_MCC", "Validation mean MCC (higher is better)", True),
    ]:
        selected = [r for r in runs if r["config.json"]["task"] == task]
        if not selected:
            continue
        labels = [label(r) for r in selected]
        for r, name in zip(selected, labels):
            if labels.count(name) > 1:
                r["_label"] = name + " | " + Path(r["config.json"]["output_dir"]).name
            else:
                r["_label"] = name
        completed = [r for r in selected if metric in r.get("validation_metrics.json", {})]
        completed.sort(key=lambda r: r["validation_metrics.json"][metric], reverse=higher)
        if completed:
            fig, ax = plt.subplots(figsize=(10, 4.5))
            values = [r["validation_metrics.json"][metric] for r in completed]
            bars = ax.barh([r["_label"] for r in completed], values)
            ax.invert_yaxis()
            ax.bar_label(bars, fmt="%.4f", padding=5)
            ax.margins(x=0.15)
            ax.set_xlabel(ylabel)
            ax.set_title(f"Atom-JEPA: {task.title()} — completed runs")
            fig.tight_layout()
            fig.savefig(args.output / f"{task}_comparison.png", dpi=180)
            plt.close(fig)
        for key, axis_label, suffix in [(metric, ylabel, "validation"), ("train_loss", "Training loss", "loss")]:
            fig, ax = plt.subplots(figsize=(10, 5))
            for r in selected:
                history = [h for h in r.get("history.jsonl", []) if key in h]
                if not history:
                    continue
                partial = metric not in r.get("validation_metrics.json", {})
                ax.plot([h["epoch"] for h in history], [h[key] for h in history],
                        linestyle="--" if partial else "-", marker=".",
                        label=r["_label"] + (" (partial)" if partial else ""))
            ax.set_xlabel("Epoch")
            ax.set_ylabel(axis_label)
            ax.set_title(f"Atom-JEPA: {task.title()} — {suffix}")
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(args.output / f"{task}_{suffix}.png", dpi=180)
            plt.close(fig)

    print(f"Figures saved to {args.output.resolve()}")

if __name__ == "__main__":
    main()
