# Evaluate your selected checkpoints on DTU HPC

Each person evaluates two saved checkpoints for their model: one for **regression** and one for **classification**. The script loads the selected `best.pt` and scores those exact weights. We’ll use the test scores for the final Part 5 comparison.

## 1. Find your two selected runs

SSH into DTU HPC and open the repo checkout you used to train your model. Put `evaluate_checkpoint.py` in the root of that checkout and use the same Python environment and model code as training.

```bash
module load python3/3.12.16

reg='runs/regression/YOUR_MODEL/YOUR_SELECTED_RUN'
cls='runs/classification/YOUR_MODEL/YOUR_SELECTED_RUN'
data_dir=data
```

Replace `reg` and `cls` with your actual run folders. If you trained using scratch storage, set `data_dir="$BLACKHOLE/cyp-seed42"` or use the actual dataset path from your run’s `config.json`.

```bash
ls -lh evaluate_checkpoint.py "$reg/best.pt" "$cls/best.pt"
```

## 2. Verify the checkpoints on validation

Paste this function into your HPC terminal, then submit both checks:

```bash
score_checkpoint() {
  bsub -q gpuv100 -J cyp_eval -n 4 -R "span[hosts=1] rusage[mem=8GB]" \
    -gpu "num=1:mode=exclusive_process" -W 00:30 \
    -o outputs/eval_%J.out -e outputs/eval_%J.err \
    env HF_HOME="${HF_HOME:-$PWD/.hf_cache}" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
    .venv/bin/python -u evaluate_checkpoint.py "$@"
}

score_checkpoint "$reg" --data-dir "$data_dir" --split val
score_checkpoint "$cls" --data-dir "$data_dir" --split val
bjobs -a
```

Save both job IDs. The evaluator checks the training and validation split hashes and verifies that the checkpoint reproduces its original validation score. Once both jobs show `DONE`, check the scores:

```bash
grep '"macro_ST-RAE"' "$reg/evaluation/val_metrics.json"
grep '"macro_MCC"' "$cls/evaluation/val_metrics.json"
```

If a job shows `EXIT`, check `outputs/eval_JOBID.err` using the actual job ID and share the error before proceeding.

## 3. Score the agreed test sets

Once your validation checks pass and your selections are locked, check that your test files match the agreed hashes:

```bash
sha256sum "$data_dir"/{regression,classification}/test.csv
```

| Task | Agreed SHA-256 |
|---|---|
| Regression | `5d0d4257ac7af49b345d1f5cc87f43f40081bf71c73bdf33cda41d76b4c69a08` |
| Classification | `aeacb3cbdbefe2a920fa7420b7ff3628581db64fe0ed50293d926bba031f148d` |

Submit both test jobs from the same SSH session:

```bash
reg_hash=5d0d4257ac7af49b345d1f5cc87f43f40081bf71c73bdf33cda41d76b4c69a08
cls_hash=aeacb3cbdbefe2a920fa7420b7ff3628581db64fe0ed50293d926bba031f148d

score_checkpoint "$reg" --data-dir "$data_dir" --split test --test-hash "$reg_hash"
score_checkpoint "$cls" --data-dir "$data_dir" --split test --test-hash "$cls_hash"
```

## 4. Share your results

Once both jobs show `DONE`, get the scores for the final comparison:

```bash
grep '"macro_ST-RAE"' "$reg/evaluation/test_metrics.json"
grep '"macro_MCC"' "$cls/evaluation/test_metrics.json"
```

Please share **both full `evaluation/test_metrics.json` files**, labelled with your model and task, plus the **run folder and checkpoint epoch** for each. The full files include the per-enzyme scores. Keep `best.pt` on HPC.

Regression uses **MA-ST-RAE** (lower is better). Classification uses **mean MCC at the fixed 0.5 cutoff** (higher is better).