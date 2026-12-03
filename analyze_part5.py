import argparse
import json
from math import isclose
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parent
MODELS = {
    'Morgan + RDKit MLP': ('baseline', '#0072B2', 'o'),
    'Atom-JEPA': ('atom-jepa', '#D55E00', 's'),
    'ChemBERTa': ('chemberta', '#009E73', '^'),
}
TASKS = {
    'regression': ('macro_ST-RAE', 'ST-RAE', 'MA-ST-RAE (lower is better)'),
    'classification': ('macro_MCC', 'MCC', 'Mean MCC (higher is better)'),
}
MODEL_NAMES = {
    'morgan_rdkit_mlp': 'Morgan + RDKit MLP',
    'atom_jepa': 'Atom-JEPA',
    'chemberta': 'ChemBERTa',
}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def run_key(run, root):
    parts = run.relative_to(root).parts
    return Path(*parts[parts.index('runs'):]).as_posix()


def load_validation(root):
    files = sorted(root.rglob('validation_metrics.json'))

    if not files:
        raise ValueError(f'No validation_metrics.json files found under {root}')
    
    records = {}

    for path in files:
        key = run_key(path.parent, root)
        metrics = read_json(path)
        config = read_json(path.with_name('config.json'))

        if key in records:
            previous = records[key]

            if previous['metrics'] != metrics or previous['config'] != config:
                raise ValueError(f'Conflicting validation exports for {key}')
            continue

        records[key] = {'path': path, 'metrics': metrics, 'config': config}

    return records


def load_runs(root, validation_root, validation_runs):
    runs = {task: {} for task in TASKS}

    for model, (slug, _, _) in MODELS.items():
        source = root / f'cyp-{slug}-part5-results'

        for path in sorted(source.rglob('test_metrics.json')):
            test = read_json(path)
            matching_tasks = [task for task, (macro, _, _) in TASKS.items() if macro in test]
            
            if len(matching_tasks) != 1:
                raise ValueError(f'Cannot identify the task in {path}')
           
            task = matching_tasks[0]
            
            if model in runs[task]:
                raise ValueError(f'Multiple {model} {task} test results under {source}')

            run_dir = path.parent.parent
            key = run_key(run_dir, root)
            
            if key not in validation_runs:
                raise ValueError(f'No matching validation result for {model} {key} under {validation_root}')
            
            val = validation_runs[key]
            config = val['config']
            
            if config['task'] != task or MODEL_NAMES.get(config['model']['name']) != model:
                raise ValueError(f'Validation task or model differs for {key}')

            macro, _, _ = TASKS[task]
            copied_val = path.with_name('val_metrics.json')
            
            if copied_val.is_file() and not isclose(read_json(copied_val)[macro], val['metrics'][macro], rel_tol=0, abs_tol=1e-8):
                raise ValueError(f'Validation scores differ across exports for {key}')
            
            runs[task][model] = {
                'run': run_dir.relative_to(root).as_posix(),
                'run_key': key,
                'test': test,
                'validation': val['metrics'],
                'validation_source': val['path'].relative_to(validation_root).as_posix(),
            }

    for task, task_runs in runs.items():
        missing = MODELS.keys() - task_runs.keys()
        
        if missing:
            raise ValueError(f'Missing {task} test results for {", ".join(sorted(missing))}')
    
    return runs


def check_endpoints(task, rows, split):
    endpoints = sorted(key for key, value in rows[0].items() if isinstance(value, dict))
    
    if any({k for k, v in row.items() if isinstance(v, dict)} != set(endpoints) for row in rows):
        raise ValueError(f'{split} endpoints differ across runs for {task}')
    
    reference = {}
    macro, endpoint_metric, _ = TASKS[task]
    
    for endpoint in endpoints:
        counts = {row[endpoint]['n'] for row in rows}
        
        if len(counts) != 1:
            raise ValueError(f'{split} label counts differ for {endpoint}')
        
        n = counts.pop()
        reference[endpoint] = {'n': n}
        
        if task == 'classification':
            fractions = {row[endpoint]['positive_fraction'] for row in rows}
            
            if len(fractions) != 1:
                raise ValueError(f'{split} positive fractions differ for {endpoint}')
            fraction = fractions.pop()
            reference[endpoint].update(positive_fraction=fraction, positives=round(n * fraction))
    
    for row in rows:
        values = [row[endpoint][endpoint_metric] for endpoint in endpoints]
        
        if not isclose(row[macro], sum(values) / len(values), rel_tol=0, abs_tol=1e-8):
            raise ValueError(f'{macro} does not match the endpoint scores')
    
    return reference


def validation_scores(validation_runs, selected_runs):
    scores = {task: {model: [] for model in MODELS} for task in TASKS}
    
    for key, record in validation_runs.items():
        config = record['config']
        task = config['task']
        model = MODEL_NAMES.get(config['model']['name'])
        
        if task not in TASKS or model is None:
            continue
        
        macro, _, _ = TASKS[task]
        scores[task][model].append({
            'run': key,
            'score': record['metrics'][macro],
            'selected': key == selected_runs[task][model]['run_key'],
        })
    
    return scores


def style_axis(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='0.89', linewidth=0.8)


def add_legend(fig, names):
    handles = [
        Line2D([], [], linestyle='none', marker=MODELS[name][2], color=MODELS[name][1], label=name)
        for name in names
    ]

    fig.legend(handles=handles, loc='outside lower center', ncols=len(handles), frameon=False)


def endpoint_labels(endpoints, counts):
    if counts is None:
        return [key.split('_')[0] for key in endpoints]
    
    labels = []
    
    for key in endpoints:
        record = counts[key]
        count = (f"{record['positives']}/{record['n']} positive" if 'positives' in record
                 else f"n = {record['n']}")
        labels.append(f"{key.split('_')[0]}\n{count}")
    
    return labels


def grouped_points(ax, values, labels, ylabel):
    positions = range(len(labels))
    
    for i, (name, points) in enumerate(values.items()):
        _, color, marker = MODELS[name]
        offset = 0.18 * (i - (len(values) - 1) / 2)
        ax.scatter([x + offset for x in positions], points, color=color, marker=marker, s=55, zorder=3)
    
    ax.set_xticks(positions, labels)
    ax.set_xlim(-0.45, len(labels) - 0.55)
    ax.set_ylabel(ylabel)
    style_axis(ax)


def test_summary(runs, counts):
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.7), layout='constrained')
    fig.suptitle('Held-out test performance')
    
    for col, (task, (macro, endpoint_metric, aggregate_label)) in enumerate(TASKS.items()):
        ax = axes[0, col]
        bars = ax.barh(list(MODELS), [runs[task][m]['test'][macro] for m in MODELS],
                       color=[color for _, color, _ in MODELS.values()])
        ax.bar_label(bars, fmt='%.3f', padding=4)
        ax.margins(x=0.20)
        ax.invert_yaxis()
        ax.set(title=task.capitalize(), xlabel=aggregate_label)
        style_axis(ax)
        ax.grid(False, axis='y')

        endpoints = list(counts[task])
        values = {m: [runs[task][m]['test'][key][endpoint_metric] for key in endpoints]
                  for m in MODELS}
        ylabel = 'ST-RAE (lower is better)' if task == 'regression' else 'MCC (higher is better)'
        
        grouped_points(axes[1, col], values, endpoint_labels(endpoints, counts[task]), ylabel)
        
        axes[1, col].axhline(0, color='0.55', linewidth=0.8)
    
    add_legend(fig, MODELS)
    
    return fig

def validation_gaps(runs, counts):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout='constrained')
    fig.suptitle('Change from validation to test for paired runs')
    
    for ax, (task, (macro, endpoint_metric, _)) in zip(axes, TASKS.items()):
        endpoints = list(counts[task])
        delta = {}
        
        for name in MODELS:
            test, val = (runs[task][name][split] for split in ('test', 'validation'))
            delta[name] = [test[macro] - val[macro]] + [
                test[key][endpoint_metric] - val[key][endpoint_metric] for key in endpoints
            ]
        
        ax.set_title(task.capitalize())
        direction = 'positive = worse' if task == 'regression' else 'negative = worse'
        
        grouped_points(ax, delta, ['Overall', *endpoint_labels(endpoints, None)],
                       f'Test − validation {endpoint_metric}\n({direction})')
        
        ax.axhline(0, color='0.45', linewidth=1)
    
    add_legend(fig, MODELS)
    
    return fig

def set_selected_epochs(runs, validation_runs):
    for task, (macro, _, _) in TASKS.items():
        
        for run in runs[task].values():
            path = validation_runs[run['run_key']]['path'].with_name('history.jsonl')
            rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()
                    if line.strip()]
            score = run['validation'][macro]
            epochs = [row['epoch'] for row in rows
                      if isclose(row[macro], score, rel_tol=0, abs_tol=1e-6)]
            
            if not epochs:
                raise ValueError(f'Selected validation score {score} was not found in {path}')
            
            run['selected_epoch'] = min(epochs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=ROOT / 'outputs' / 'team_results_test',
                        help='Directory containing the three extracted test exports')
    parser.add_argument('--validation-dir', type=Path, default=ROOT / 'outputs' / 'team_results',
                        help='Directory containing the extracted validation exports')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs' / 'part5_figures')
    args = parser.parse_args()
    validation_runs = load_validation(args.validation_dir)
    runs = load_runs(args.input_dir, args.validation_dir, validation_runs)
    counts = {
        task: check_endpoints(task, [run['test'] for run in task_runs.values()], 'Test')
        for task, task_runs in runs.items()
    }
    scores = validation_scores(validation_runs, runs)
    validation_counts = {
        task: check_endpoints(task, [validation_runs[row['run']]['metrics']
                                     for rows in task_scores.values() for row in rows], 'Validation')
        for task, task_scores in scores.items()
    }
    
    set_selected_epochs(runs, validation_runs)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    builders = {
        '01_test_summary': lambda: test_summary(runs, counts),
        '02_validation_to_test': lambda: validation_gaps(runs, counts),
    }
    
    for filename, build in builders.items():
        fig = build()
        fig.savefig(args.output_dir / f'{filename}.png', dpi=300)
        plt.close(fig)

    summary = {
        'runs': runs,
        'matched_test_label_counts': counts,
        'matched_validation_label_counts': validation_counts,
        'validation_scores': scores,
    }
    
    (args.output_dir / 'summary.json').write_text(
        json.dumps(summary, indent=2) + '\n', encoding='utf-8'
    )
    
    print(f'Saved {len(builders)} figures and summary.json to {args.output_dir}')


if __name__ == '__main__':
    main()
