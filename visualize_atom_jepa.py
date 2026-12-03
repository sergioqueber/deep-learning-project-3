"""Generate validation-only figures for Atom-JEPA experiments."""
import argparse
import json
import tarfile
from pathlib import Path
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load_runs(source):
    runs = defaultdict(dict)
    names = {'config.json', 'history.jsonl', 'validation_metrics.json'}
    def add(name, content):
        path = Path(name)
        if path.name in names:
            runs[str(path.parent)][path.name] = ([json.loads(line) for line in content.splitlines() if line.strip()] if path.name == 'history.jsonl' else json.loads(content))
    if source.is_dir():
        for path in source.rglob('*'):
            if path.is_file() and path.name in names:
                add(str(path.relative_to(source)), path.read_text())
    else:
        with tarfile.open(source, 'r:*') as archive:
            for member in archive:
                if member.isfile() and Path(member.name).name in names:
                    add(member.name, archive.extractfile(member).read().decode('utf-8'))
    result = []
    for key, r in sorted(runs.items()):
        c = r.get('config.json', {})
        if c.get('model', {}).get('name') != 'atom_jepa' or c.get('train', {}).get('epochs') != 20:
            continue
        metric = 'macro_ST-RAE' if c['task'] == 'regression' else 'macro_MCC'
        if r.get('validation_metrics.json', {}).get(metric) is None:
            continue
        m, h, t = c['model'], c['readout'], c['train']
        r.update(task=c['task'], head=h['type'], frozen=bool(m.get('freeze_encoder', False)), freeze=int(m.get('freeze_epochs', 0)), dropout=h.get('dropout'), wd=float(t['weight_decay']), sp=float(m.get('l2sp_lambda', 0)), score=r['validation_metrics.json'][metric], metric=metric, run=Path(key).name)
        result.append(r)
    return result


def label(r):
    strategy = 'Frozen' if r['frozen'] else f'Unfreeze {r["freeze"]}' if r['freeze'] else 'Full FT'
    return f'{r["head"]} | {strategy} | d={r["dropout"] if r["dropout"] is not None else "NA"} | wd={r["wd"]:g} | SP={r["sp"]:g}'


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / (name + '.png'), dpi=180, bbox_inches='tight')
    plt.close(fig)


def bars(runs, labels, out, name, title, ylabel, higher):
    if not runs:
        return
    values = [r['score'] for r in runs]
    fig, ax = plt.subplots(figsize=(max(7, len(runs)*1.3), 4.5))
    b = ax.bar(labels, values)
    ax.bar_label(b, fmt='%.6f', padding=3, fontsize=8)
    ax.margins(y=.16)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.tick_params(axis='x', labelrotation=15)
    save(fig, out, name)


def curves(runs, key, out, name, ylabel, labels=None):
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, r in enumerate(runs):
        hist = [h for h in r.get('history.jsonl', []) if h.get(key) is not None]
        if not hist:
            continue
        ax.plot([h['epoch'] for h in hist], [h[key] for h in hist], marker='.', label=labels[i] if labels else label(r))
    if not ax.lines:
        plt.close(fig)
        return
    ax.set_xlabel('Epoch'); ax.set_ylabel(ylabel); ax.set_title(name.replace('_', ' ').title())
    ax.grid(alpha=.2); ax.legend(fontsize=8, loc='best')
    save(fig, out, name)


def main():
    base = Path(__file__).resolve().parent / 'outputs' / 'atomjepa'
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', nargs='?', type=Path, default=base/'cyp-validation-results.tar.gz')
    p.add_argument('--output', type=Path, default=base/'figures')
    args = p.parse_args(); out = args.output; out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(args.source)
    if not runs: p.error('No completed 20-epoch Atom-JEPA runs found')
    print(f'Loaded {len(runs)} completed 20-epoch runs (smoke tests excluded).')
    for task in ('regression','classification'):
        reg = task == 'regression'; higher = not reg
        metric = 'macro_ST-RAE' if reg else 'macro_MCC'
        ylabel = 'Validation MA-ST-RAE (lower is better)' if reg else 'Validation MCC (higher is better)'
        rr = [r for r in runs if r['task']==task]
        if not rr: continue
        ranked = sorted(rr, key=lambda r:r['score'], reverse=higher)
        fig, ax = plt.subplots(figsize=(12,max(4, .45*len(rr))))
        b = ax.barh([label(r)+' | '+r['run'] for r in ranked], [r['score'] for r in ranked]); ax.invert_yaxis(); ax.bar_label(b,fmt='%.6f',padding=3,fontsize=8); ax.margins(x=.18); ax.set_xlabel(ylabel); ax.set_title('Atom-JEPA: '+task+' — all completed runs'); save(fig,out,task+'_comparison')
        head = 'mlp' if reg else 'linear'; freeze = 5 if reg else 0
        def default_dropout(r): return r['dropout'] == (None if r['head']=='linear' else .1)
        def base_settings(r): return r['wd']==.0001 and r['sp']==0 and default_dropout(r)
        def chosen(r): return r['head']==head and not r['frozen'] and r['freeze']==freeze
        groups = [
            ('readout', [r for r in rr if base_settings(r) and not r['frozen'] and r['freeze']==0], lambda r:r['head']),
            ('freezing', [r for r in rr if base_settings(r) and r['head']==head], lambda r:'Frozen' if r['frozen'] else f'Unfreeze {r["freeze"]}' if r['freeze'] else 'Full FT'),
            ('dropout', sorted([r for r in rr if reg and chosen(r) and r['wd']==.0001 and r['sp']==0],key=lambda r:r['dropout']), lambda r:f'{r["dropout"]:g}'),
            ('weight_decay', sorted([r for r in rr if chosen(r) and default_dropout(r) and r['sp']==0],key=lambda r:r['wd']), lambda r:f'{r["wd"]:g}'),
            ('l2sp', sorted([r for r in rr if chosen(r) and default_dropout(r) and r['wd']==.0001],key=lambda r:r['sp']), lambda r:f'{r["sp"]:g}'),
        ]
        for name, group, lab in groups:
            if not group: continue
            labels = [lab(r) for r in group]
            labels = [x+' '+r['run'] if labels.count(x)>1 else x for x,r in zip(labels,group)]
            bars(group,labels,out,f'{task}_{name}_comparison',f'Atom-JEPA: {task} — {name}',ylabel,higher)
            curves(group,metric,out,f'{task}_{name}_validation',ylabel,labels)
            # Old runs log prediction-only loss under train_loss; new runs log it separately.
            for r in group:
                for h in r.get('history.jsonl',[]):
                    if 'prediction_loss' not in h and r['sp']==0: h['prediction_loss']=h.get('train_loss')
            curves(group,'prediction_loss',out,f'{task}_{name}_prediction_loss','Training prediction loss',labels)
            if name=='l2sp':
                curves(group,'regularization_loss',out,f'{task}_l2sp_penalty','Weighted L2-SP penalty',labels)
                for r in group:
                    for h in r.get('history.jsonl',[]):
                        if r['sp']>0 and 'regularization_loss' in h: h['displacement']=h['regularization_loss']/r['sp']
                curves(group,'displacement',out,f'{task}_l2sp_displacement','Mean squared parameter displacement (sum over weights)',labels)
        print(f'{task}: {len(rr)} runs; best {ranked[0]["score"]:.6f}: {label(ranked[0])}')
    print(f'Figures saved to {out.resolve()}')

if __name__ == '__main__':
    main()
