"""Compare matched DQN exploration runs using saved metadata and evaluation logs."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=Path('results'))
    parser.add_argument('--output', type=Path, default=Path('results/biased_exploration'))
    args = parser.parse_args()
    groups = {0.1: {}, 0.5: {}}
    reference = None
    steps = None
    for folder in sorted([
        *args.results_dir.glob('dqn_seed*'),
        *args.results_dir.glob('dqn_random_seed*')
    ]):
        config_path = folder / 'run_config.json'
        if not config_path.is_file():
            raise SystemExit(f'Missing configuration: {folder}')
        data = json.loads(config_path.read_text(encoding='utf-8'))
        protocol = data['protocol']
        if protocol['algorithm'] != 'dqn':
            continue
        probability = float(protocol['hyperparameters']['RANDOM_FLAP_PROB'])
        if probability not in groups:
            continue
        seed = int(protocol['training_seed'])
        # Compare all recorded settings except training seed and exploration bias.
        shared = dict(protocol)
        shared.pop('training_seed')
        shared['hyperparameters'] = dict(protocol['hyperparameters'])
        shared['hyperparameters'].pop('RANDOM_FLAP_PROB')
        if reference is None:
            reference = shared
        elif shared != reference:
            raise SystemExit(f'Incompatible experimental protocol: {folder}')
        if seed in groups[probability]:
            raise SystemExit(f'Duplicate seed {seed} for probability {probability}')
        with (folder / 'evaluation_log.csv').open(newline='', encoding='utf-8-sig') as f:
            rows = sorted(csv.DictReader(f), key=lambda row: int(row['step']))
        x = np.array([int(row['step']) for row in rows])
        y = np.array([float(row['mean_score']) for row in rows])
        if len(x) < 2 or x[0] != 0 or x[-1] != 1_000_000 or np.any(np.diff(x) <= 0):
            raise SystemExit(f'Incomplete or invalid 1M-step log: {folder}')
        if not np.all(np.isfinite(y)) or np.any(y < 0):
            raise SystemExit(f'Invalid scores: {folder}')
        if any(int(row['eval_episodes']) != protocol['eval_episodes'] for row in rows):
            raise SystemExit(f'Evaluation episode count differs: {folder}')
        if steps is None:
            steps = x
        elif not np.array_equal(steps, x):
            raise SystemExit(f'Evaluation checkpoints differ: {folder}')
        groups[probability][seed] = y
    seeds = sorted(groups[0.1])
    if len(seeds) < 2 or set(seeds) != set(groups[0.5]):
        raise SystemExit('Need matching sets of at least two training seeds for 10% and 50%.')
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    labels = {0.1: 'Biased (10% flap)', 0.5: 'Uniform (50% flap)'}
    styles = {0.1: '-', 0.5: '--'}
    matrices = {p: np.stack([groups[p][s] for s in seeds]) for p in groups}
    # Normalised trapezoidal AUC has units of pipes passed.
    aucs = {p: np.sum((a[:, 1:] + a[:, :-1]) * np.diff(steps) / 2, axis=1) / (steps[-1] - steps[0]) for p, a in matrices.items()}
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6), gridspec_kw={'width_ratios': [2.15, 1]})
    for p, a in matrices.items():
        mean, sd = a.mean(axis=0), a.std(axis=0, ddof=1)
        line, = ax.plot(steps, mean, styles[p], lw=1.8, label=labels[p])
        ax.fill_between(steps, np.maximum(0, mean-sd), mean+sd, alpha=.17, color=line.get_color(), linewidth=0)
    ax.set(xlabel='Training environment steps', ylabel='Mean pipes passed', title='(a) Evaluation learning curves', xlim=(0, 1_000_000), ylim=(0, None))
    ax.set_xticks([0, 250000, 500000, 750000, 1000000])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: '0' if v == 0 else ('1M' if v == 1_000_000 else f'{v/1000:.0f}k')))
    ax.legend(loc='upper left', frameon=False, fontsize=8)
    # Connect matching seeds to show paired effects; each dot is one trained policy.
    for i, seed in enumerate(seeds):
        ax2.plot([0, 1], [aucs[0.5][i], aucs[0.1][i]], 'o-', alpha=.75, lw=1.2, ms=4.5, label=f'Seed {seed:,}')
    ax2.set_xticks([0, 1], ['50%\nuniform', '10%\nbiased'])
    ax2.set(xlim=(-.25, 1.25), ylim=(0, None), ylabel='Normalised AUC (pipes)', title='(b) Paired sample efficiency')
    ax2.legend(loc='upper left', frameon=False, fontsize=7)
    for a in (ax, ax2):
        a.spines[['top', 'right']].set_visible(False)
        a.grid(axis='y', alpha=.18)
    fig.tight_layout()
    fig.savefig(out.with_suffix('.png'), dpi=300, bbox_inches='tight')
    fig.savefig(out.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(fig)
    with out.with_name(out.name + '_metrics.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['flap_probability', 'training_seed', 'normalised_auc', 'final_mean_score', 'peak_mean_score', 'first_step_mean_ge_10'])
        for p, a in matrices.items():
            for i, seed in enumerate(seeds):
                hits = steps[a[i] >= 10]
                writer.writerow([p, seed, aucs[p][i], a[i,-1], a[i].max(), int(hits[0]) if len(hits) else 'not reached'])
            print(f'{labels[p]}: n={len(seeds)}, AUC={aucs[p].mean():.3f} +/- {aucs[p].std(ddof=1):.3f}, final={a[:,-1].mean():.3f} +/- {a[:,-1].std(ddof=1):.3f}')
    print(f'Saved {out.with_suffix(".png")}, {out.with_suffix(".pdf")} and metrics CSV.')


if __name__ == '__main__':
    main()
