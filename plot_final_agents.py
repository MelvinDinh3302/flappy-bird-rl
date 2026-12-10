"""Compare evaluation learning curves for all runs ending in _final."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import EngFormatter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=Path('results'))
    parser.add_argument('--output', type=Path, default=None,
                        help='Output PNG path (a PDF is saved alongside it)')
    args = parser.parse_args()

    if not args.results_dir.is_dir():
        raise SystemExit(f'Results directory not found: {args.results_dir}')

    runs = sorted(p for p in args.results_dir.glob('*_final') if p.is_dir())
    if not runs:
        raise SystemExit('No run folders ending in _final were found.')

    fig, ax = plt.subplots(figsize=(10, 6))
    plotted = 0
    line_styles = ['-', '--', '-.', ':']

    for run in runs:
        log_path = run / 'evaluation_log.csv'
        if not log_path.is_file():
            print(f'Skipping {run.name}: evaluation_log.csv not found.')
            continue

        with log_path.open(newline='', encoding='utf-8-sig') as f:
            rows = list(csv.DictReader(f))

        if not rows:
            print(f'Skipping {run.name}: no evaluation results.')
            continue

        rows.sort(key=lambda row: int(row['step']))
        steps = [int(row['step']) for row in rows]
        means = [float(row['mean_score']) for row in rows]

        # Remove only the _final suffix from the plot legend.
        label = run.name.removesuffix('_final')
        ax.plot(steps, means, label=label,
                linestyle=line_styles[plotted % len(line_styles)],
                linewidth=1.8, marker='o' if len(steps) == 1 else None)
        plotted += 1
        print(f'Added {run.name}: {len(steps)} evaluation points.')

    if plotted == 0:
        plt.close(fig)
        raise SystemExit('No valid evaluation logs to plot.')

    ax.set_xlabel('Training environment steps')
    ax.set_ylabel('Mean pipes passed')
    ax.set_title('Evaluation Performance of Final Agents')
    ax.xaxis.set_major_formatter(EngFormatter())
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()

    output = args.output or args.results_dir / 'final_agents_comparison.png'
    if output.suffix.lower() != '.png':
        parser.error('--output must end in .png')
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches='tight')
    fig.savefig(output.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {output}')
    print(f'Saved: {output.with_suffix(".pdf")}')


if __name__ == '__main__':
    main()
