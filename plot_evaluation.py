
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


parser = argparse.ArgumentParser()
parser.add_argument('--run', default='dqn_seed42')
parser.add_argument('--name', default='', help='Agent display name')
args = parser.parse_args()

folder = Path('results') / args.run
log_path = folder / 'evaluation_log.csv'

if not log_path.exists():
    raise SystemExit(f'Evaluation log not found: {log_path}')

with log_path.open() as f:
    rows = list(csv.DictReader(f))

if not rows:
    raise SystemExit('No evaluation results recorded yet.')

steps = np.array([int(r['step']) for r in rows])
means = np.array([float(r['mean_score']) for r in rows])
medians = np.array([float(r['median_score']) for r in rows])
stds = np.array([float(r['std_score']) for r in rows])

plt.figure(figsize=(10, 6))

# Mean evaluation score
plt.plot(
    steps,
    means,
    marker='o',
    label='Mean evaluation score'
)

# Median evaluation score
plt.plot(
    steps,
    medians,
    linestyle='--',
    label='Median evaluation score'
)

# Variability across evaluation episodes
plt.fill_between(
    steps,
    np.maximum(means - stds, 0),
    means + stds,
    alpha=0.2,
    label='Mean ± 1 standard deviation'
)

plt.xlabel('Environment steps')
plt.ylabel('Pipes passed')
plt.title(f'{args.name} Evaluation Performance'.strip())
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

output_path = folder / 'evaluation_curve.png'
plt.savefig(output_path, dpi=200)
