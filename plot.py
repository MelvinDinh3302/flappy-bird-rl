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
with (folder / 'training_log.csv').open() as f:
    rows = list(csv.DictReader(f))
if not rows:
    raise SystemExit('No completed episodes to plot yet.')
steps = np.array([int(r['step']) for r in rows])
scores = np.array([float(r['score']) for r in rows])
window = min(100, len(scores))
smoothed = np.convolve(scores, np.ones(window) / window, mode='valid')
plt.plot(steps, scores, alpha=0.2, label='Training episode score')
plt.plot(steps[window-1:], smoothed, label=f'{window}-episode moving average')
plt.xlabel('Environment steps')
plt.ylabel('Pipes passed')
plt.title(f'{args.name} Training Performance'.strip())
plt.legend()
plt.tight_layout()
plt.savefig(folder / 'learning_curve.png', dpi=150)
