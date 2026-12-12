# Pixel-based Flappy Bird DQN

A PyTorch reinforcement learning project comparing DQN variants in Flappy Bird. Agents learn directly from four consecutive 84 × 84 grayscale frames, rather than numerical game-state features.

## Setup

Use Python 3.11. Run commands from the project root.

**Windows (PowerShell):**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Training uses CUDA if available, otherwise CPU. For GPU support, install the appropriate [PyTorch build](https://pytorch.org/get-started/locally/). Evaluation and playback use CPU.

## Supported agents

| `--agent` | Algorithm |
|---|---|
| `dqn` | Vanilla DQN |
| `double_dqn` | Double DQN |
| `dueling_dqn` | Dueling DQN |
| `d3qn` | Double + Dueling DQN |
| `dqn_per` | DQN + prioritised experience replay |
| `dqn_nstep` | DQN + multi-step returns |
| `dqn_per_nstep` | DQN + PER + multi-step returns |
| `d3qn_per` | D3QN + PER |
| `d3qn_nstep` | D3QN + multi-step returns |
| `d3qn_per_nstep` | D3QN + PER + multi-step returns |

All agents share the training and evaluation framework. PER uses proportional priorities, importance-sampling weights and a segment tree. Multi-step learning uses three-step returns by default.

## Usage

### Train

```bash
python train.py --agent dqn --run dqn_seed42 --seed 42 --steps 1000000 --eval-seed 10000000
python train.py --agent d3qn_per_nstep --run d3qn_per_nstep_seed42 --seed 42 --steps 1000000 --eval-seed 10000000
```

Use a unique run name for each independent experiment. Each training step is one environment action. Periodic greedy evaluation uses a separate environment and does not count towards the training budget.

Resume an existing run with the same experimental settings:

```bash
python train.py --resume --run dqn_seed42 --seed 42 --steps 1500000 --eval-seed 10000000
```

`--steps` is the total target, not additional steps. The algorithm is inferred from the checkpoint on resume. Model weights, optimiser state and training counters are restored, but the replay buffer, RNG states and unfinished episode are not; resumed training is therefore not identical to uninterrupted training.

| Training option | Default |
|---|---|
| `--agent` | `dqn` (new run) |
| `--run` | `dqn_seed42` |
| `--steps` | `500000` |
| `--seed` | `42` |
| `--device` | CUDA if available, otherwise CPU |
| `--pipe-gap` | `100` |
| `--eval-every` | `25000` (`0` disables evaluation) |
| `--eval-episodes` | `20` |
| `--eval-seed` | `10000` |

### Evaluate

```bash
# Held-out evaluation of a trained agent
python evaluate.py --checkpoint checkpoints/dqn_seed42/dqn_final.pth --episodes 200 --seed 20000000 --output results/dqn_seed42/final_test.csv

# Uniform random baseline
python evaluate.py --random --episodes 200 --seed 20000000 --output results/random_test.csv

# Zero-shot robustness at a different pipe gap
python evaluate.py --checkpoint checkpoints/dqn_seed42/dqn_final.pth --pipe-gap 80 --episodes 200 --seed 20000000 --output results/dqn_seed42/gap80.csv
```

Evaluation automatically detects the algorithm from the checkpoint and selects greedy actions. It reports score and return statistics. `--output` optionally saves individual episode results and a sibling `_summary.csv`; existing CSV files are not overwritten. Pass `--pipe-gap` explicitly for non-default environments.

### Play

```bash
# Before and after training
python play.py --checkpoint checkpoints/dqn_seed42/milestones/step_000000000.pth
python play.py --checkpoint checkpoints/dqn_seed42/dqn_final.pth
```

Use `--episodes`, `--seed`, `--pipe-gap` or `--random` to customise playback. Press `Q` to quit the OpenCV window.

### Plot and manage runs

```bash
python plot_training.py --run dqn_seed42 --name DQN
python plot_evaluation.py --run dqn_seed42 --name DQN
python plot_final_agents.py
python rename_run.py old_run new_run --dry-run
```

- `plot_training.py`: training scores and a moving average over up to 100 episodes.
- `plot_evaluation.py`: greedy mean/median scores and episode-level standard deviation.
- `plot_final_agents.py`: compares individual runs ending in `_final`, saving PNG and PDF. It does not aggregate training seeds or include differently named runs (such as `dqn_10_seed0000042`).
- `rename_run.py`: renames both checkpoint and result directories and updates run metadata. Remove `--dry-run` to apply the rename; stop training first.

All command-line scripts support `--help`.

## Configuration

Edit `config.py` before starting a new run. CLI options override the corresponding defaults.

| Setting | Default |
|---|---:|
| `FRAME_SIZE` / `FRAME_STACK` | 84 / 4 |
| `GAMMA` | 0.99 |
| `LEARNING_RATE` | 0.0001 |
| `BATCH_SIZE` | 32 |
| `BUFFER_SIZE` | 100000 |
| `WARMUP_STEPS` | 5000 |
| `TRAIN_EVERY` / `TARGET_UPDATE` | 4 / 2000 |
| `EPSILON_START` / `EPSILON_END` | 1.0 / 0.05 |
| `EPSILON_DECAY_STEPS` | 500000 |
| `RANDOM_FLAP_PROB` | 0.10 |
| `PIPE_GAP` | 100 |
| `PIPE_REWARD` / `SURVIVAL_REWARD` | 5.0 / 0.01 |
| `MAX_EPISODE_STEPS` | 10000 |
| `CHECKPOINT_EVERY` | 10000 |
| `N_STEP` | 3 |
| `PER_ALPHA` | 0.6 |
| `PER_BETA_START` / `PER_BETA_END` | 0.4 / 1.0 |
| `PER_BETA_STEPS` | 1000000 |
| `PER_PRIORITY_EPS` | 1e-6 |

**Biased exploration:** `RANDOM_FLAP_PROB = 0.10` selects flap with 10% probability only during epsilon-greedy exploration. Set it to `0.50` for uniform exploration. Greedy actions are unaffected. The `--random` baseline always uses uniform random actions.

**Reward shaping:** ordinary positive survival rewards become +0.01 and pipe-passing rewards become +5.0. Non-positive rewards remain unchanged. Compare pipes passed when reward settings differ.

## Experiment outputs

```text
checkpoints/<run>/
├── dqn_latest.pth          # Latest resumable checkpoint
├── dqn_best.pth            # Best mean validation score (if evaluated)
├── dqn_final.pth           # Checkpoint at normal completion
└── milestones/             # Initial and historical checkpoints
results/<run>/
├── run_config.json         # Protocol, hyperparameters, sessions and source metadata
├── training_log.csv        # Completed training episodes and loss
├── evaluation_log.csv      # Periodic evaluation summaries
├── evaluation_episodes.csv # Raw evaluation episodes and seeds
├── learning_curve.png      # Generated by plot_training.py
└── evaluation_curve.png    # Generated by plot_evaluation.py
```

Checkpoint filenames retain the `dqn_` prefix for all algorithms. The framework checks protocol consistency on resume and archives records beyond the restored step when necessary. Evaluation files are produced when evaluation is enabled.

## Reproducing experiments

Use matching hyperparameters, training budgets and evaluation settings when comparing agents. Change only the experimental variable of interest. Repeat key comparisons across independent training seeds (e.g. `42`, `1000042`, `2000042`), using non-overlapping training and evaluation seed ranges. For these example seeds and budgets, use validation seeds starting at `10000000` and held-out test seeds starting at `20000000`.

The biased-exploration experiment uses vanilla DQN with `RANDOM_FLAP_PROB` set to `0.10` or `0.50` and three matching training seeds. Existing runs are named `dqn_10_seed*` and `dqn_50_seed*`. Their original settings, including validation seeds, are recorded in `run_config.json`. Use these saved settings when reproducing historical experiments; use fresh held-out seeds to evaluate saved policies independently.

## Project structure

- `agents/`: DQN variants, CNNs, agent registry, replay buffers and multi-step/PER extensions.
- `environments/`: Flappy Bird observation and reward wrappers.
- `utils/`: evaluation, experiment metadata and checkpoint management.
- `config.py`: shared hyperparameters and environment settings.
- `train.py`, `evaluate.py`, `play.py`: training, evaluation and visualisation.
- `plot_*.py`, `rename_run.py`: experiment plotting and management.

## References

The environment is provided by [Flappy Bird Gymnasium](https://pypi.org/project/flappy-bird-gymnasium/) (v0.4.0). Neural networks are implemented using PyTorch; the DQN-family learning algorithms are implemented in this repository.

- [DQN — Mnih et al. (2015)](https://doi.org/10.1038/nature14236)
- [Double DQN — van Hasselt et al. (2016)](https://arxiv.org/abs/1509.06461)
- [Dueling DQN — Wang et al. (2016)](https://proceedings.mlr.press/v48/wangf16.html)
- [Prioritised Experience Replay — Schaul et al. (2016)](https://arxiv.org/abs/1511.05952)
- [Rainbow — Hessel et al. (2018)](https://arxiv.org/abs/1710.02298) (combined extensions and multi-step learning)
