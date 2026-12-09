# Pixel-based Flappy Bird DQN

A PyTorch implementation of Deep Q-Network (DQN) for Flappy Bird, with a shared framework for training, evaluating and comparing DQN-family agents. The agent learns from rendered game frames rather than numerical game-state features.

## Features

- Pixel observations: four consecutive 84 × 84 grayscale frames.
- Custom DQN with a CNN, experience replay, target network, Huber loss and gradient clipping.
- Epsilon-greedy exploration with a configurable biased action distribution.
- Reward shaping using custom Gymnasium wrappers.
- Periodic greedy evaluation, including raw episode results and summary statistics.
- Initial, intermediate, best, latest and final model checkpoints.
- Automatic experiment metadata and configuration checks when resuming.
- Training and evaluation plots, visual gameplay and a shared agent registry for future DQN variants.

## Setup

Requires Python 3.11 and pip. Run all commands from the project root.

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
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Training automatically uses CUDA if available; otherwise, it uses the CPU. For NVIDIA GPU support, install the appropriate build using the [PyTorch installation selector](https://pytorch.org/get-started/locally/).

Use `deactivate` to exit the virtual environment.

## Usage

### Training

```bash
python train.py --agent dqn --run dqn_seed42 --seed 42 --steps 1000000
```

Use a unique run name for each independent experiment. A step corresponds to one environment frame and one action decision; frame stacking does not skip frames.

Resume the same experiment:

```bash
python train.py --resume --run dqn_seed42 --seed 42 --steps 1500000
```

`--steps` is the total target, not additional steps. Epsilon continues from the restored step. Keep the original experimental settings when resuming.

| Argument | Default | Description |
|---|---|---|
| `--agent` | `dqn` / auto on resume | Registered algorithm |
| `--run` | `dqn_seed42` | Experiment name |
| `--steps` | `500000` | Total training-step target |
| `--seed` | `42` | Training seed |
| `--resume` | Off | Resume the latest checkpoint |
| `--device` | CUDA if available, otherwise CPU | Compute device (`cpu`, `cuda`) |
| `--pipe-gap` | `100` | Training and validation pipe gap in pixels |
| `--eval-every` | `50000` | Evaluation interval in training steps; `0` disables evaluation |
| `--eval-episodes` | `50` | Episodes per periodic evaluation |
| `--eval-seed` | `10000` | Base validation seed |

Periodic evaluation uses a separate environment and a greedy policy (epsilon zero). It runs at step zero, each scheduled interval and normal completion. Evaluation steps do not count towards the training budget.

### Evaluation

```bash
python evaluate.py --checkpoint checkpoints/dqn_seed42/dqn_final.pth --episodes 200 --seed 20000 --output results/dqn_seed42/final_test.csv
```

Evaluate the uniform random baseline:

```bash
python evaluate.py --random --episodes 200 --seed 20000 --output results/random_test.csv
```

Test robustness at a different pipe gap:

```bash
python evaluate.py --checkpoint checkpoints/dqn_seed42/dqn_final.pth --pipe-gap 80 --episodes 200 --seed 20000 --output results/dqn_seed42/gap80.csv
```

| Argument | Default | Description |
|---|---|---|
| `--checkpoint` | `checkpoints/dqn_seed42/dqn_latest.pth` | Model checkpoint |
| `--agent` | Auto | Infer algorithm from checkpoint unless explicitly specified |
| `--episodes` | `100` | Number of evaluation episodes |
| `--seed` | `10000` | Base evaluation seed |
| `--pipe-gap` | `100` | Evaluation pipe gap in pixels |
| `--random` | Off | Use uniform random actions instead of a model |
| `--output` | None | Save individual results to a CSV and summary to a sibling `_summary.csv` |

Evaluation reports mean, median and standard deviation of pipes passed, and mean cumulative episode return. Output CSVs are optional and existing files are not overwritten. Evaluation runs on CPU.

### Playback

```bash
# Before training
python play.py --checkpoint checkpoints/dqn_seed42/milestones/step_000000000.pth

# Intermediate policy
python play.py --checkpoint checkpoints/dqn_seed42/milestones/step_000100000.pth

# After training
python play.py --checkpoint checkpoints/dqn_seed42/dqn_final.pth

# Uniform random baseline
python play.py --random
```

| Argument | Default | Description |
|---|---|---|
| `--checkpoint` | `checkpoints/dqn_seed42/dqn_latest.pth` | Model checkpoint |
| `--agent` | Auto | Agent algorithm |
| `--episodes` | `5` | Episodes to display |
| `--seed` | `10000` | Base environment seed |
| `--pipe-gap` | `100` | Pipe gap in pixels |
| `--random` | Off | Display uniform random play |

Playback uses OpenCV on CPU and displays the score, algorithm and checkpoint step. Press `Q` to quit. Automatic video recording is not currently implemented.

### Plotting

```bash
python plot.py --run dqn_seed42
python plot_evaluation.py --run dqn_seed42
```

Both scripts accept `--run` (default: `dqn_seed42`). Outputs are saved in the run's results directory:

- `learning_curve.png`: training scores and a moving average over up to 100 episodes, including exploration.
- `evaluation_curve.png`: greedy evaluation mean and median scores, with episode-level standard deviation shading (not a confidence interval).

All four scripts support `--help` for their complete command-line options.

## Configuration

Defaults are defined in `config.py`. Command-line arguments override the corresponding training or evaluation defaults.

| Setting | Default | Purpose |
|---|---:|---|
| `FRAME_SIZE` | 84 | Grayscale image dimensions |
| `FRAME_STACK` | 4 | Frames per observation |
| `GAMMA` | 0.99 | Discount factor |
| `LEARNING_RATE` | 0.0001 | Adam learning rate |
| `BATCH_SIZE` | 32 | Replay minibatch size |
| `BUFFER_SIZE` | 20000 | Replay capacity |
| `WARMUP_STEPS` | 5000 | Minimum replay size before learning |
| `TRAIN_EVERY` | 4 | Optimisation interval in steps |
| `TARGET_UPDATE` | 2000 | Target network synchronisation interval |
| `EPSILON_START` | 1.0 | Initial exploration probability |
| `EPSILON_END` | 0.10 | Minimum exploration probability |
| `EPSILON_DECAY_STEPS` | 500000 | Linear epsilon decay duration |
| `RANDOM_FLAP_PROB` | 0.10 | Flap probability during exploration |
| `MAX_EPISODE_STEPS` | 10000 | Episode time limit in steps |
| `CHECKPOINT_EVERY` | 10000 | Latest checkpoint save interval |
| `EVAL_EVERY` | 50000 | Periodic evaluation interval |
| `EVAL_EPISODES` | 50 | Episodes per validation batch |
| `EVAL_SEED` | 10000 | Base validation seed |
| `PIPE_GAP` | 100 | Default pipe gap in pixels |
| `PIPE_REWARD` | 5.0 | Shaped pipe-passing reward |
| `SURVIVAL_REWARD` | 0.01 | Shaped ordinary survival reward |

### Biased random exploration

With probability epsilon, the agent explores; otherwise, it selects the action with the highest Q-value. During exploration, action 1 (flap) is sampled with probability `RANDOM_FLAP_PROB`, and action 0 (idle) otherwise.

The default 10% flap / 90% idle distribution reduces excessive random flapping compared with uniform 50/50 exploration. Preliminary project observations suggest improved learning efficiency; controlled multi-seed experiments are needed to establish the effect. The bias does not constrain greedy actions. Set `RANDOM_FLAP_PROB = 0.50` for conventional uniform exploration. The `--random` evaluation and playback baseline remains uniform regardless of this setting.

### Rewards

The wrapper maps ordinary positive survival rewards to `+0.01` and pipe rewards to `+5.0`; negative rewards from the underlying environment remain unchanged (including collision and above-screen penalties). Compare pipe scores rather than shaped returns when experiments use different reward functions.

## Experiment outputs

```text
checkpoints/<run>/
├── dqn_latest.pth
├── dqn_best.pth
├── dqn_final.pth
└── milestones/
    ├── step_000000000.pth
    ├── step_000050000.pth
    └── ...
results/<run>/
├── run_config.json
├── training_log.csv
├── evaluation_log.csv
├── evaluation_episodes.csv
├── learning_curve.png
└── evaluation_curve.png
```

| File | Contents |
|---|---|
| `training_log.csv` | Completed training episodes: step, episode, score, return, epsilon and latest minibatch loss |
| `evaluation_log.csv` | Evaluation milestone summary: score/return statistics, episode count and training epsilon |
| `evaluation_episodes.csv` | Individual scores, returns, lengths, seeds, termination flags, gap and algorithm |
| `run_config.json` | Hyperparameters, experimental protocol, session arguments, software/device information, Git revision and source hashes |
| `dqn_latest.pth` | Latest resumable checkpoint |
| `dqn_best.pth` | Highest mean validation score among eligible milestones |
| `dqn_final.pth` | Checkpoint at normal completion of the requested budget |
| `milestones/` | Historical checkpoints at start/resume, evaluation intervals and normal completion |

Checkpoints store model weights, target weights, optimizer state, algorithm and training counters. The replay buffer, RNG states and unfinished episode are not restored. Resumed training therefore is not bit-identical to uninterrupted training; the buffer must refill before updates resume. The framework checks protocol consistency and archives records ahead of a restored checkpoint under `recovery/` when necessary. Legacy DQN checkpoints are supported, but their earlier configurations and missing historical evaluations cannot be reconstructed.

## Project structure

```text
agents/
    dqn.py              # Vanilla DQN and extension hooks
    factory.py          # Agent registry and checkpoint loading
    network.py          # CNN architecture
    replay_buffer.py    # Experience replay
environments/
    flappy_bird.py      # Observation and reward wrappers
utils/
    evaluation.py       # Shared greedy/random evaluation
    experiment.py       # Metadata, CSVs and checkpoint management
tests/
    test_framework.py   # Framework tests
config.py               # Defaults
train.py                # Shared training loop
evaluate.py             # Standalone evaluation
play.py                 # Visual playback
plot.py                 # Training curves
plot_evaluation.py      # Evaluation curves
requirements.txt
```

## Reproducing experiments

1. Commit the source and record the experimental configuration. Use separate run names for independent seeds and algorithm variants.
2. Train with the same environment-step budget, reward function and validation protocol when comparing methods.
3. Use fixed validation seeds for periodic evaluation and separate held-out seeds (e.g. starting at 20000) for final tests. Evaluate all agents and baselines under matching conditions.
4. Repeat with multiple independent training seeds (e.g. 42, 43 and 44). Preserve raw results, checkpoints and the code revision.
5. Generate learning curves and compare final checkpoints at the same budget. For non-default training gaps, explicitly pass the intended gap during standalone evaluation and playback.
