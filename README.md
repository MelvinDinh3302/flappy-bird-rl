# Pixel-based Flappy Bird DQN

A PyTorch implementation of a pixel-based Deep Q-Network (DQN) agent for Flappy Bird. The agent receives stacks of rendered grayscale game frames rather than the environment's structured game-state observations.

The project uses `flappy-bird-gymnasium` for the game environment and custom Gymnasium wrappers for image preprocessing, frame stacking, and reward shaping.

## Features

- **Pixel-based observations:** converts rendered RGB frames to grayscale, resizes them to `84 × 84`, and stacks four consecutive frames.
- **DQN:** uses a convolutional neural network (CNN), experience replay, a target network, Huber loss, and gradient clipping.
- **Epsilon-greedy exploration:** starts with high exploration and linearly reduces epsilon during training.
- **Biased random exploration (experimental):** when the agent chooses to explore, it can use a non-uniform action distribution. For example, with a 10% random-flap probability, an exploratory action has a 10% chance of flapping and a 90% chance of doing nothing. This is intended to make random exploration more suitable for Flappy Bird than choosing between the two actions with equal probability.
- **Reward shaping:** the environment wrapper changes positive rewards: passing a pipe receives `+5.0`, while an ordinary positive survival reward becomes `+0.01`. Negative rewards are left unchanged.
- **Checkpointing:** saves the model and optimizer state periodically so training can be resumed.
- **Evaluation and playback:** evaluates a trained policy, compares it with a random baseline, and displays gameplay.

> **Implementation note:** The biased exploration description assumes that `agents/dqn.py` has been updated to use `RANDOM_FLAP_PROB` as shown in [Biased random exploration](#biased-random-exploration). The default upstream `random.randrange(2)` implementation is uniform 50/50 exploration and does not implement this behaviour.

## Setup

### Prerequisites

- Python 3.11
- `pip`

Run commands from the project root directory (the folder containing `requirements.txt`).

### 1. Create a virtual environment

**Windows (PowerShell):**

```powershell
py -3.11 -m venv .venv
```

**macOS / Linux:**

```bash
python3.11 -m venv .venv
```

If `python3.11` is not available on macOS/Linux, use `python3` if it points to Python 3.11.

### 2. Activate the virtual environment

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

After activation, the terminal prompt should show `(.venv)`.

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Optional: GPU acceleration

The training script automatically selects CUDA when `torch.cuda.is_available()` is true. To use a supported NVIDIA GPU, install the appropriate CUDA-enabled PyTorch build using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/).

You can also explicitly select the device with `--device cuda` or `--device cpu` when running `train.py`.

### 5. Deactivate the virtual environment

```bash
deactivate
```

## Biased random exploration

The agent uses epsilon-greedy action selection:

- With probability `epsilon`, it explores by selecting a random action.
- With probability `1 - epsilon`, it selects the action with the highest predicted Q-value.

For Flappy Bird, uniform random exploration gives the agent a 50% chance of flapping and a 50% chance of doing nothing whenever it explores. That can produce excessive flapping. Biased random exploration changes the action distribution within the exploration branch.

For example, a 10% random-flap probability means:

| Exploratory action | Probability |
|---|---:|
| Flap (`action = 1`) | 10% |
| Do nothing (`action = 0`) | 90% |

To configure this behaviour, add the following to `config.py`:

```python
RANDOM_FLAP_PROB = 0.10
```

Then import `RANDOM_FLAP_PROB` in `agents/dqn.py` and use it in `DQNAgent.choose_action()`:

```python
def choose_action(self, state, epsilon=0.0):
    if random.random() < epsilon:
        if random.random() < RANDOM_FLAP_PROB:
            return 1
        return 0

    with torch.no_grad():
        x = torch.as_tensor(state, device=self.device).unsqueeze(0)
        return int(self.online(x).argmax(dim=1).item())
```

The probability applies **only when the agent explores**. It does not restrict the neural network's greedy action: when exploiting, the network can choose either action based on its learned Q-values.

For example, if `epsilon = 0.30` and `RANDOM_FLAP_PROB = 0.10`, then 30% of decisions enter the exploration branch. Within that branch, 10% are flaps and 90% are idle actions. The remaining 70% of decisions come from the neural network.

`RANDOM_FLAP_PROB` is an experimental setting, not a guaranteed optimum. Compare different values (for example, `0.05`, `0.10`, and `0.20`) using the same training budget and evaluation procedure to determine which works best.

The `--random` option in `play.py` and `evaluate.py` is a separate random baseline: it samples directly from the environment's action space and does not use the DQN's biased exploration policy.

## Running the project

### Training a new agent

```bash
python train.py --steps 500000 --seed 42 --run dqn_biased_10pct
```

This starts a new training run from scratch:

- Initialises new online and target networks.
- Creates a new optimizer and an empty replay buffer.
- Starts the global environment-step counter at zero.
- Uses the configured epsilon schedule and exploration policy.
- Saves checkpoints and logs under the selected run name.

Use a **new run name** for each independent experiment. The script prevents accidentally overwriting an existing run.

Examples:

```bash
# Train using the default settings
python train.py

# Train for 100,000 total environment steps
python train.py --steps 100000 --run dqn_100k

# Train for 500,000 steps with seed 43
python train.py --steps 500000 --seed 43 --run dqn_seed43

# Explicitly use the CPU
python train.py --steps 500000 --device cpu --run dqn_cpu

# Explicitly use CUDA
python train.py --steps 500000 --device cuda --run dqn_gpu
```

### Resuming an existing run

```bash
python train.py --resume --steps 500000 --seed 42 --run dqn_biased_10pct
```

`--steps` is the **total training-step target**, not the number of additional steps. If the checkpoint is already at 200,000 steps, the command above continues until the run reaches 500,000 steps.

The training script calculates epsilon from the restored global step. It does not need to reset epsilon to `1.0` when resuming.

### Evaluating an agent

Evaluation runs the policy without epsilon exploration or gradient updates.

```bash
# Evaluate the default checkpoint over 100 episodes
python evaluate.py --episodes 100

# Evaluate a specific experiment
python evaluate.py \
    --checkpoint checkpoints/dqn_biased_10pct/dqn_latest.pth \
    --episodes 100

# Evaluate the random-action baseline
python evaluate.py --random --episodes 100

# Evaluate a trained policy with a different pipe gap
python evaluate.py \
    --checkpoint checkpoints/dqn_biased_10pct/dqn_latest.pth \
    --pipe-gap 150 \
    --episodes 100

# Use a different evaluation seed
python evaluate.py --seed 12345 --episodes 100
```

The evaluation script reports the mean, median, and standard deviation of pipes passed, as well as the mean episode return.

`--pipe-gap` is currently available in `evaluate.py`; it does not change the training environment.

### Watching an agent play

```bash
# Watch the default checkpoint
python play.py

# Watch a particular trained agent
python play.py \
    --checkpoint checkpoints/dqn_biased_10pct/dqn_latest.pth \
    --episodes 10

# Watch a uniformly random baseline
python play.py --random --episodes 5
```

Press `Q` in the playback window to quit. Playback uses OpenCV and requires a desktop environment capable of displaying a window.

### Plotting a training run

```bash
# Plot the default run
python plot.py

# Plot a particular experiment
python plot.py --run dqn_biased_10pct
```

The plot is saved as:

```text
results/<run-name>/learning_curve.png
```

It shows episode scores and a moving average over up to 100 episodes.

### Getting command-line help

Each script supports `--help`:

```bash
python train.py --help
python evaluate.py --help
python play.py --help
python plot.py --help
```

## Command-line argument reference

### `train.py`

| Argument | Default | Description |
|---|---|---|
| `--steps` | `500000` | Total environment-step target, including steps already completed when resuming. |
| `--seed` | `42` | Random seed used to initialise Python, NumPy, PyTorch, and the initial environment reset. |
| `--resume` | Off | Load the checkpoint for the selected run and continue training. |
| `--run` | `dqn_seed42` | Run name used for checkpoint and result directories. |
| `--device` | `cuda` if available, otherwise `cpu` | Compute device: normally `cuda` or `cpu`. |

### `evaluate.py`

| Argument | Default | Description |
|---|---|---|
| `--checkpoint` | `checkpoints/dqn_seed42/dqn_latest.pth` | Model checkpoint to evaluate. |
| `--episodes` | `100` | Number of evaluation episodes. |
| `--seed` | `10000` | Base seed; each episode uses `seed + episode_index`. |
| `--pipe-gap` | `100` | Pipe-gap width used for evaluation. |
| `--random` | Off | Evaluate a uniformly random action policy instead of loading a checkpoint. |

### `play.py`

| Argument | Default | Description |
|---|---|---|
| `--checkpoint` | `checkpoints/dqn_seed42/dqn_latest.pth` | Model checkpoint to display. |
| `--random` | Off | Display a uniformly random action policy instead of loading a checkpoint. |
| `--episodes` | `5` | Number of episodes to play. |
| `--seed` | `10000` | Base seed; each episode uses `seed + episode_index`. |

### `plot.py`

| Argument | Default | Description |
|---|---|---|
| `--run` | `dqn_seed42` | Name of the run whose `training_log.csv` should be plotted. |

## Configuration (`config.py`)

These values are edited in `config.py`, not passed as command-line arguments.

| Setting | Current value | Description |
|---|---:|---|
| `FRAME_SIZE` | `84` | Width and height of each preprocessed grayscale frame. |
| `FRAME_STACK` | `4` | Number of consecutive frames in each observation. |
| `GAMMA` | `0.99` | Discount factor. |
| `LEARNING_RATE` | `0.0001` | Adam optimizer learning rate. |
| `BATCH_SIZE` | `32` | Number of replay transitions sampled per update. |
| `BUFFER_SIZE` | `20000` | Replay-buffer capacity. |
| `WARMUP_STEPS` | `5000` | Minimum replay transitions required before learning begins. |
| `TRAIN_EVERY` | `4` | Perform a learning update every four environment steps. |
| `TARGET_UPDATE` | `2000` | Synchronise the target network every 2,000 environment steps. |
| `EPSILON_START` | `1.0` | Initial exploration probability. |
| `EPSILON_END` | `0.10` | Minimum exploration probability. |
| `EPSILON_DECAY_STEPS` | `500000` | Number of environment steps over which epsilon decreases linearly. |
| `MAX_EPISODE_STEPS` | `10000` | Maximum number of steps in one episode. |
| `CHECKPOINT_EVERY` | `10000` | Save a checkpoint every 10,000 environment steps. |
| `RANDOM_FLAP_PROB` | `0.10` (if enabled) | Probability of choosing flap within the epsilon exploration branch. |

## Output files and experiment organisation

Each run has its own checkpoint and results directories:

```text
checkpoints/
└── dqn_biased_10pct/
    └── dqn_latest.pth

results/
└── dqn_biased_10pct/
    ├── training_log.csv
    └── learning_curve.png
```

The checkpoint stores:

- Online network weights.
- Target network weights.
- Optimizer state.
- Global environment-step counter.
- Episode counter.

The replay buffer, random-number-generator states, and in-progress episode are not saved. When resuming, training starts a new episode and the replay buffer must refill to the warmup threshold before gradient updates resume. The resumed run is therefore not bit-for-bit identical to uninterrupted training.

Checkpoints are saved every 10,000 environment steps and when training finishes normally or is interrupted with `Ctrl+C`. An unexpected power loss may lose progress since the last checkpoint.

The replay buffer stores image observations as `uint8` arrays and can use several hundred megabytes of RAM.

## Notes on steps and frames

One environment step corresponds to one game frame and one action decision. The agent receives a new frame after each action. The four-frame stack is the observation supplied to the CNN; it does not mean that the agent skips three frames between decisions.

Training runs the environment as quickly as the computer allows. The game's nominal frame rate should not be interpreted as the wall-clock training speed.

## Suggested experiment workflow

1. Create a new run name for each experimental configuration.
2. Train the agent for a fixed number of environment steps.
3. Evaluate it over the same number of episodes and with the same evaluation seeds.
4. Compare mean and median pipes passed, episode returns, and learning curves.
5. Repeat promising configurations with multiple random seeds.
6. Keep the reward function, network architecture, and other settings fixed when testing one exploration parameter at a time.

For example, compare random-flap probabilities of `0.05`, `0.10`, and `0.20` while keeping the training budget, epsilon schedule, reward function, and evaluation procedure the same.
