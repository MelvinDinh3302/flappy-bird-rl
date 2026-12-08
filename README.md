# Pixel-based Flappy Bird DQN

A PyTorch implementation of standard DQN. The environment is the unmodified `flappy-bird-gymnasium` package. The network sees only stacks of rendered grayscale frames.

## Setup

### Prerequisites

- Python 3.11
- pip

Run the commands from the project root directory (the folder containing `requirements.txt`).

### 1. Create a virtual environment

Choose the command for your operating system:

**Windows (PowerShell):**
```bash
py -3.11 -m venv .venv
```

**macOS / Linux:**
```bash
python3.11 -m venv .venv
```

If `python3.11` is not available on macOS/Linux, use `python3` if it points to Python 3.11.

### 2. Activate the virtual environment

Choose the command for your terminal:

**Windows (PowerShell):**
```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
source .venv/bin/activate
```

After activation, your terminal prompt should show `(.venv)`.

### 3. Install dependencies

These commands are the same on all platforms:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Optional: GPU acceleration

For a supported NVIDIA GPU, install the appropriate CUDA-enabled PyTorch build using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/). Otherwise, install the standard dependencies above and run on the available CPU device.

### 5. Deactivate the virtual environment

When you are finished, run:

```bash
deactivate
```

## Run

```bash
python play.py --random
python train.py --steps 10000
python train.py --resume --steps 500000
python play.py
python evaluate.py --random --episodes 100
python evaluate.py --episodes 100
python plot.py
```

`--steps` is the total step target, not additional steps. Use `--run dqn_seed43 --seed 43` to create a separate run. Use `--checkpoint checkpoints/dqn_seed43/dqn_latest.pth` to play/evaluate that run. `--pipe-gap` on evaluate.py lets you test a trained policy at another gap width. Evaluation uses no exploration or learning (except when explicitly requesting the random baseline).

## Persistence and limitation

`dqn_latest.pth` stores the online and target network weights, optimizer, step and episode counters. It is saved every 10,000 steps and on normal completion or Ctrl+C. The replay buffer, RNG states, and live episode are not saved. Resuming starts a new episode and refills replay with random actions, so it is not bit-for-bit identical to uninterrupted training. A power failure can lose steps since the last checkpoint. The replay buffer stores uint8 image stacks and can consume hundreds of MB of RAM. Training uses offscreen RGB rendering, playback uses OpenCV on a desktop. 
