import argparse
import csv
import random
from pathlib import Path
import numpy as np
import torch
from agents.dqn import DQNAgent
from environments.flappy_bird import make_env
from config import TRAIN_EVERY, TARGET_UPDATE, CHECKPOINT_EVERY, WARMUP_STEPS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=500000, help='Total step target, including previous steps')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--run', default='dqn_seed42')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if args.device == 'cpu':
        torch.set_num_threads(2)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    env = make_env()
    agent = DQNAgent(torch.device(args.device))
    directory = Path('checkpoints') / args.run
    path = directory / 'dqn_latest.pth'
    log_dir = Path('results') / args.run
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / 'training_log.csv'
    step, episode = 0, 0
    if args.resume:
        step, episode = agent.load(path, resume=True)
        print(f'Resumed at step {step}; replay buffer will refill.')
    elif path.exists() or log_path.exists():
        raise SystemExit('Run already exists. Use --resume or choose a new --run name.')
    state, _ = env.reset(seed=args.seed + episode)
    reward_sum = 0.0
    start_step = step
    loss = None
    print(f'Device: {args.device} | Starting at step {step}')
    try:
        with log_path.open('a' if args.resume else 'w', newline='') as f:
            writer = csv.writer(f)
            if f.tell() == 0:
                writer.writerow(['step', 'episode', 'score', 'return', 'epsilon', 'loss'])
            while step < args.steps:
                epsilon = agent.epsilon(step)
                if step - start_step < WARMUP_STEPS:
                    epsilon = 1.0
                action = agent.choose_action(state, epsilon)
                next_state, reward, terminated, truncated, info = env.step(action)
                agent.replay.add(state, action, reward, next_state, terminated)
                step += 1
                reward_sum += reward
                state = next_state
                if step % TRAIN_EVERY == 0:
                    loss = agent.learn()
                if step % TARGET_UPDATE == 0:
                    agent.sync_target()
                if terminated or truncated:
                    episode += 1
                    score = info.get('score', 0)
                    writer.writerow([step, episode, score, reward_sum, epsilon, loss])
                    f.flush()
                    if episode % 20 == 0:
                        print(f'Step {step:7d} | Episode {episode:5d} | Score {score:4d} | Eps {epsilon:.3f}', flush=True)
                    state, _ = env.reset(seed=args.seed + episode)
                    reward_sum = 0.0
                if step % CHECKPOINT_EVERY == 0:
                    agent.save(path, step, episode)
                    print(f'Saved checkpoint at {step}', flush=True)
    except KeyboardInterrupt:
        print('\nTraining interrupted; saving checkpoint.')
    finally:
        agent.save(path, step, episode)
        env.close()
    print(f'Checkpoint: {path}')


if __name__ == '__main__':
    main()
