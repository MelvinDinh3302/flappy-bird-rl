import argparse
import numpy as np
import torch
from agents.dqn import DQNAgent
from environments.flappy_bird import make_env


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default='checkpoints/dqn_seed42/dqn_latest.pth')
    parser.add_argument('--episodes', type=int, default=100)
    parser.add_argument('--seed', type=int, default=10000)
    parser.add_argument('--pipe-gap', type=int, default=100)
    parser.add_argument('--random', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    env = make_env(pipe_gap=args.pipe_gap)
    agent = DQNAgent(torch.device('cpu'))
    if not args.random:
        agent.load(args.checkpoint)
        agent.online.eval()
    scores, returns = [], []
    try:
        for i in range(args.episodes):
            state, info = env.reset(seed=args.seed + i)
            env.action_space.seed(args.seed + i)
            total = 0.0
            while True:
                action = env.action_space.sample() if args.random else agent.choose_action(state)
                state, reward, terminated, truncated, info = env.step(action)
                total += reward
                if terminated or truncated:
                    break
            scores.append(info.get('score', 0))
            returns.append(total)
    finally:
        env.close()
    print(f'Pipes: mean={np.mean(scores):.2f}, median={np.median(scores):.2f}, std={np.std(scores):.2f}')
    print(f'Return: mean={np.mean(returns):.2f}; episodes={len(scores)}')


if __name__ == '__main__':
    main()
