
import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch

from agents.dqn import DQNAgent
from environments.flappy_bird import make_env
from config import (
    TRAIN_EVERY,
    TARGET_UPDATE,
    CHECKPOINT_EVERY,
    EVAL_EVERY,
    EVAL_EPISODES,
    EVAL_SEED
)


def evaluate_policy(agent, env, episodes, seed):
    """
    Evaluate the current DQN policy without exploration.
    Does not modify the training environment or replay buffer.
    """

    scores = []
    returns = []

    was_training = agent.online.training
    agent.online.eval()

    try:
        with torch.no_grad():
            for i in range(episodes):
                state, info = env.reset(seed=seed + i)
                total_return = 0.0

                while True:
                    # Select the highest-Q-value action.
                    # No epsilon exploration is used.
                    state_tensor = torch.as_tensor(
                        state,
                        device=agent.device
                    ).unsqueeze(0)

                    action = int(
                        agent.online(state_tensor)
                        .argmax(dim=1).item()
                    )

                    state, reward, terminated, truncated, info = (
                        env.step(action)
                    )

                    total_return += reward

                    if terminated or truncated:
                        break

                scores.append(info.get('score', 0))
                returns.append(total_return)

    finally:
        # Restore the network's previous mode.
        if was_training:
            agent.online.train()

    return {
        'mean_score': float(np.mean(scores)),
        'median_score': float(np.median(scores)),
        'std_score': float(np.std(scores)),
        'mean_return': float(np.mean(returns)),
        'std_return': float(np.std(returns))
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--steps',
        type=int,
        default=500000,
        help='Total training-step target'
    )
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--run', default='dqn_seed42')
    parser.add_argument(
        '--device',
        default='cuda' if torch.cuda.is_available() else 'cpu'
    )

    # Evaluation arguments
    parser.add_argument(
        '--eval-every',
        type=int,
        default=EVAL_EVERY,
        help='Evaluate every X training steps; 0 disables evaluation'
    )
    parser.add_argument(
        '--eval-episodes',
        type=int,
        default=EVAL_EPISODES,
        help='Number of episodes per evaluation'
    )
    parser.add_argument(
        '--eval-seed',
        type=int,
        default=EVAL_SEED
    )

    args = parser.parse_args()

    if args.eval_every < 0 or args.eval_episodes <= 0:
        raise SystemExit('Invalid evaluation settings.')

    if args.device == 'cpu':
        torch.set_num_threads(2)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    env = make_env()
    eval_env = make_env() if args.eval_every > 0 else None

    agent = DQNAgent(torch.device(args.device))

    directory = Path('checkpoints') / args.run
    path = directory / 'dqn_latest.pth'

    log_dir = Path('results') / args.run
    log_dir.mkdir(parents=True, exist_ok=True)

    log_path = log_dir / 'training_log.csv'
    eval_log_path = log_dir / 'evaluation_log.csv'

    step, episode = 0, 0

    if args.resume:
        step, episode = agent.load(path, resume=True)
        print(f'Resumed at step {step}; replay buffer will refill.')

    elif path.exists() or log_path.exists() or eval_log_path.exists():
        raise SystemExit(
            'Run already exists. Use --resume or choose a new --run name.'
        )

    state, _ = env.reset(seed=args.seed + episode)

    reward_sum = 0.0
    loss = None

    print(f'Device: {args.device} | Starting at step {step}')

    try:
        training_mode = 'a' if args.resume else 'w'
        evaluation_mode = 'a' if args.resume else 'w'

        with (
            log_path.open(training_mode, newline='') as f,
            eval_log_path.open(evaluation_mode, newline='') as ef
        ):
            writer = csv.writer(f)
            eval_writer = csv.writer(ef)

            if f.tell() == 0:
                writer.writerow([
                    'step',
                    'episode',
                    'score',
                    'return',
                    'epsilon',
                    'loss'
                ])

            if ef.tell() == 0:
                eval_writer.writerow([
                    'step',
                    'episode',
                    'eval_episodes',
                    'mean_score',
                    'median_score',
                    'std_score',
                    'mean_return',
                    'std_return',
                    'epsilon'
                ])

            while step < args.steps:

                # Normal DQN training
                epsilon = agent.epsilon(step)
                action = agent.choose_action(state, epsilon)

                next_state, reward, terminated, truncated, info = (
                    env.step(action)
                )

                agent.replay.add(
                    state,
                    action,
                    reward,
                    next_state,
                    terminated
                )

                step += 1
                reward_sum += reward
                state = next_state

                if step % TRAIN_EVERY == 0:
                    loss = agent.learn()

                if step % TARGET_UPDATE == 0:
                    agent.sync_target()

                # Record completed training episodes
                if terminated or truncated:
                    episode += 1
                    score = info.get('score', 0)

                    writer.writerow([
                        step,
                        episode,
                        score,
                        reward_sum,
                        epsilon,
                        loss
                    ])
                    f.flush()

                    if episode % 20 == 0:
                        print(
                            f'Step {step:7d} | Episode {episode:5d} '
                            f'| Score {score:4d} | Eps {epsilon:.3f}',
                            flush=True
                        )

                    state, _ = env.reset(seed=args.seed + episode)
                    reward_sum = 0.0

                # Periodic evaluation
                if (
                    args.eval_every > 0
                    and step % args.eval_every == 0
                ):
                    print(
                        f'\nEvaluating at step {step} '
                        f'over {args.eval_episodes} episodes...'
                    )

                    metrics = evaluate_policy(
                        agent,
                        eval_env,
                        args.eval_episodes,
                        args.eval_seed
                    )

                    eval_writer.writerow([
                        step,
                        episode,
                        args.eval_episodes,
                        metrics['mean_score'],
                        metrics['median_score'],
                        metrics['std_score'],
                        metrics['mean_return'],
                        metrics['std_return'],
                        agent.epsilon(step)
                    ])

                    ef.flush()

                    print(
                        f"[Evaluation] Step {step} | "
                        f"Mean pipes: {metrics['mean_score']:.2f} | "
                        f"Median: {metrics['median_score']:.2f} | "
                        f"Std: {metrics['std_score']:.2f} | "
                        f"Mean return: {metrics['mean_return']:.2f}\n",
                        flush=True
                    )

                # Save training checkpoint
                if step % CHECKPOINT_EVERY == 0:
                    agent.save(path, step, episode)
                    print(f'Saved checkpoint at {step}', flush=True)

    except KeyboardInterrupt:
        print('\nTraining interrupted; saving checkpoint.')

    finally:
        agent.save(path, step, episode)
        env.close()

        if eval_env is not None:
            eval_env.close()

    print(f'Checkpoint: {path}')
    print(f'Training log: {log_path}')
    print(f'Evaluation log: {eval_log_path}')


if __name__ == '__main__':
    main()
