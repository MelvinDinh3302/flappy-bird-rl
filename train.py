import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch

from agents.factory import AGENTS, create_agent, load_agent
from environments.flappy_bird import make_env
from config import (TRAIN_EVERY, TARGET_UPDATE, CHECKPOINT_EVERY,
                    EVAL_EVERY, EVAL_EPISODES, EVAL_SEED, PIPE_GAP)
from utils.evaluation import evaluate_policy, print_summary
from utils.experiment import (TRAIN_FIELDS, save_run_config, upsert_evaluation,
                              evaluation_complete, milestone_path, refresh_best,
                              reconcile_resume, atomic_copy)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=500000,
                        help='Total training-step target')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--run', default='dqn_seed42')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--agent', choices=sorted(AGENTS),
                        help='Default: dqn for new runs; checkpoint algorithm on resume')
    parser.add_argument('--pipe-gap', type=int, default=PIPE_GAP)
    parser.add_argument('--eval-every', type=int, default=EVAL_EVERY,
                        help='Evaluate every X training steps; 0 disables evaluation')
    parser.add_argument('--eval-episodes', type=int, default=EVAL_EPISODES)
    parser.add_argument('--eval-seed', type=int, default=EVAL_SEED)
    args = parser.parse_args()
    if (args.steps < 0 or args.eval_every < 0 or args.eval_episodes <= 0
            or args.pipe_gap <= 0 or args.seed < 0 or args.eval_seed < 0):
        parser.error('Invalid training or evaluation settings.')

    directory = Path('checkpoints') / args.run
    path = directory / 'dqn_latest.pth'
    log_dir = Path('results') / args.run
    log_path = log_dir / 'training_log.csv'
    config_path = log_dir / 'run_config.json'
    if not args.resume and (directory.exists() or log_dir.exists()):
        raise SystemExit('Run already exists. Use --resume or choose a new --run name.')
    if args.resume and not path.exists():
        raise SystemExit(f'Checkpoint not found: {path}')

    if torch.device(args.device).type == 'cpu':
        torch.set_num_threads(2)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    step, episode = 0, 0
    if args.resume:
        agent, step, episode = load_agent(path, args.device, args.agent, resume=True)
        print(f'Resumed at step {step}; replay buffer will refill.')
    else:
        agent = create_agent(args.agent or 'dqn', args.device)
    args.agent = agent.algorithm
    if args.steps < step:
        parser.error(f'Target {args.steps} is below restored step {step}.')

    save_run_config(config_path, args, agent.algorithm, step)
    if args.resume:
        reconcile_resume(directory, log_dir, step)

    env = make_env(pipe_gap=args.pipe_gap)
    eval_env = make_env(pipe_gap=args.pipe_gap) if args.eval_every > 0 else None
    state, _ = env.reset(seed=args.seed + episode)
    reward_sum = 0.0
    loss = None

    def save_milestone():
        # Save weights and counters before evaluation, so the evaluation is
        # tied to a recoverable checkpoint even if the process is interrupted.
        agent.save(milestone_path(directory, step), step, episode)
        agent.save(path, step, episode)

    def evaluate_current():
        save_milestone()
        if eval_env is None:
            return
        if not evaluation_complete(log_dir, step, args.eval_episodes,
                                   args.eval_seed, args.pipe_gap):
            print(f'\nEvaluating at step {step} over {args.eval_episodes} episodes...',
                  flush=True)
            summary, details = evaluate_policy(agent, eval_env, args.eval_episodes,
                                               args.eval_seed, args.pipe_gap, step, episode)
            upsert_evaluation(log_dir, summary, details)
            print_summary(summary)
        best = refresh_best(directory, log_dir, step, args.eval_episodes,
                            args.eval_seed, args.pipe_gap)
        if best is not None:
            print(f'Best saved validation checkpoint: step {best[0]}, mean={best[1]:.2f}',
                  flush=True)

    print(f'Agent: {args.agent} | Device: {args.device} | Starting at step {step}')
    try:
        with log_path.open('a' if args.resume else 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            if f.tell() == 0:
                writer.writerow(TRAIN_FIELDS)
                f.flush()

            # Step zero for new runs; current checkpoint for resumed runs.
            # If this step already has a complete evaluation, reuse the data.
            evaluate_current()
            if eval_env is None and args.resume:
                refresh_best(directory, log_dir, step, args.eval_episodes,
                             args.eval_seed, args.pipe_gap)

            while step < args.steps:
                epsilon = agent.epsilon(step)
                action = agent.choose_action(state, epsilon)
                next_state, reward, terminated, truncated, info = env.step(action)
                agent.observe(state, action, reward, next_state,
                              terminated, truncated)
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
                        print(f'Step {step:7d} | Episode {episode:5d} '
                              f'| Score {score:4d} | Eps {epsilon:.3f}', flush=True)
                    state, _ = env.reset(seed=args.seed + episode)
                    reward_sum = 0.0

                if args.eval_every > 0 and step % args.eval_every == 0:
                    evaluate_current()
                elif step % CHECKPOINT_EVERY == 0:
                    agent.save(path, step, episode)
                    print(f'Saved checkpoint at {step}', flush=True)

            # Also evaluate a final step that is not an interval multiple.
            evaluate_current()
            atomic_copy(milestone_path(directory, step), directory / 'dqn_final.pth')

    except KeyboardInterrupt:
        print('\nTraining interrupted; saving latest checkpoint.')
    finally:
        agent.save(path, step, episode)
        env.close()
        if eval_env is not None:
            eval_env.close()
    print(f'Checkpoint: {path}')
    print(f'Training log: {log_path}')
    if eval_env is not None:
        print(f'Evaluation log: {log_dir / "evaluation_log.csv"}')
        print(f'Raw evaluation episodes: {log_dir / "evaluation_episodes.csv"}')
    print(f'Run configuration: {config_path}')


if __name__ == '__main__':
    main()
