"""Evaluation shared by training and standalone evaluation."""
from contextlib import nullcontext
import numpy as np


DETAIL_FIELDS = ['step', 'episode', 'eval_episode', 'eval_seed', 'score',
                 'return', 'episode_steps', 'terminated', 'truncated',
                 'pipe_gap', 'agent']
SUMMARY_FIELDS = ['step', 'episode', 'eval_episodes', 'mean_score',
                  'median_score', 'std_score', 'mean_return', 'std_return', 'epsilon']


def evaluate_policy(agent, env, episodes, seed, pipe_gap, step=0, episode=0):
    """Return a summary and one row per complete evaluation episode.

    agent=None selects the uniform random baseline. Evaluation does not train
    or change the agent's replay buffer. Use an environment separate from training.
    """
    if episodes <= 0:
        raise ValueError('Evaluation episodes must be positive.')
    rows = []
    mode = agent.evaluation_mode() if agent is not None else nullcontext()
    with mode:
        for i in range(episodes):
            episode_seed = seed + i
            state, _ = env.reset(seed=episode_seed)
            env.action_space.seed(episode_seed)
            total_return = 0.0
            length = 0
            while True:
                action = (agent.greedy_action(state) if agent is not None
                          else env.action_space.sample())
                state, reward, terminated, truncated, info = env.step(action)
                total_return += reward
                length += 1
                if terminated or truncated:
                    break
            rows.append({'step': step, 'episode': episode,
                         'eval_episode': i + 1, 'eval_seed': episode_seed,
                         'score': int(info.get('score', 0)), 'return': float(total_return),
                         'episode_steps': length, 'terminated': bool(terminated),
                         'truncated': bool(truncated), 'pipe_gap': pipe_gap,
                         'agent': agent.algorithm if agent is not None else 'random'})
    scores = [r['score'] for r in rows]
    returns = [r['return'] for r in rows]
    summary = {'step': step, 'episode': episode, 'eval_episodes': episodes,
               'mean_score': float(np.mean(scores)),
               'median_score': float(np.median(scores)),
               'std_score': float(np.std(scores)),
               'mean_return': float(np.mean(returns)),
               'std_return': float(np.std(returns)),
               # Training epsilon at this checkpoint; evaluation epsilon is zero.
               'epsilon': agent.epsilon(step) if agent is not None else ''}
    return summary, rows


def print_summary(summary):
    print(f"Pipes: mean={summary['mean_score']:.2f}, "
          f"median={summary['median_score']:.2f}, std={summary['std_score']:.2f}")
    print(f"Return: mean={summary['mean_return']:.2f}; episodes={summary['eval_episodes']}")
