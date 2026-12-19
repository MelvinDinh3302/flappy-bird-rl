import argparse
from pathlib import Path
import torch

from agents.factory import AGENTS, load_agent
from environments.flappy_bird import make_env
from config import PIPE_GAP
from utils.evaluation import evaluate_policy, print_summary, DETAIL_FIELDS, SUMMARY_FIELDS
from utils.experiment import write_rows


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--checkpoint')
    group.add_argument('--random', action='store_true')
    parser.add_argument('--episodes', type=int, default=100)
    parser.add_argument('--seed', type=int, default=10000)
    parser.add_argument('--pipe-gap', type=int, default=PIPE_GAP)
    parser.add_argument('--agent', choices=sorted(AGENTS), help='Automatically detected by default')
    parser.add_argument('--output', type=Path, help='Optional CSV for individual evaluation episodes')
    args = parser.parse_args()
    if args.episodes <= 0 or args.seed < 0 or args.pipe_gap <= 0:
        parser.error('Invalid evaluation settings.')
    if args.output is not None:
        if args.output.suffix.lower() != '.csv':
            parser.error('--output must be a CSV filename.')
        summary_path = args.output.with_name(args.output.stem + '_summary.csv')
        if args.output.exists() or summary_path.exists():
            raise SystemExit('Output already exists. Choose a different filename.')
    torch.set_num_threads(2)
    agent, step, episode = None, 0, 0
    if not args.random:
        agent, step, episode = load_agent(args.checkpoint, 'cpu', args.agent)
    env = make_env(pipe_gap=args.pipe_gap)
    try:
        summary, details = evaluate_policy(agent, env, args.episodes, args.seed,
                                           args.pipe_gap, step, episode)
    finally:
        env.close()
    print_summary(summary)
    if args.output is not None:
        write_rows(args.output, DETAIL_FIELDS, details)
        write_rows(summary_path, SUMMARY_FIELDS, [summary])
        print(f'Episodes: {args.output}\nSummary: {summary_path}')


if __name__ == '__main__':
    main()
