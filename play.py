import argparse
from contextlib import nullcontext
import cv2
import torch

from agents.factory import AGENTS, load_agent
from environments.flappy_bird import make_env
from config import PIPE_GAP


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--checkpoint')
    group.add_argument('--random', action='store_true')
    parser.add_argument('--episodes', type=int, default=5)
    parser.add_argument('--seed', type=int, default=10000)
    parser.add_argument('--pipe-gap', type=int, default=PIPE_GAP)
    parser.add_argument('--agent', choices=sorted(AGENTS), help='Automatically detected by default')
    args = parser.parse_args()
    if args.episodes <= 0 or args.seed < 0 or args.pipe_gap <= 0:
        parser.error('Invalid playback settings.')
    torch.set_num_threads(2)
    agent, step = None, 0
    if not args.random:
        agent, step, _ = load_agent(args.checkpoint, 'cpu', args.agent)
    env = make_env(pipe_gap=args.pipe_gap)
    mode = agent.evaluation_mode() if agent is not None else nullcontext()
    try:
        with mode:
            for episode in range(args.episodes):
                state, info = env.reset(seed=args.seed + episode)
                env.action_space.seed(args.seed + episode)
                done = False
                while not done:
                    image = cv2.cvtColor(env.render(), cv2.COLOR_RGB2BGR)
                    cv2.putText(image, f"Score: {info.get('score', 0)}", (10, 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
                    label = 'Random' if agent is None else f'{agent.algorithm} | step {step}'
                    cv2.putText(image, label, (10, 48), cv2.FONT_HERSHEY_SIMPLEX,
                                0.5, (0, 0, 0), 1)
                    cv2.imshow('Flappy Bird RL (Q to quit)', image)
                    if cv2.waitKey(33) & 0xff == ord('q'):
                        return
                    action = env.action_space.sample() if args.random else agent.greedy_action(state)
                    state, _, terminated, truncated, info = env.step(action)
                    done = terminated or truncated
                print(f"Episode {episode + 1}: {info.get('score', 0)} pipes")
    finally:
        env.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
