import argparse
import cv2
import torch
from agents.dqn import DQNAgent
from environments.flappy_bird import make_env


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default='checkpoints/dqn_seed42/dqn_latest.pth')
    parser.add_argument('--random', action='store_true')
    parser.add_argument('--episodes', type=int, default=5)
    parser.add_argument('--seed', type=int, default=10000)
    args = parser.parse_args()
    torch.set_num_threads(2)
    env = make_env()
    agent = DQNAgent(torch.device('cpu'))
    if not args.random:
        agent.load(args.checkpoint)
        agent.online.eval()
    try:
        for episode in range(args.episodes):
            state, info = env.reset(seed=args.seed + episode)
            env.action_space.seed(args.seed + episode)
            done = False
            while not done:
                image = cv2.cvtColor(env.render(), cv2.COLOR_RGB2BGR)
                cv2.putText(image, f"Score: {info.get('score', 0)}", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
                cv2.imshow('Flappy Bird DQN (Q to quit)', image)
                if cv2.waitKey(33) & 0xff == ord('q'):
                    return
                action = env.action_space.sample() if args.random else agent.choose_action(state)
                state, _, terminated, truncated, info = env.step(action)
                done = terminated or truncated
            print(f"Episode {episode + 1}: {info.get('score', 0)} pipes")
    finally:
        env.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
