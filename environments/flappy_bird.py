from collections import deque

import cv2
import gymnasium as gym
import flappy_bird_gymnasium  # Registers FlappyBird-v0
import numpy as np

from config import (FRAME_SIZE, FRAME_STACK, MAX_EPISODE_STEPS,
                    PIPE_GAP, PIPE_REWARD, SURVIVAL_REWARD)


class PixelObservation(gym.Wrapper):
    """Replace numeric observations with stacks of grayscale screen images."""

    def __init__(self, env):
        super().__init__(env)
        self.frames = deque(maxlen=FRAME_STACK)
        self.observation_space = gym.spaces.Box(
            low=0, high=255,
            shape=(FRAME_STACK, FRAME_SIZE, FRAME_SIZE), dtype=np.uint8,
        )

    def get_frame(self):
        rgb = self.env.render()
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        return cv2.resize(gray, (FRAME_SIZE, FRAME_SIZE), interpolation=cv2.INTER_AREA)

    def reset(self, **kwargs):
        _, info = self.env.reset(**kwargs)
        self.frames.clear()
        frame = self.get_frame()
        for _ in range(FRAME_STACK):
            self.frames.append(frame)
        return np.stack(self.frames), info

    def step(self, action):
        _, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(self.get_frame())
        return np.stack(self.frames), reward, terminated, truncated, info


class FlappyRewardWrapper(gym.RewardWrapper):
    def reward(self, reward):
        if reward >= 1.0:
            return PIPE_REWARD
        if reward > 0.0:
            return SURVIVAL_REWARD
        return reward


def make_env(pipe_gap=PIPE_GAP):
    env = gym.make('FlappyBird-v0', render_mode='rgb_array',
                   use_lidar=False, audio_on=False, pipe_gap=pipe_gap)
    env = FlappyRewardWrapper(env)
    env = gym.wrappers.TimeLimit(env, max_episode_steps=MAX_EPISODE_STEPS)
    return PixelObservation(env)
