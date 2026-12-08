from collections import deque
import random
import numpy as np


class ReplayBuffer:
    def __init__(self, capacity):
        self.memory = deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, terminated):
        self.memory.append((state, action, reward, next_state, terminated))

    def sample(self, batch_size):
        batch = random.sample(self.memory, batch_size)
        states, actions, rewards, next_states, terminals = zip(*batch)
        return (np.stack(states), np.asarray(actions), np.asarray(rewards),
                np.stack(next_states), np.asarray(terminals))

    def __len__(self):
        return len(self.memory)
