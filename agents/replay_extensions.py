"""N-step transition construction and proportional prioritized replay."""
from collections import deque
import math
import random

import numpy as np


class NStepAccumulator:
    """Convert successive transitions into (s, a, R, next_s, discount)."""

    def __init__(self, n, gamma):
        if n < 1 or not 0 <= gamma <= 1:
            raise ValueError('Invalid n-step settings.')
        self.n = n
        self.gamma = gamma
        self.pending = deque()

    def _emit(self):
        state, action, *_ = self.pending[0]
        reward_sum = 0.0
        discount = 1.0
        for _, _, reward, next_state, terminated in self.pending:
            reward_sum += discount * reward
            discount *= self.gamma
            if terminated:
                discount = 0.0
                break
        self.pending.popleft()
        return state, action, reward_sum, next_state, discount

    def push(self, state, action, reward, next_state, terminated, truncated=False):
        self.pending.append((state, action, reward, next_state, terminated))
        transitions = []
        if len(self.pending) == self.n:
            transitions.append(self._emit())
        # Flush shorter returns before resetting the environment. A time-limit
        # truncation retains its bootstrap discount; a true terminal does not.
        if terminated or truncated:
            while self.pending:
                transitions.append(self._emit())
        return transitions


class SumMinTree:
    """A binary segment tree supporting O(log capacity) updates and draws."""

    def __init__(self, capacity):
        if capacity < 1:
            raise ValueError('Capacity must be positive.')
        self.size = 1 << (capacity - 1).bit_length()
        self.sums = np.zeros(2 * self.size, dtype=np.float64)
        self.mins = np.full(2 * self.size, np.inf, dtype=np.float64)

    def set(self, index, value):
        i = self.size + index
        self.sums[i] = self.mins[i] = value
        i //= 2
        while i:
            left = 2 * i
            self.sums[i] = self.sums[left] + self.sums[left + 1]
            self.mins[i] = min(self.mins[left], self.mins[left + 1])
            i //= 2

    @property
    def total(self):
        return float(self.sums[1])

    @property
    def minimum(self):
        return float(self.mins[1])

    def get(self, index):
        return float(self.sums[self.size + index])

    def find(self, mass):
        """Find the leaf containing cumulative mass in [0, total)."""
        i = 1
        while i < self.size:
            left = 2 * i
            if mass < self.sums[left]:
                i = left
            else:
                mass -= self.sums[left]
                i = left + 1
        return i - self.size


class ExtendedReplayBuffer:
    """Circular buffer for n-step transitions; optional proportional PER."""

    def __init__(self, capacity, prioritized=False, alpha=0.6, priority_eps=1e-6):
        if capacity < 1 or alpha < 0 or priority_eps <= 0:
            raise ValueError('Invalid replay settings.')
        self.capacity = capacity
        self.memory = []
        self.position = 0
        self.prioritized = prioritized
        self.alpha = alpha
        self.priority_eps = priority_eps
        self.max_priority = 1.0
        self.tree = SumMinTree(capacity) if prioritized else None

    def add(self, transition):
        index = self.position
        if len(self.memory) < self.capacity:
            self.memory.append(transition)
        else:
            self.memory[index] = transition
        if self.prioritized:
            self.tree.set(index, self.max_priority ** self.alpha)
        self.position = (index + 1) % self.capacity

    def sample(self, batch_size, beta=1.0):
        count = len(self.memory)
        if not 0 <= beta <= 1 or not 1 <= batch_size <= count:
            raise ValueError('Invalid sample size or beta.')
        if self.prioritized:
            total = self.tree.total
            # Independent draws with replacement according to priority mass.
            indices = [self.tree.find(min(random.random() * total,
                                          math.nextafter(total, 0.0)))
                       for _ in range(batch_size)]
            probs = np.asarray([self.tree.get(i) / total for i in indices])
            min_prob = self.tree.minimum / total
            # Divide by the maximum possible IS weight in the entire buffer.
            weights = (probs / min_prob) ** (-beta)
        else:
            indices = random.sample(range(count), batch_size)
            weights = np.ones(batch_size)
        states, actions, rewards, next_states, discounts = zip(
            *(self.memory[i] for i in indices)
        )
        return (np.stack(states), np.asarray(actions), np.asarray(rewards),
                np.stack(next_states), np.asarray(discounts), indices,
                weights.astype(np.float32))

    def update_priorities(self, indices, td_errors):
        if not self.prioritized:
            return
        for index, error in zip(indices, td_errors):
            priority = abs(float(error)) + self.priority_eps
            if not math.isfinite(priority):
                raise FloatingPointError('Non-finite TD error in PER.')
            self.max_priority = max(self.max_priority, priority)
            self.tree.set(index, priority ** self.alpha)

    def __len__(self):
        return len(self.memory)
