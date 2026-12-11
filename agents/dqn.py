import random
from contextlib import contextmanager
from pathlib import Path

import torch
from torch import nn
from agents.network import QNetwork
from agents.replay_buffer import ReplayBuffer
from config import (GAMMA, LEARNING_RATE, BATCH_SIZE, BUFFER_SIZE,
                    WARMUP_STEPS, EPSILON_START, EPSILON_END,
                    EPSILON_DECAY_STEPS, RANDOM_FLAP_PROB)


class DQNAgent:
    algorithm = 'dqn'
    network_class = QNetwork

    def __init__(self, device):
        self.device = device
        self.online = self.network_class().to(device)
        self.target = self.network_class().to(device)
        self.sync_target()
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=LEARNING_RATE)
        self.replay = ReplayBuffer(BUFFER_SIZE)
        self.loss_fn = nn.SmoothL1Loss()

    def epsilon(self, step):
        fraction = min(step / EPSILON_DECAY_STEPS, 1.0)
        return EPSILON_START + fraction * (EPSILON_END - EPSILON_START)

    def greedy_action(self, state):
        with torch.no_grad():
            x = torch.as_tensor(state, device=self.device).unsqueeze(0)
            return int(self.online(x).argmax(dim=1).item())

    def choose_action(self, state, epsilon=0.0):
        if epsilon > 0 and random.random() < epsilon:
            return 1 if random.random() < RANDOM_FLAP_PROB else 0
        return self.greedy_action(state)

    @contextmanager
    def evaluation_mode(self):
        was_training = self.online.training
        self.online.eval()
        try:
            with torch.no_grad():
                yield
        finally:
            self.online.train(was_training)

    def observe(self, state, action, reward, next_state, terminated, truncated=False):
        self.replay.add(state, action, reward, next_state, terminated)

    def next_q_values(self, next_states):
        """Vanilla DQN bootstrap; variants can override this method."""
        return self.target(next_states).max(dim=1).values

    def learn(self):
        if len(self.replay) < max(WARMUP_STEPS, BATCH_SIZE):
            return None
        s, a, r, ns, done = self.replay.sample(BATCH_SIZE)
        s = torch.as_tensor(s, device=self.device)
        ns = torch.as_tensor(ns, device=self.device)
        a = torch.as_tensor(a, dtype=torch.long, device=self.device)
        r = torch.as_tensor(r, dtype=torch.float32, device=self.device)
        done = torch.as_tensor(done, dtype=torch.float32, device=self.device)
        predicted = self.online(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            future = self.next_q_values(ns)
            target = r + GAMMA * (1 - done) * future
        loss = self.loss_fn(predicted, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()
        return loss.item()

    def sync_target(self):
        self.target.load_state_dict(self.online.state_dict())

    def save(self, path, step, episode):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.tmp')
        torch.save({'algorithm': self.algorithm,
                    'online': self.online.state_dict(),
                    'target': self.target.state_dict(),
                    'optimizer': self.optimizer.state_dict(),
                    'step': step, 'episode': episode}, tmp)
        tmp.replace(path)

    def load(self, path, resume=False):
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        if checkpoint.get('algorithm', 'dqn') != self.algorithm:
            raise ValueError('Checkpoint algorithm does not match the selected agent.')
        self.online.load_state_dict(checkpoint['online'])
        self.target.load_state_dict(checkpoint['target'])
        if resume:
            self.optimizer.load_state_dict(checkpoint['optimizer'])
        return checkpoint['step'], checkpoint['episode']
