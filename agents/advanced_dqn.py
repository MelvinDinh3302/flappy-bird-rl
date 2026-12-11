"""Composable n-step and PER extensions for vanilla DQN and D3QN."""
import torch
from torch import nn
from torch.nn import functional as F

from agents.dqn import DQNAgent
from agents.dueling_dqn import D3QNAgent
from agents.replay_extensions import NStepAccumulator, ExtendedReplayBuffer
from config import (GAMMA, BUFFER_SIZE, BATCH_SIZE, WARMUP_STEPS,
                    N_STEP, PER_ALPHA, PER_BETA_START, PER_BETA_END,
                    PER_BETA_STEPS, PER_PRIORITY_EPS)


class ExtendedReplayMixin:
    n_step = 1
    prioritized = False

    def __init__(self, device):
        super().__init__(device)
        self.accumulator = NStepAccumulator(self.n_step, GAMMA)
        self.replay = ExtendedReplayBuffer(
            BUFFER_SIZE, self.prioritized, PER_ALPHA, PER_PRIORITY_EPS
        )
        self.environment_steps = 0

    def observe(self, state, action, reward, next_state, terminated, truncated=False):
        self.environment_steps += 1
        for transition in self.accumulator.push(
            state, action, reward, next_state, terminated, truncated
        ):
            self.replay.add(transition)

    def beta(self):
        fraction = min(self.environment_steps / PER_BETA_STEPS, 1.0)
        return PER_BETA_START + fraction * (PER_BETA_END - PER_BETA_START)

    def learn(self):
        if len(self.replay) < max(WARMUP_STEPS, BATCH_SIZE):
            return None
        s, a, r, ns, discount, indices, weights = self.replay.sample(
            BATCH_SIZE, self.beta() if self.prioritized else 1.0
        )
        s = torch.as_tensor(s, device=self.device)
        ns = torch.as_tensor(ns, device=self.device)
        a = torch.as_tensor(a, dtype=torch.long, device=self.device)
        r = torch.as_tensor(r, dtype=torch.float32, device=self.device)
        discount = torch.as_tensor(discount, dtype=torch.float32, device=self.device)
        weights = torch.as_tensor(weights, dtype=torch.float32, device=self.device)

        predicted = self.online(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            # Inherited from DQNAgent or DoubleDQNAgent, depending on the class.
            target = r + discount * self.next_q_values(ns)
        td_errors = target - predicted
        per_sample_loss = F.smooth_l1_loss(predicted, target, reduction='none')
        loss = (weights * per_sample_loss).mean()

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()
        if self.prioritized:
            self.replay.update_priorities(indices, td_errors.detach().cpu().numpy())
        return loss.item()

    def load(self, path, resume=False):
        step, episode = super().load(path, resume=resume)
        # Like the existing DQN, replay and unfinished episodes are not restored.
        # Recover the global step so the beta schedule does not restart.
        self.environment_steps = step
        return step, episode


class NStepDQNAgent(ExtendedReplayMixin, DQNAgent):
    algorithm = 'dqn_nstep'
    n_step = N_STEP


class PERDQNAgent(ExtendedReplayMixin, DQNAgent):
    algorithm = 'dqn_per'
    prioritized = True


class PERNStepDQNAgent(ExtendedReplayMixin, DQNAgent):
    algorithm = 'dqn_per_nstep'
    n_step = N_STEP
    prioritized = True


class NStepD3QNAgent(ExtendedReplayMixin, D3QNAgent):
    algorithm = 'd3qn_nstep'
    n_step = N_STEP


class PERD3QNAgent(ExtendedReplayMixin, D3QNAgent):
    algorithm = 'd3qn_per'
    prioritized = True


class PERNStepD3QNAgent(ExtendedReplayMixin, D3QNAgent):
    algorithm = 'd3qn_per_nstep'
    n_step = N_STEP
    prioritized = True
