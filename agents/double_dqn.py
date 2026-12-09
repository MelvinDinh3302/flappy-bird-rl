import torch
from agents.dqn import DQNAgent


class DoubleDQNAgent(DQNAgent):
    algorithm = 'double_dqn'

    def next_q_values(self, next_states):
        with torch.no_grad():
            # Online network selects the best actions
            next_actions = self.online(next_states).argmax(
                dim=1, keepdim=True
            )

            # Target network evaluates the selected actions
            next_values = self.target(next_states).gather(
                1, next_actions
            )

            return next_values.squeeze(1)