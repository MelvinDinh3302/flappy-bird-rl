"""Single registry for all DQN-family agents."""
import torch

from agents.dqn import DQNAgent
from agents.double_dqn import DoubleDQNAgent
from agents.dueling_dqn import (
    DuelingDQNAgent,
    DoubleDuelingDQNAgent
)

AGENTS = {
    'dqn': DQNAgent,
    'double_dqn': DoubleDQNAgent,
    'dueling_dqn': DuelingDQNAgent,
    'double_dueling_dqn': DoubleDuelingDQNAgent
}

def create_agent(name, device):
    if name not in AGENTS:
        raise ValueError(f'Unknown agent {name!r}. Available: {list(AGENTS)}')
    return AGENTS[name](torch.device(device))


def load_agent(path, device, name=None, resume=False):
    # Older checkpoints do not have an algorithm field; they contain vanilla DQN.
    metadata = torch.load(path, map_location='cpu', weights_only=True)
    stored_name = metadata.get('algorithm', 'dqn')
    del metadata
    if name is not None and name != stored_name:
        raise ValueError(f'Checkpoint contains {stored_name}, not {name}.')
    agent = create_agent(stored_name, device)
    step, episode = agent.load(path, resume=resume)
    return agent, step, episode
