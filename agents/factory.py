"""Single registry for all DQN-family agents."""
import torch

from agents.dqn import DQNAgent
from agents.double_dqn import DoubleDQNAgent
from agents.dueling_dqn import DuelingDQNAgent, D3QNAgent
from agents.advanced_dqn import (
    NStepDQNAgent, PERDQNAgent, PERNStepDQNAgent,
    NStepD3QNAgent, PERD3QNAgent, PERNStepD3QNAgent,
)

AGENTS = {
    'dqn': DQNAgent,
    'double_dqn': DoubleDQNAgent,
    'dueling_dqn': DuelingDQNAgent,
    'd3qn': D3QNAgent,
    'dqn_nstep': NStepDQNAgent,
    'dqn_per': PERDQNAgent,
    'dqn_per_nstep': PERNStepDQNAgent,
    'd3qn_nstep': NStepD3QNAgent,
    'd3qn_per': PERD3QNAgent,
    'd3qn_per_nstep': PERNStepD3QNAgent,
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
