from agents.dqn import DQNAgent
from agents.double_dqn import DoubleDQNAgent
from agents.network import DuelingQNetwork


class DuelingDQNAgent(DQNAgent):
    algorithm = 'dueling_dqn'
    network_class = DuelingQNetwork


class D3QNAgent(DoubleDQNAgent):
    algorithm = 'd3qn'
    network_class = DuelingQNetwork