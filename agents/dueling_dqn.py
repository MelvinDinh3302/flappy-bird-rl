from agents.dqn import DQNAgent
from agents.network import DuelingQNetwork
from agents.double_dqn import DoubleDQNAgent



class DuelingDQNAgent(DQNAgent):
    algorithm = 'dueling_dqn'
    network_class = DuelingQNetwork

class DoubleDuelingDQNAgent(DoubleDQNAgent):
    algorithm = 'double_dueling_dqn'
    network_class = DuelingQNetwork