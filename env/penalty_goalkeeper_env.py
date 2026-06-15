import gym
from gym import spaces
import numpy as np

class PenaltyGoalkeeperEnv(gym.Env):
    def __init__(self):
        super(PenaltyGoalkeeperEnv, self).__init__()
        self.observation_space = spaces.Box(low=np.array([-45.0, 0.3]), high=np.array([45.0, 1.0]), dtype=np.float32)
        self.action_space = spaces.Box(low=np.array([-1.0]), high=np.array([1.0]), dtype=np.float32)

    def reset(self):
        return np.array([0.0, 0.5])

    def step(self, action):
        return self.reset(), 0.0, True, {}
