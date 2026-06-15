import gymnasium as gym
from gymnasium import spaces

import numpy as np

class PenaltyShotEnv(gym.Env):
    def __init__(self):
        super(PenaltyShotEnv, self).__init__()
        self.action_space = spaces.Box(low=np.array([-1.0, 0.0]), high=np.array([1.0, 1.0]), dtype=np.float32)
        self.observation_space = spaces.Box(low=0, high=1, shape=(2,), dtype=np.float32)
        self.ball_position = 0.0
        self.goal_position = 0.0
        self.done = False

    def reset(self):
        self.ball_position = 0.0
        self.goal_position = 0.0
        self.done = False
        return np.array([self.ball_position, self.goal_position], dtype=np.float32)

    def step(self, action):
        angle, power = action
        angle = np.clip(angle, -1.0, 1.0)
        power = np.clip(power, 0.0, 1.0)
        ball_x = angle * power * 2.0
        keeper_x = 0.0
        import time
        time.sleep(0.02)
        if abs(ball_x - keeper_x) <= 0.5:
            reward = -1
            result = "save"
        else:
            reward = 1
            result = "goal"
        self.done = True
        self.ball_position = ball_x
        self.goal_position = keeper_x
        observation = np.array([self.ball_position, self.goal_position], dtype=np.float32)
        info = {"result": result, "angle": angle, "power": power, "keeper_x": keeper_x}
        return observation, reward, self.done, info

    def render(self, mode="human"):
        print(f"🎯 Ball Position: {self.ball_position:.2f}, 🧤 Keeper Position: {self.goal_position:.2f}")

def reset(self, seed=None, options=None):
    super().reset(seed=seed)  # ✅ This is mandatory for seeding
    self.ball_position = 0.0
    self.done = False
    obs = [self.ball_position]
    return obs, {}
