import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from stable_baselines3 import PPO
from env.penalty_env import PenaltyShotEnv
import matplotlib.pyplot as plt
import numpy as np

model = PPO.load("models/ppo_striker")
env = PenaltyShotEnv()

angles = []
powers = []

for _ in range(100):
    obs = env.reset()
    action, _ = model.predict(obs)
    angle, power = action
    angles.append(angle)
    powers.append(power)

plt.scatter(angles, powers)
plt.xlabel("Angle")
plt.ylabel("Power")
plt.title("Striker Shot Distribution")
plt.grid(True)
plt.show()