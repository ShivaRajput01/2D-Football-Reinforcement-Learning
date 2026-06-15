from stable_baselines3 import PPO
from env.penalty_goalkeeper_env import PenaltyGoalkeeperEnv
import os

env = PenaltyGoalkeeperEnv()
model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=100000)
os.makedirs("models", exist_ok=True)
model.save("models/ppo_goalkeeper")
print("✅ Goalkeeper training complete!")
