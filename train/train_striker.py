import sys
import os

# 🔧 Add your project root ("football-rl") to Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from env.penalty_env import PenaltyShotEnv
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env



# ✅ Create environment
env = PenaltyShotEnv()

# ✅ Optional: check if env is valid
check_env(env)

# ✅ Define PPO Model
model = PPO(
    policy="MlpPolicy",   # MLP = Multi-layer Perceptron (simple neural network)
    env=env,
    verbose=1             # 1 = print training progress
)

# ✅ Train the agent
model.learn(total_timesteps=20000)

# ✅ Save the model
model.save("models/ppo_striker")

print("🏁 Striker training completed and model saved!")
# ✅ To load the model later, use:
# model = PPO.load("models/ppo_striker") 
