import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from stable_baselines3 import PPO
from env.penalty_env import PenaltyShotEnv
from env.penalty_goalkeeper_env import PenaltyGoalkeeperEnv
import numpy as np

striker_model = PPO.load("models/ppo_striker")
goalkeeper_model = PPO.load("models/ppo_goalkeeper")

num_matches = 50
goals = 0
saves = 0

print("⚽ Starting Striker vs Goalkeeper Match Simulation...\n")

for i in range(1, num_matches + 1):
    striker_env = PenaltyShotEnv()
    obs = striker_env.reset()
    action, _ = striker_model.predict(obs)
    angle, power = action

    keeper_env = PenaltyGoalkeeperEnv()
    keeper_obs = np.array([angle, power])
    keeper_action, _ = goalkeeper_model.predict(keeper_obs)
    keeper_move = float(keeper_action[0])
    keeper_pos = np.clip(keeper_move, -50, 50)

    angle_rad = np.radians(angle)
    ball_x_at_goal = np.tan(angle_rad) * 90

    if abs(ball_x_at_goal - keeper_pos) <= 10:
        saves += 1
        result = "🧤 Save"
    else:
        goals += 1
        result = "🎯 Goal"

    print(f"Shot {i}: Angle = {angle:.2f}°, Power = {power:.2f} | Keeper X = {keeper_pos:.2f} | Ball X = {ball_x_at_goal:.2f} => {result}")

print("\n🏁 Match Summary")
print(f"✅ Goals Scored: {goals}")
print(f"🛑 Saves Made: {saves}")
print(f"🎯 Goal Conversion Rate: {(goals/num_matches)*100:.2f}%")