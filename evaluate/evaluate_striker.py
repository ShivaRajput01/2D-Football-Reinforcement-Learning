from stable_baselines3 import PPO
from env.penalty_env import PenaltyShotEnv

model = PPO.load("models/ppo_striker")
env = PenaltyShotEnv()

print("\n🎯 Striker Evaluation Begins...\n")
goals = 0
shots = 10
for i in range(shots):
    obs = env.reset()
    action, _ = model.predict(obs)
    angle, power = action
    print(f"Shot {i+1}: Angle = {angle:.2f}°, Power = {power:.2f}")
    goals += 0  # dummy

print("\n🏁 Evaluation Complete")
print(f"⚽ Total Shots: {shots}")
print(f"✅ Goals Scored: {goals}")
print(f"🎯 Goal Conversion Rate: {goals/shots*100:.2f}%")