from env.penalty_env import PenaltyShotEnv
import numpy as np

# Create the environment
env = PenaltyShotEnv()

# Reset environment (starts a new shot)
observation = env.reset()
print(f"🔁 Reset Observation: {observation}")

# Example action: [angle, power]
action = np.array([0.5, 0.8])  # Aim slightly right, shoot with 80% power

# Take a step
observation, reward, done, info = env.step(action)

# Show result
env.render()
print(f"✅ Reward: {reward}, Info: {info}")
# Check if the shot is done
if done:
    print("⚽ Shot completed!")