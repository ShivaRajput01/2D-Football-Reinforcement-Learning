import pygame
import numpy as np
import gym
from gym import spaces
from stable_baselines3 import PPO

# 1. 2D Football Environment
class FootballEnv(gym.Env):
    def __init__(self):
        super(FootballEnv, self).__init__()
        self.action_space = spaces.Discrete(4)  # 0=UP, 1=DOWN, 2=LEFT, 3=RIGHT
        self.observation_space = spaces.Box(low=0, high=800, shape=(4,), dtype=np.float32)
        
        # PyGame Window
        pygame.init()
        self.screen = pygame.display.set_mode((800, 600))
        pygame.display.set_caption("2D Football RL")
        self.clock = pygame.time.Clock()
        
        # Player and Ball Positions
        self.player_pos = np.array([400, 300], dtype=np.float32)
        self.ball_pos = np.array([600, 300], dtype=np.float32)
    
    def reset(self):
        self.player_pos = np.array([400, 300], dtype=np.float32)
        self.ball_pos = np.array([600, 300], dtype=np.float32)
        return np.concatenate([self.player_pos, self.ball_pos])
    
    def step(self, action):
        if action == 0: self.player_pos[1] -= 5  # UP
        elif action == 1: self.player_pos[1] += 5  # DOWN
        elif action == 2: self.player_pos[0] -= 5  # LEFT
        elif action == 3: self.player_pos[0] += 5  # RIGHT
        
        distance = np.linalg.norm(self.player_pos - self.ball_pos)
        if distance < 20:
            reward = 1.0  # Goal!
            done = True
        else:
            reward = -0.01  # Time penalty
            done = False
        
        return np.concatenate([self.player_pos, self.ball_pos]), reward, done, {}
    
    def render(self, mode='human'):
        self.screen.fill((0, 128, 0))  # Green field
        pygame.draw.rect(self.screen, (255, 255, 255), (*self.player_pos, 20, 20))  # Player
        pygame.draw.rect(self.screen, (255, 0, 0), (*self.ball_pos, 15, 15))  # Ball
        pygame.display.flip()
        self.clock.tick(30)  # 30 FPS

# 2. Train the RL Model
env = FootballEnv()
model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=10000)
model.save("football_ppo_model")

# 3. Test the Model
model = PPO.load("football_ppo_model")
obs = env.reset()
for _ in range(100):
    action, _ = model.predict(obs)
    obs, _, done, _ = env.step(action)
    env.render()
    if done:
        print("⚽ Goal Scored!")
        break

input("Press Enter to exit...")
pygame.quit()