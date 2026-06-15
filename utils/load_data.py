
import pandas as pd

def load_penalty_data():
    return pd.read_csv("data\football_dataset.csv")

# =============================
# utils/reward_function.py
def custom_reward(ball_x, keeper_x):
    if abs(ball_x - keeper_x) > 10:
        return 1.0
    return -1.0