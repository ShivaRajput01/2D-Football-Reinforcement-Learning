import matplotlib.pyplot as plt
from utils.data_loader import load_penalty_data

data = load_penalty_data()
plt.plot(data["keeper_position"], label="Keeper X")
plt.xlabel("Shots")
plt.ylabel("Position")
plt.title("Goalkeeper Movement Over Shots")
plt.legend()
plt.grid()
plt.show()