
import matplotlib.pyplot as plt
from utils.data_loader import load_penalty_data

data = load_penalty_data()
plt.hist2d(data["angle"], data["power"], bins=30, cmap="Blues")
plt.colorbar()
plt.xlabel("Shot Angle")
plt.ylabel("Power")
plt.title("Striker Shot Heatmap")
plt.show()
