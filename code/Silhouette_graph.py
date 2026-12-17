import matplotlib.pyplot as plt
import numpy as np

x = ["ICNNv1.2", "ICNNv1.3", "ICNNv1.4", "ICNNv1.5", "ICNNv2.0"]
y = [0.4110, 0.3820, 0.3820, 0.2590, 0.2579]

positions = np.arange(len(x))

fig, ax = plt.subplots(figsize=(9, 5))

bars = ax.bar(positions, y, width=0.5)

ax.set_xlabel("Model Version")
ax.set_ylabel("Silhouette Score")
ax.set_title("ICNN Model Performance Comparison")

ax.set_xticks(positions)
ax.set_xticklabels(x)

ax.bar_label(bars, fmt="%.4f", padding=3)

ax.set_ylim(0, 0.5)
ax.grid(axis="y", alpha=0.2)

plt.tight_layout()
plt.show()
