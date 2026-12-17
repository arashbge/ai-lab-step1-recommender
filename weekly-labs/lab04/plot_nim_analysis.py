
# ==========================================
# Nim Game - Data Visualization
# ==========================================

import os
import pandas as pd
import matplotlib.pyplot as plt

# Read dataset
folder = os.path.dirname(__file__)
csv_path = os.path.join(folder, "nim_games.csv")

df = pd.read_csv(csv_path)

# Create a figure with four charts
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. Histogram: Minimax node distribution
axes[0, 0].hist(df["nodes_minimax"], bins=20, edgecolor="black")
axes[0, 0].set_title("Distribution of Minimax Nodes")
axes[0, 0].set_xlabel("Number of Nodes")
axes[0, 0].set_ylabel("Frequency")

# 2. Bar Chart: Player A win rate by total stones
win_rate = (
    df.assign(A_win=(df["winner"] == "A"))
    .groupby("total")["A_win"]
    .mean() * 100
)

axes[0, 1].bar(win_rate.index.astype(str), win_rate.values)
axes[0, 1].set_title("Player A Win Rate by Total Stones")
axes[0, 1].set_xlabel("Total Stones")
axes[0, 1].set_ylabel("Win Rate (%)")
axes[0, 1].set_ylim(0, 110)

# 3. Box Plot: Minimax vs Alpha-Beta nodes
axes[1, 0].boxplot(
    [df["nodes_minimax"], df["nodes_alphabeta"]],
    tick_labels=["Minimax", "Alpha-Beta"]
)
axes[1, 0].set_yscale("log")
axes[1, 0].set_title("Minimax vs Alpha-Beta Nodes")
axes[1, 0].set_ylabel("Number of Nodes (Log Scale)")

# 4. Scatter Plot: Total stones vs Minimax nodes
axes[1, 1].scatter(df["total"], df["nodes_minimax"], alpha=0.7)
axes[1, 1].set_yscale("log")
axes[1, 1].set_title("Total Stones vs Minimax Nodes")
axes[1, 1].set_xlabel("Total Stones")
axes[1, 1].set_ylabel("Minimax Nodes (Log Scale)")

# Layout and save
plt.tight_layout()

output_path = os.path.join(folder, "nim_analysis_charts.png")
plt.savefig(output_path, dpi=300, bbox_inches="tight")

print("All four charts created successfully.")
print("Chart saved:", output_path)

plt.show()
