
# ==========================================
# Nim Experiments - Result Visualization
# ==========================================

import csv
import os
import matplotlib.pyplot as plt
import statistics


# مسیر فایل‌ها
folder = os.path.dirname(os.path.abspath(__file__))

csv_path = os.path.join(
    folder,
    "nim_200_experiments.csv"
)

# خواندن داده‌ها
with open(csv_path, "r", encoding="utf-8-sig") as file:
    reader = csv.DictReader(file)
    results = list(reader)


# استخراج تعداد گره‌های بررسی‌شده
minimax_nodes = [
    int(row["Minimax_Nodes"]) for row in results
]

alpha_beta_nodes = [
    int(row["AlphaBeta_Nodes"]) for row in results
]

ordered_nodes = [
    int(row["Ordered_Nodes"]) for row in results
]


# محاسبه میانگین‌ها
average_nodes = [
    statistics.mean(minimax_nodes),
    statistics.mean(alpha_beta_nodes),
    statistics.mean(ordered_nodes)
]

algorithm_names = [
    "Minimax",
    "Alpha-Beta",
    "Alpha-Beta + Move Ordering"
]


# ==========================================
# Chart 1: Average Node Comparison
# ==========================================

plt.figure(figsize=(10, 6))

bars = plt.bar(
    algorithm_names,
    average_nodes
)

plt.yscale("log")
plt.ylabel("Average Visited Nodes (Log Scale)")
plt.title("Average Node Comparison - 200 Experiments")
plt.grid(axis="y", alpha=0.3)

for bar, value in zip(bars, average_nodes):

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{value:.2f}",
        ha="center",
        va="bottom"
    )

plt.xticks(rotation=10)
plt.tight_layout()

plt.savefig(
    os.path.join(folder, "nim_average_nodes.png"),
    dpi=300
)

plt.close()


# ==========================================
# Chart 2: Node Counts Across Experiments
# ==========================================

plt.figure(figsize=(9, 6))

plt.boxplot(
    [
        minimax_nodes,
        alpha_beta_nodes,
        ordered_nodes
    ],
    tick_labels=algorithm_names
)

plt.yscale("log")
plt.ylabel("Visited Nodes (Log Scale)")
plt.title("Node Distribution Across 200 Experiments")
plt.grid(axis="y", alpha=0.3)

plt.xticks(rotation=10)
plt.tight_layout()

plt.savefig(
    os.path.join(folder, "nim_node_distribution.png"),
    dpi=300
)

plt.close()


# ==========================================
# Final Summary
# ==========================================

print("========== VISUALIZATION SUMMARY ==========")

print("Experiments:", len(results))

print("\nAverage Visited Nodes:")

for name, value in zip(algorithm_names, average_nodes):

    print(name, ":", round(value, 2))

print("\nGenerated Charts:")

print("nim_average_nodes.png")
print("nim_node_distribution.png")

print("\nVisualization completed successfully.")
