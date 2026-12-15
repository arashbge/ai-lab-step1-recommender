
import matplotlib.pyplot as plt

# Results from the updated K experiment
k_values = list(range(1, 16))

rmse_values = [
    1.0749, 0.9713, 0.9368,
    0.9191, 0.9088, 0.9010,
    0.8973, 0.8944, 0.8926,
    0.8909, 0.8900, 0.8893,
    0.8883, 0.8874, 0.8872
]

# Best K
best_k = 15
best_rmse = 0.8872

# Create the chart
plt.figure(figsize=(9, 5))

plt.plot(
    k_values,
    rmse_values,
    marker="o",
    label="RMSE"
)

# Highlight the best K
plt.scatter(
    best_k,
    best_rmse,
    color="red",
    s=100,
    label=f"Best K = {best_k}"
)

plt.title("RMSE by Number of Neighbors (K)")
plt.xlabel("Number of Neighbors (K)")
plt.ylabel("RMSE")

plt.xticks(k_values)
plt.grid(True)
plt.legend()

plt.tight_layout()

# Save chart
plt.savefig(
    "project/reports/rmse_by_k.png",
    dpi=300
)

plt.close()

print("Updated chart saved successfully!")
