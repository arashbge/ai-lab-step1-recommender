
import matplotlib.pyplot as plt

# Results from the Validation experiment
k_values = list(range(1, 16))

rmse_values = [
    1.0737, 0.9723, 0.9351,
    0.9180, 0.9073, 0.9009,
    0.8975, 0.8949, 0.8929,
    0.8905, 0.8893, 0.8882,
    0.8879, 0.8874, 0.8870
]

# Best K based on Validation RMSE
best_k = 15
best_rmse = 0.8870

# Create the chart
plt.figure(figsize=(9, 5))

plt.plot(
    k_values,
    rmse_values,
    marker="o",
    label="Validation RMSE"
)

# Highlight the best K
plt.scatter(
    best_k,
    best_rmse,
    color="red",
    s=100,
    label=f"Best K = {best_k}"
)

plt.title("Validation RMSE by Number of Neighbors (K)")
plt.xlabel("Number of Neighbors (K)")
plt.ylabel("Validation RMSE")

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

print("Updated validation RMSE chart saved successfully!")
