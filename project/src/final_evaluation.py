
# ==========================================
# Final Evaluation of Movie Recommendation
# Models on Unseen Test Data
# ==========================================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

from project.src.collaborative_filtering import CollaborativeFilteringRecommender
from project.src.hybrid_recommender import HybridRecommender


# ==========================================
# 1. Load Dataset
# ==========================================

ratings = pd.read_csv(
    "data/ml-latest-small/ratings.csv"
)

movies = pd.read_csv(
    "data/ml-latest-small/movies.csv"
)


# ==========================================
# 2. Split Dataset
# ==========================================

train_val, test_df = train_test_split(
    ratings,
    test_size=0.2,
    random_state=42
)

print("\n========== FINAL DATASET SPLIT ==========")

print("Total Ratings:", len(ratings))
print("Training + Validation:", len(train_val))
print("Final Test:", len(test_df))


# ==========================================
# 3. Create Final Models
# ==========================================

cf_model = CollaborativeFilteringRecommender(
    ratings,
    train_df=train_val,
    test_df=test_df
)

hybrid_model = HybridRecommender(
    train_val,
    movies,
    genre_weight=0.0,
    cf_weight=1.0,
    train_df=train_val,
    test_df=test_df
)


# ==========================================
# 4. Generate Predictions
# ==========================================

actual_ratings = test_df["rating"].to_numpy()

cf_predictions = []
hybrid_predictions = []
genre_predictions = []
baseline_predictions = []

print("\n========== GENERATING FINAL PREDICTIONS ==========")

for _, row in test_df.iterrows():

    user_id = int(row["userId"])
    movie_id = int(row["movieId"])

    # Collaborative Filtering Prediction
    cf_score = cf_model.predict_rating(
        user_id,
        movie_id,
        k=15
    )

    # Genre-Based Prediction
    genre_score = hybrid_model.calculate_genre_score(
        user_id,
        movie_id
    )

    # Hybrid Prediction
    hybrid_score = hybrid_model.predict_rating(
        user_id,
        movie_id,
        k=15
    )

    # Movie Average Baseline
    if movie_id in cf_model.matrix.columns:
        baseline_score = cf_model.matrix[movie_id].mean()
    else:
        baseline_score = cf_model.global_mean

    cf_predictions.append(cf_score)
    genre_predictions.append(genre_score)
    hybrid_predictions.append(hybrid_score)
    baseline_predictions.append(baseline_score)


print("Final Predictions Generated Successfully!")


# ==========================================
# 5. Calculate RMSE
# ==========================================

cf_rmse = np.sqrt(
    mean_squared_error(
        actual_ratings,
        cf_predictions
    )
)

genre_rmse = np.sqrt(
    mean_squared_error(
        actual_ratings,
        genre_predictions
    )
)

hybrid_rmse = np.sqrt(
    mean_squared_error(
        actual_ratings,
        hybrid_predictions
    )
)

baseline_rmse = np.sqrt(
    mean_squared_error(
        actual_ratings,
        baseline_predictions
    )
)


# ==========================================
# 6. Compare Final Results
# ==========================================

results = pd.DataFrame({

    "Model": [
        "Movie Average Baseline",
        "Genre-Based",
        "Collaborative Filtering",
        "Hybrid"
    ],

    "RMSE": [
        baseline_rmse,
        genre_rmse,
        cf_rmse,
        hybrid_rmse
    ]

})

results = results.sort_values(
    by="RMSE"
).reset_index(drop=True)

print("\n========== FINAL MODEL COMPARISON ==========")

print(
    results.to_string(
        index=False,
        formatters={
            "RMSE": "{:.4f}".format
        }
    )
)

print("\nBest Model:", results.iloc[0]["Model"])
print("Best RMSE:", round(results.iloc[0]["RMSE"], 4))


# ==========================================
# 7. Save Final Results
# ==========================================

results.to_csv(
    "project/reports/final_model_comparison.csv",
    index=False
)

print("\nFinal Results Saved Successfully!")


# ==========================================
# 8. Calculate Improvement
# ==========================================

improvement = (
    (baseline_rmse - cf_rmse) / baseline_rmse
) * 100

print(
    "\nCollaborative Filtering Improvement:",
    round(improvement, 2),
    "%"
)
