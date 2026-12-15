
# ==========================================
# Evaluate Movie Recommendation Models
# Genre-Based vs Collaborative vs Hybrid
# ==========================================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

from project.src.recommender import MovieRecommender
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

train_df, test_df = train_test_split(
    ratings,
    test_size=0.2,
    random_state=42
)

print("\n========== DATASET INFORMATION ==========")

print("Total Ratings:", len(ratings))
print("Training Ratings:", len(train_df))
print("Testing Ratings:", len(test_df))


# ==========================================
# 3. Create Models
# ==========================================

genre_model = MovieRecommender(
    train_df,
    movies
)

cf_model = CollaborativeFilteringRecommender(
    ratings,
    train_df=train_df,
    test_df=test_df
)

hybrid_model = HybridRecommender(
    ratings,
    movies,
    genre_weight=0.3,
    cf_weight=0.7,
    train_df=train_df,
    test_df=test_df
)


# ==========================================
# 4. Generate Predictions
# ==========================================

actual_ratings = test_df["rating"].tolist()

genre_predictions = []
cf_predictions = []
hybrid_predictions = []

print("\n========== GENERATING PREDICTIONS ==========")

for index, row in test_df.iterrows():

    user_id = int(row["userId"])
    movie_id = int(row["movieId"])

    # Genre-Based Prediction
    genre_prediction = hybrid_model.calculate_genre_score(
        user_id,
        movie_id
    )

    # Collaborative Filtering Prediction
    cf_prediction = cf_model.predict_rating(
        user_id,
        movie_id,
        k=15
    )

    # Hybrid Prediction
    hybrid_prediction = (
        0.3 * genre_prediction
        + 0.7 * cf_prediction
    )

    genre_predictions.append(genre_prediction)
    cf_predictions.append(cf_prediction)
    hybrid_predictions.append(hybrid_prediction)

print("Predictions Generated Successfully!")


# ==========================================
# 5. Calculate RMSE
# ==========================================

genre_rmse = np.sqrt(
    mean_squared_error(
        actual_ratings,
        genre_predictions
    )
)

cf_rmse = np.sqrt(
    mean_squared_error(
        actual_ratings,
        cf_predictions
    )
)

hybrid_rmse = np.sqrt(
    mean_squared_error(
        actual_ratings,
        hybrid_predictions
    )
)


# ==========================================
# 6. Compare Models
# ==========================================

results = pd.DataFrame({

    "Model": [
        "Genre-Based",
        "Collaborative Filtering",
        "Hybrid"
    ],

    "RMSE": [
        genre_rmse,
        cf_rmse,
        hybrid_rmse
    ]

})

results = results.sort_values(
    by="RMSE"
)

print("\n========== MODEL COMPARISON ==========")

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
# 7. Save Results
# ==========================================

results.to_csv(
    "project/reports/model_comparison.csv",
    index=False
)

print("\nResults saved successfully!")
