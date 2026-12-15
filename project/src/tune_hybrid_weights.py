
# ==========================================
# Hybrid Recommender Weight Tuning
# Find Best Genre and CF Weights
# ==========================================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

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
# 2. Split Dataset into Train, Validation,
#    and Test
# ==========================================

train_val, test_df = train_test_split(
    ratings,
    test_size=0.2,
    random_state=42
)

train_df, validation_df = train_test_split(
    train_val,
    test_size=0.2,
    random_state=42
)

print("\n========== DATASET SPLIT ==========")

print("Training Ratings:", len(train_df))
print("Validation Ratings:", len(validation_df))
print("Testing Ratings:", len(test_df))


# ==========================================
# 3. Create Hybrid Model
# ==========================================

hybrid_model = HybridRecommender(
    train_df,
    movies,
    train_df=train_df,
    test_df=validation_df
)


# ==========================================
# 4. Prepare Genre Scores
# ==========================================

print("\n========== PREPARING PREDICTIONS ==========")

# Calculate genre preferences once for each user
user_genre_counts = {}

for user_id in validation_df["userId"].unique():

    user_genre_counts[user_id] = (
        hybrid_model.get_user_genre_counts(user_id)
    )


# Store movie genres for faster access
movie_genres = movies.set_index("movieId")["genres"].to_dict()

# Store genre predictions
genre_predictions = []

# Store CF predictions
cf_predictions = []

# Store actual ratings
actual_ratings = validation_df["rating"].to_numpy()


for _, row in validation_df.iterrows():

    user_id = int(row["userId"])
    movie_id = int(row["movieId"])

    # Get user's genre preferences
    genre_counts = user_genre_counts[user_id]

    # Calculate Genre Score
    genre_score = 0

    if movie_id in movie_genres and genre_counts:

        genres = str(movie_genres[movie_id]).split("|")

        if genres != ["(no genres listed)"]:

            total_genre_count = sum(genre_counts.values())

            genre_match = sum(
                genre_counts.get(genre, 0)
                for genre in genres
            )

            genre_score = (
                genre_match /
                (len(genres) * total_genre_count)
            ) * 5

    # Calculate Collaborative Filtering Score
    cf_score = hybrid_model.cf_recommender.predict_rating(
        user_id,
        movie_id,
        k=15
    )

    genre_predictions.append(genre_score)
    cf_predictions.append(cf_score)


print("Predictions Generated Successfully!")


# ==========================================
# 5. Test Different Weight Combinations
# ==========================================

print("\n========== WEIGHT EXPERIMENT ==========")

weight_results = []

genre_weights = [
    0.0,
    0.1,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
    1.0
]

for genre_weight in genre_weights:

    cf_weight = 1 - genre_weight

    hybrid_predictions = (
        genre_weight * np.array(genre_predictions)
        + cf_weight * np.array(cf_predictions)
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual_ratings,
            hybrid_predictions
        )
    )

    weight_results.append({

        "Genre Weight": genre_weight,
        "CF Weight": cf_weight,
        "RMSE": rmse

    })

    print(
        f"Genre: {genre_weight:.1f} | "
        f"CF: {cf_weight:.1f} | "
        f"RMSE: {rmse:.4f}"
    )


# ==========================================
# 6. Find Best Weights
# ==========================================

results = pd.DataFrame(weight_results)

results = results.sort_values(
    by="RMSE"
)

best_result = results.iloc[0]

print("\n========== BEST WEIGHT COMBINATION ==========")

print("Genre Weight:", best_result["Genre Weight"])
print("CF Weight:", best_result["CF Weight"])
print("Best Validation RMSE:", round(best_result["RMSE"], 4))


# ==========================================
# 7. Save Experiment Results
# ==========================================

results.to_csv(
    "project/reports/hybrid_weight_experiment.csv",
    index=False
)

print("\nResults saved successfully!")
