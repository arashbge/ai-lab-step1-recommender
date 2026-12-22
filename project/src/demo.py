import sys

import pandas as pd

from project.src.hybrid_recommender import HybridRecommender


ratings = pd.read_csv("data/ml-latest-small/ratings.csv")
movies = pd.read_csv("data/ml-latest-small/movies.csv")

# User ID from the command line (default: 1)
user_id = int(sys.argv[1]) if len(sys.argv) > 1 else 1

# Final model: CF only. All ratings are used for the demo.
model = HybridRecommender(
    ratings,
    movies,
    genre_weight=0.0,
    cf_weight=1.0,
    train_df=ratings,
    test_df=ratings.head(0)
)

liked = ratings[ratings["userId"] == user_id].sort_values("rating", ascending=False).head(5)
print(f"\nTop rated movies of user {user_id}:")
print(liked.merge(movies, on="movieId")[["title", "rating"]].to_string(index=False))

print("\nRecommendations (this takes a few seconds)...")
result = model.recommend_for_user(user_id, top_k=10)
print(result[["title", "genres"]].to_string(index=False))
