
# ==========================================
# Collaborative Filtering Tests
# ==========================================

import pandas as pd

from project.src.collaborative_filtering import CollaborativeFilteringRecommender


# 1. Load Dataset
ratings = pd.read_csv(
    "data/ml-latest-small/ratings.csv"
)


# 2. Create Recommender
recommender = CollaborativeFilteringRecommender(
    ratings
)

print("========== COLLABORATIVE FILTERING TESTS ==========")


# 3. Test Rating Prediction
sample = recommender.test.iloc[0]

prediction = recommender.predict_rating(
    int(sample["userId"]),
    int(sample["movieId"])
)

print("\nTest 1: Rating Prediction")

print("User ID:", int(sample["userId"]))
print("Movie ID:", int(sample["movieId"]))
print("Actual Rating:", sample["rating"])
print("Predicted Rating:", round(prediction, 2))

assert 0.5 <= prediction <= 5

print("Result: PASSED")


# 4. Test Unknown User
unknown_user_prediction = recommender.predict_rating(
    9999,
    int(sample["movieId"])
)

print("\nTest 2: Unknown User")

assert unknown_user_prediction == recommender.global_mean

print("Result: PASSED")


# 5. Test Unknown Movie
unknown_movie_prediction = recommender.predict_rating(
    int(sample["userId"]),
    999999
)

print("\nTest 3: Unknown Movie")

expected_rating = recommender.user_means.loc[
    int(sample["userId"])
]

assert unknown_movie_prediction == expected_rating

print("Result: PASSED")


# 6. Test Invalid K
print("\nTest 4: Invalid K")

try:

    recommender.predict_rating(
        int(sample["userId"]),
        int(sample["movieId"]),
        k=0
    )

    assert False, "Invalid K was accepted"

except ValueError:

    print("Result: PASSED")


# 7. Test Model Evaluation
print("\nTest 5: Model Evaluation")

cf_rmse, baseline_rmse = recommender.evaluate(k=5)

assert cf_rmse >= 0
assert baseline_rmse >= 0

print("Result: PASSED")


# 8. Final Result
print("\n========== ALL TESTS COMPLETED ==========")
