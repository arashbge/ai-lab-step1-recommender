
# ==========================================
# Movie Recommendation System
# User-Based Collaborative Filtering
# ==========================================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import mean_squared_error


class CollaborativeFilteringRecommender:

    # 1. Initialize the Recommender
    def __init__(
        self,
        ratings,
        test_size=0.2,
        random_state=42,
        train_df=None,
        test_df=None,
        validation_df=None
    ):

        self.ratings = ratings.copy()

        # Use provided Train, Validation and Test datasets
        if (
            train_df is not None
            and test_df is not None
            and validation_df is not None
        ):
            self.train = train_df.copy()
            self.validation = validation_df.copy()
            self.test = test_df.copy()

        # Use provided Train and Test datasets
        elif train_df is not None and test_df is not None:
            self.train = train_df.copy()
            self.test = test_df.copy()
            self.validation = None

        # Otherwise, split the dataset automatically
        else:
            self.train, self.test = train_test_split(
                self.ratings,
                test_size=test_size,
                random_state=random_state
            )
            self.validation = None

        # Create User-Item Matrix using Training Data
        self.matrix = self.train.pivot(
            index="userId",
            columns="movieId",
            values="rating"
        )

        # Calculate Average Rating of Each User
        self.user_means = self.matrix.mean(axis=1)

        # Calculate Global Average
        self.global_mean = self.train["rating"].mean()

        # Center ratings around each user's average
        centered_matrix = self.matrix.sub(
            self.user_means,
            axis=0
        )

        # Fill missing values with zero
        filled_matrix = centered_matrix.fillna(0)

        # Calculate Similarity Between Users
        similarity = cosine_similarity(filled_matrix)

        self.sim_df = pd.DataFrame(
            similarity,
            index=self.matrix.index,
            columns=self.matrix.index
        )

    # 2. Predict Rating
    def predict_rating(self, user_id, movie_id, k=5):

        if k <= 0:
            raise ValueError("K must be greater than zero.")

        # Check if user exists
        if user_id not in self.matrix.index:
            return self.global_mean

        # Check if movie exists
        if movie_id not in self.matrix.columns:
            return self.user_means.loc[user_id]

        # Get users who rated this movie
        movie_ratings = self.matrix[movie_id].dropna()

        # Remove target user
        movie_ratings = movie_ratings.drop(
            index=user_id,
            errors="ignore"
        )

        # Get similarity scores
        scores = self.sim_df.loc[
            user_id,
            movie_ratings.index
        ]

        # Select most similar users
        neighbors = scores.sort_values(
            ascending=False
        ).head(k)

        # Keep positive similarities
        neighbors = neighbors[neighbors > 0]

        # If no neighbors exist
        if len(neighbors) == 0:
            return self.user_means.loc[user_id]

        numerator = 0
        denominator = 0

        # Calculate weighted rating deviations
        for neighbor_id, sim in neighbors.items():

            rating = self.matrix.loc[
                neighbor_id,
                movie_id
            ]

            neighbor_mean = self.user_means.loc[
                neighbor_id
            ]

            numerator += sim * (
                rating - neighbor_mean
            )

            denominator += abs(sim)

        # Calculate final prediction
        prediction = (
            self.user_means.loc[user_id]
            + numerator / denominator
        )

        # Keep prediction within valid rating range
        return np.clip(prediction, 0.5, 5)

    # 3. Evaluate Model using Test Data
    def evaluate(self, k=5):

        actual_ratings = []
        predicted_ratings = []
        baseline_predictions = []

        for _, row in self.test.iterrows():

            user_id = int(row["userId"])
            movie_id = int(row["movieId"])
            actual = row["rating"]

            predicted = self.predict_rating(
                user_id,
                movie_id,
                k=k
            )

            # Movie Average Baseline
            if movie_id in self.matrix.columns:
                baseline = self.matrix[movie_id].mean()
            else:
                baseline = self.global_mean

            actual_ratings.append(actual)
            predicted_ratings.append(predicted)
            baseline_predictions.append(baseline)

        cf_rmse = np.sqrt(
            mean_squared_error(
                actual_ratings,
                predicted_ratings
            )
        )

        baseline_rmse = np.sqrt(
            mean_squared_error(
                actual_ratings,
                baseline_predictions
            )
        )

        print("\n========== MODEL EVALUATION ==========")
        print("Total Test Ratings:", len(self.test))
        print("K Value:", k)

        print(
            "Collaborative Filtering RMSE:",
            round(cf_rmse, 4)
        )

        print(
            "Baseline RMSE:",
            round(baseline_rmse, 4)
        )

        if cf_rmse < baseline_rmse:
            print("\nResult: Collaborative Filtering performs better!")
        else:
            print("\nResult: Baseline performs better!")

        return cf_rmse, baseline_rmse

    # 4. Find Best K Using Validation Data
    def tune_k(self, k_values=range(1, 16)):

        if self.validation is None:
            raise ValueError(
                "Validation data is required for K tuning."
            )

        print("\n========== K VALUE EXPERIMENT ==========")

        k_results = []

        for k in k_values:

            predictions = []

            for _, row in self.validation.iterrows():

                prediction = self.predict_rating(
                    int(row["userId"]),
                    int(row["movieId"]),
                    k=k
                )

                predictions.append(prediction)

            rmse = np.sqrt(
                mean_squared_error(
                    self.validation["rating"],
                    predictions
                )
            )

            k_results.append((k, rmse))

            print(f"K = {k:2d} | RMSE = {rmse:.4f}")

        best_k, best_rmse = min(
            k_results,
            key=lambda x: x[1]
        )

        print("\nBest K:", best_k)
        print("Best Validation RMSE:", round(best_rmse, 4))

        return k_results


# ==========================================
# Main Program
# ==========================================

def main():

    # Load Dataset
    ratings = pd.read_csv(
        "data/ml-latest-small/ratings.csv"
    )

    # Split Dataset into Train, Validation and Test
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

    # Create Recommender
    recommender = CollaborativeFilteringRecommender(
        ratings,
        train_df=train_df,
        validation_df=validation_df,
        test_df=test_df
    )

    # Test One Prediction
    sample = recommender.test.iloc[0]

    predicted = recommender.predict_rating(
        int(sample["userId"]),
        int(sample["movieId"])
    )

    print("\n========== SAMPLE PREDICTION ==========")
    print("User ID:", int(sample["userId"]))
    print("Movie ID:", int(sample["movieId"]))
    print("Actual Rating:", sample["rating"])
    print("Predicted Rating:", round(predicted, 2))

    # Tune K using Validation Data
    k_results = recommender.tune_k(range(1, 16))

    # Find Best K
    best_k, best_validation_rmse = min(
        k_results,
        key=lambda x: x[1]
    )

    # Final Evaluation using Test Data
    recommender.evaluate(k=best_k)


if __name__ == "__main__":
    main()
