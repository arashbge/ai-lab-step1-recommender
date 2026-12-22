
# ==========================================
# Hybrid Movie Recommendation System
# Genre-Based + Collaborative Filtering
# ==========================================

from project.src.recommender import MovieRecommender
from project.src.collaborative_filtering import CollaborativeFilteringRecommender


class HybridRecommender:

    # 1. Initialize the Hybrid Recommender
    def __init__(
        self,
        ratings_df,
        movies_df,
        genre_weight=0.3,
        cf_weight=0.7,
        train_df=None,
        test_df=None
    ):

        # Validate weights
        if genre_weight < 0 or cf_weight < 0:
            raise ValueError("Weights cannot be negative.")

        if genre_weight + cf_weight == 0:
            raise ValueError("At least one weight must be positive.")

        # Normalize weights
        total_weight = genre_weight + cf_weight

        self.genre_weight = genre_weight / total_weight
        self.cf_weight = cf_weight / total_weight

        # Use shared Train and Test datasets if provided
        if train_df is not None and test_df is not None:

            self.train = train_df.copy()
            self.test = test_df.copy()

            # Genre-Based Recommender
            self.genre_recommender = MovieRecommender(
                self.train,
                movies_df
            )

            # Collaborative Filtering Recommender
            self.cf_recommender = CollaborativeFilteringRecommender(
                ratings_df,
                train_df=self.train,
                test_df=self.test
            )

        else:

            # Default behavior
            self.train = ratings_df.copy()
            self.test = None

            self.genre_recommender = MovieRecommender(
                ratings_df,
                movies_df
            )

            self.cf_recommender = CollaborativeFilteringRecommender(
                ratings_df
            )

    # 2. Get User Genre Preferences
    def get_user_genre_counts(self, user_id):

        user_ratings = self.genre_recommender.ratings[
            self.genre_recommender.ratings["userId"] == user_id
        ]

        liked_movies = user_ratings[
            user_ratings["rating"] >= 4
        ]["movieId"]

        liked_genres = self.genre_recommender.movies[
            self.genre_recommender.movies["movieId"].isin(liked_movies)
        ]["genres"].dropna().str.split("|")

        genre_counts = {}

        for genres in liked_genres:
            for genre in genres:
                if genre != "(no genres listed)":
                    genre_counts[genre] = (
                        genre_counts.get(genre, 0) + 1
                    )

        return genre_counts

    # 3. Calculate Genre Score
    def calculate_genre_score(self, user_id, movie_id):

        genre_counts = self.get_user_genre_counts(user_id)

        if not genre_counts:
            return 0

        movie_data = self.genre_recommender.movies[
            self.genre_recommender.movies["movieId"] == movie_id
        ]

        if movie_data.empty:
            return 0

        genres = str(movie_data.iloc[0]["genres"]).split("|")

        if genres == ["(no genres listed)"]:
            return 0

        total_genre_count = sum(genre_counts.values())

        genre_match = sum(
            genre_counts.get(genre, 0)
            for genre in genres
        )

        genre_score = (
            genre_match / (len(genres) * total_genre_count)
        ) * 5

        return genre_score

    # 4. Predict Rating Using Hybrid Model
    def predict_rating(self, user_id, movie_id, k=15):

        genre_score = self.calculate_genre_score(
            user_id,
            movie_id
        )

        cf_score = self.cf_recommender.predict_rating(
            user_id,
            movie_id,
            k=k
        )

        hybrid_score = (
            self.genre_weight * genre_score
            + self.cf_weight * cf_score
        )

        return hybrid_score

    # 5. Recommend Movies to User
    def recommend_for_user(self, user_id, top_k=5, k=15):

        user_ratings = self.genre_recommender.ratings[
            self.genre_recommender.ratings["userId"] == user_id
        ]

        # Return popular movies for unknown users
        if user_ratings.empty:
            return self.genre_recommender.get_popular_movies(top_k)

        # Find movies already rated by user
        rated_movies = user_ratings["movieId"].tolist()

        # Select movies not rated by user
        candidates = self.genre_recommender.movies[
            ~self.genre_recommender.movies["movieId"].isin(rated_movies)
        ].copy()

        # Keep only movies with at least 10 ratings
        rating_counts = self.genre_recommender.ratings["movieId"].value_counts()
        popular_ids = rating_counts[rating_counts >= 10].index
        candidates = candidates[candidates["movieId"].isin(popular_ids)]

        # Calculate Hybrid Score
        scores = []

        for _, movie in candidates.iterrows():

            movie_id = movie["movieId"]

            score = self.predict_rating(
                user_id,
                movie_id,
                k=k
            )

            scores.append(score)

        candidates["hybrid_score"] = scores
        candidates["rating_count"] = candidates["movieId"].map(rating_counts)

        # Sort by score, then by number of ratings
        recommendations = candidates.sort_values(
            by=["hybrid_score", "rating_count"],
            ascending=False
        )

        return recommendations.head(top_k)
