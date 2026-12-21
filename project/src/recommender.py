
"""
Movie Recommendation System with Environment Updates
(Changes Over Time)

Inspired by the classroom vacuum cleaner environment challenge
and adapted for the movie recommendation project.
"""

import pandas as pd


class MovieRecommender:
    """Movie recommender that adapts to changes in the environment."""

    def __init__(self, ratings_df, movies_df):
        self.ratings = ratings_df.copy()
        self.movies = movies_df.copy()

    def get_popular_movies(self, top_k=5):
        """Recommend popular movies based on average rating and rating count."""

        if top_k <= 0:
            return self.movies.head(0)

        if self.ratings.empty:
            return self.movies.head(top_k)

        movie_stats = self.ratings.groupby("movieId")["rating"].agg(
            ["mean", "count"]
        )

        # Prefer movies with at least 5 ratings.
        popular_movies = movie_stats[movie_stats["count"] >= 5]

        # Use all rated movies if fewer than 5 ratings are available.
        if popular_movies.empty:
            popular_movies = movie_stats

        popular_movies = popular_movies.sort_values(
            by=["mean", "count"],
            ascending=False
        )

        popular_ids = popular_movies.head(top_k).index

        return self.movies[
            self.movies["movieId"].isin(popular_ids)
        ].head(top_k)

    def recommend_for_user(self, user_id, top_k=5):
        """Recommend movies based on the user's favorite genres."""

        if top_k <= 0:
            return self.movies.head(0)

        # Check whether the user exists.
        if user_id not in self.ratings["userId"].values:
            return self.get_popular_movies(top_k)

        user_ratings = self.ratings[
            self.ratings["userId"] == user_id
        ]

        rated_movies = user_ratings["movieId"]

        # Movies rated 4 or higher are considered liked.
        liked_movies = user_ratings[
            user_ratings["rating"] >= 4
        ]["movieId"]

        # Find genres of movies the user likes.
        liked_genres = self.movies[
            self.movies["movieId"].isin(liked_movies)
        ]["genres"].dropna().str.split("|")

        genre_counts = pd.Series(
            [
                genre
                for sublist in liked_genres
                for genre in sublist
                if genre and genre != "(no genres listed)"
            ]
        ).value_counts()

        # Fall back to popular movies if no favorite genre is found.
        if genre_counts.empty:
            return self.get_popular_movies(top_k)

        favorite_genre = genre_counts.index[0]

        # Find unseen movies belonging to the favorite genre.
        candidates = self.movies[
            self.movies["genres"].str.contains(
                favorite_genre,
                regex=False,
                na=False
            )
            & ~self.movies["movieId"].isin(rated_movies)
        ]

        return candidates.head(top_k)

    # ---------------------------------------------------------
    # Simulating environment changes over time
    # ---------------------------------------------------------

    def simulate_time_passing(
        self, user_id, new_rating_movie_id, new_rating_value
    ):
        """
        Simulate time passing:
        A user watches a new movie and gives it a rating.
        """

        try:
            new_rating_value = float(new_rating_value)
        except (TypeError, ValueError):
            raise ValueError("Rating must be a number between 0.5 and 5.")

        # Validate the rating value.
        if not 0.5 <= new_rating_value <= 5:
            raise ValueError("Rating must be between 0.5 and 5.")

        # Check whether the movie exists.
        if new_rating_movie_id not in self.movies["movieId"].values:
            raise ValueError("Movie ID does not exist.")

        # Check whether the user has already rated this movie.
        existing_rating = (
            (self.ratings["userId"] == user_id)
            & (self.ratings["movieId"] == new_rating_movie_id)
        )

        if existing_rating.any():
            self.ratings.loc[
                existing_rating, "rating"
            ] = new_rating_value

            print("Previous user rating has been updated.")

        else:
            new_row = pd.DataFrame({
                "userId": [user_id],
                "movieId": [new_rating_movie_id],
                "rating": [new_rating_value]
            })

            self.ratings = pd.concat(
                [self.ratings, new_row],
                ignore_index=True
            )

            print("New user rating has been added.")

        print(
            f"Environment changed: User {user_id} rated "
            f"movie {new_rating_movie_id} with {new_rating_value}."
        )

        # Generate updated recommendations.
        return self.recommend_for_user(user_id)

    def add_new_movie(self, movie_id, title, genres):
        """Simulate adding a new movie to the catalog."""

        # Prevent duplicate movie IDs.
        if movie_id in self.movies["movieId"].values:
            print("This movie already exists in the system.")
            return

        # Validate movie information.
        if not isinstance(title, str) or not title.strip():
            raise ValueError("Movie title must be a non-empty string.")

        if not isinstance(genres, str) or not genres.strip():
            raise ValueError("Movie genres must be a non-empty string.")

        new_movie = pd.DataFrame({
            "movieId": [movie_id],
            "title": [title.strip()],
            "genres": [genres.strip()]
        })

        self.movies = pd.concat(
            [self.movies, new_movie],
            ignore_index=True
        )

        print(
            f"Environment changed: New movie '{title}' "
            "has been added to the system."
        )
