import pandas as pd
from project.src.recommender import MovieRecommender


# Load dataset
movies = pd.read_csv("data/ml-latest-small/movies.csv")
ratings = pd.read_csv("data/ml-latest-small/ratings.csv")

recommender = MovieRecommender(ratings, movies)

user_id = 1
target_genre = "Comedy"


# Calculate user's genre preferences
def get_genre_preferences():
    user_ratings = recommender.ratings[
        recommender.ratings["userId"] == user_id
    ]

    liked_movies = user_ratings[
        user_ratings["rating"] >= 4
    ]["movieId"]

    liked_genres = recommender.movies[
        recommender.movies["movieId"].isin(liked_movies)
    ]["genres"].str.split("|").explode()

    return liked_genres.value_counts()


# Get recommendations before changes
print("\n========== BEFORE ENVIRONMENT CHANGE ==========")

before_recommendations = recommender.recommend_for_user(user_id)
before_preferences = get_genre_preferences()

print("\nInitial Genre Preferences:")
print(before_preferences)

print("\nInitial Recommendations:")
print(before_recommendations[["movieId", "title", "genres"]])


# Simulate changing user interests over time
print("\n========== SIMULATING CHANGING USER INTERESTS ==========")

initial_favorite = before_preferences.index[0]
print("Initial Favorite Genre:", initial_favorite)

user_rated_movies = recommender.ratings[
    recommender.ratings["userId"] == user_id
]["movieId"]

candidate_movies = recommender.movies[
    recommender.movies["genres"].str.contains(
        target_genre, regex=False, na=False
    )
    &
    ~recommender.movies["genres"].str.contains(
        initial_favorite, regex=False, na=False
    )
    &
    ~recommender.movies["movieId"].isin(user_rated_movies)
]

for _, movie in candidate_movies.iterrows():

    recommender.simulate_time_passing(
        user_id,
        int(movie["movieId"]),
        5
    )

    updated_preferences = get_genre_preferences()

    if updated_preferences.index[0] == target_genre:
        print("\nUser preference has changed!")
        break


# Get recommendations after changes
print("\n========== AFTER ENVIRONMENT CHANGE ==========")

after_preferences = get_genre_preferences()
after_recommendations = recommender.recommend_for_user(user_id)

print("\nUpdated Genre Preferences:")
print(after_preferences)

print("\nUpdated Favorite Genre:", after_preferences.index[0])

print("\nUpdated Recommendations:")
print(after_recommendations[["movieId", "title", "genres"]])


# Compare recommendation results
before_ids = set(before_recommendations["movieId"])
after_ids = set(after_recommendations["movieId"])

print("\n========== RECOMMENDATION COMPARISON ==========")
print("Same Recommendations:", before_ids == after_ids)
print("Number of Common Movies:", len(before_ids & after_ids))
print("Number of Changed Movies:", len(before_ids - after_ids))


# Test adding a new movie to the environment
print("\n========== ADDING A NEW MOVIE ==========")

recommender.add_new_movie(
    20000,
    "AI Movie Test",
    "Action|Sci-Fi"
)

print("\nNew movie added successfully!")


# Test duplicate movie prevention
print("\n========== DUPLICATE MOVIE TEST ==========")

recommender.add_new_movie(
    20000,
    "AI Movie Test",
    "Action|Sci-Fi"
)