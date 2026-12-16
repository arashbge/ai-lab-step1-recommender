
import pandas as pd
from project.src.recommender import MovieRecommender

# بارگذاری داده‌ها
movies = pd.read_csv("data/ml-latest-small/movies.csv")
ratings = pd.read_csv("data/ml-latest-small/ratings.csv")

# ساخت سیستم پیشنهاددهنده
recommender = MovieRecommender(ratings, movies)

user_id = 1

# مرحله اول: پیشنهادهای اولیه
print("========== BEFORE CHANGE ==========")

before = recommender.recommend_for_user(user_id)

print(before[["movieId", "title", "genres"]])

# مرحله دوم: اضافه شدن یک امتیاز جدید
print("\n========== ENVIRONMENT CHANGE ==========")

# پیدا کردن یک فیلم کمدی که کاربر هنوز امتیاز نداده
user_rated = ratings[
    ratings["userId"] == user_id
]["movieId"]

comedy_movies = movies[
    movies["genres"].str.contains("Comedy", regex=False, na=False)
    & ~movies["movieId"].isin(user_rated)
]

new_movie_id = comedy_movies.iloc[0]["movieId"]

print("New movie:", comedy_movies.iloc[0]["title"])

# کاربر به فیلم جدید امتیاز 5 می‌دهد
after = recommender.simulate_time_passing(
    user_id,
    int(new_movie_id),
    5
)

# مرحله سوم: پیشنهادهای جدید
print("\n========== AFTER CHANGE ==========")

print(after[["movieId", "title", "genres"]])


print("\n========== USER GENRE PREFERENCES ==========")

user_ratings = recommender.ratings[
    recommender.ratings["userId"] == user_id
]

liked_movies = user_ratings[
    user_ratings["rating"] >= 4
]["movieId"]

liked_genres = recommender.movies[
    recommender.movies["movieId"].isin(liked_movies)
]["genres"].dropna().str.split("|")

genre_counts = pd.Series(
    [genre for sublist in liked_genres for genre in sublist]
).value_counts()

print(genre_counts)


print("\n========== ADD NEW MOVIE ==========")

recommender.add_new_movie(
    movie_id=20000,
    title="AI Movie Test",
    genres="Action|Sci-Fi"
)

# بررسی اضافه شدن فیلم
new_movie = recommender.movies[
    recommender.movies["movieId"] == 20000
]

print(new_movie)

# بررسی جلوگیری از ثبت فیلم تکراری
print("\n========== DUPLICATE MOVIE TEST ==========")

recommender.add_new_movie(
    movie_id=20000,
    title="AI Movie Test",
    genres="Action|Sci-Fi"
)
