
# ==========================================
# Movie Recommendation System
# Exploratory Data Analysis (EDA)
# ==========================================

import os
import pandas as pd
import matplotlib.pyplot as plt


# مسیر اصلی پروژه
BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

DATA_DIR = os.path.join(BASE_DIR, "data", "ml-latest-small")
REPORT_DIR = os.path.join(BASE_DIR, "project", "reports", "eda")

os.makedirs(REPORT_DIR, exist_ok=True)


# بارگذاری داده‌ها
movies = pd.read_csv(os.path.join(DATA_DIR, "movies.csv"))
ratings = pd.read_csv(os.path.join(DATA_DIR, "ratings.csv"))
tags = pd.read_csv(os.path.join(DATA_DIR, "tags.csv"))
links = pd.read_csv(os.path.join(DATA_DIR, "links.csv"))


# ==========================================
# 1. Data Quality Analysis
# ==========================================

datasets = {
    "movies": movies,
    "ratings": ratings,
    "tags": tags,
    "links": links
}

print("\n========== DATA QUALITY ==========")

for name, data in datasets.items():
    print(f"\n{name.upper()}")
    print("Shape:", data.shape)
    print("Missing values:")
    print(data.isnull().sum())
    print("Duplicate rows:", data.duplicated().sum())


# ==========================================
# 2. Descriptive Statistics
# ==========================================

print("\n========== DESCRIPTIVE STATISTICS ==========")

print("\nRating statistics:")
print(ratings["rating"].describe())

print("\nUser activity:")
print(ratings.groupby("userId").size().describe())

print("\nMovie activity:")
print(ratings.groupby("movieId").size().describe())


# ==========================================
# 3. Rating Distribution
# ==========================================

rating_counts = ratings["rating"].value_counts().sort_index()

plt.figure(figsize=(9, 5))
rating_counts.plot(kind="bar")
plt.title("Rating Distribution")
plt.xlabel("Rating")
plt.ylabel("Number of Ratings")
plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "rating_distribution.png"))
plt.close()


# ==========================================
# 4. Data Sparsity
# ==========================================

user_count = ratings["userId"].nunique()
movie_count = ratings["movieId"].nunique()

total_cells = user_count * movie_count
observed_cells = len(ratings)

sparsity = (1 - observed_cells / total_cells) * 100

print("\n========== DATA SPARSITY ==========")
print("Users:", user_count)
print("Movies:", movie_count)
print("Total matrix cells:", total_cells)
print("Observed ratings:", observed_cells)
print("Sparsity:", round(sparsity, 2), "%")


# ==========================================
# 5. Top 10 Popular Movies
# ==========================================

popular_movies = (
    ratings.groupby("movieId")
    .agg(
        rating_count=("rating", "count"),
        average_rating=("rating", "mean")
    )
    .reset_index()
    .merge(movies, on="movieId")
    .sort_values("rating_count", ascending=False)
    .head(10)
)

print("\n========== TOP 10 POPULAR MOVIES ==========")
print(
    popular_movies[
        ["title", "rating_count", "average_rating"]
    ].to_string(index=False)
)

popular_movies.to_csv(
    os.path.join(REPORT_DIR, "top_10_movies.csv"),
    index=False
)

plt.figure(figsize=(11, 6))
plt.barh(
    popular_movies["title"],
    popular_movies["rating_count"]
)
plt.gca().invert_yaxis()
plt.title("Top 10 Popular Movies")
plt.xlabel("Number of Ratings")
plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "top_10_movies.png"))
plt.close()


# ==========================================
# 6. Genre Analysis
# ==========================================

movie_genres = movies.assign(
    genre=movies["genres"].str.split("|")
).explode("genre")

genre_stats = (
    ratings.merge(
        movie_genres[["movieId", "genre"]],
        on="movieId"
    )
    .groupby("genre")
    .agg(
        rating_count=("rating", "count"),
        average_rating=("rating", "mean")
    )
    .sort_values("rating_count", ascending=False)
)

print("\n========== GENRE ANALYSIS ==========")
print(genre_stats.round(3).to_string())

genre_stats.to_csv(
    os.path.join(REPORT_DIR, "genre_analysis.csv")
)

plt.figure(figsize=(11, 7))
genre_stats["rating_count"].sort_values().plot(kind="barh")
plt.title("Ratings by Genre")
plt.xlabel("Number of Ratings")
plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "genre_rating_counts.png"))
plt.close()

plt.figure(figsize=(11, 7))
genre_stats["average_rating"].sort_values().plot(kind="barh")
plt.title("Average Rating by Genre")
plt.xlabel("Average Rating")
plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "genre_average_ratings.png"))
plt.close()


# ==========================================
# 7. Time Analysis
# ==========================================

ratings["date"] = pd.to_datetime(
    ratings["timestamp"], unit="s"
)

ratings["year"] = ratings["date"].dt.year

yearly_ratings = ratings.groupby("year").size()

print("\n========== TIME ANALYSIS ==========")
print("Date range:", ratings["date"].min(), "to", ratings["date"].max())
print("\nRatings per year:")
print(yearly_ratings.to_string())

yearly_ratings.to_csv(
    os.path.join(REPORT_DIR, "yearly_ratings.csv")
)

plt.figure(figsize=(11, 5))
yearly_ratings.plot(kind="line", marker="o")
plt.title("Number of Ratings per Year")
plt.xlabel("Year")
plt.ylabel("Number of Ratings")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "yearly_ratings.png"))
plt.close()


# ==========================================
# 8. Save Final Summary
# ==========================================

summary = f"""
MOVIE RECOMMENDER SYSTEM - EDA SUMMARY

Dataset:
MovieLens Latest Small

Users: {user_count}
Rated Movies: {movie_count}
Total Ratings: {observed_cells}

Average Rating: {ratings["rating"].mean():.3f}
Rating Standard Deviation: {ratings["rating"].std():.3f}

Data Sparsity: {sparsity:.2f}%

Date Range:
{ratings["date"].min()} to {ratings["date"].max()}

EDA completed successfully.
"""

with open(
    os.path.join(REPORT_DIR, "eda_summary.txt"),
    "w",
    encoding="utf-8"
) as file:
    file.write(summary)


print("\nEDA completed successfully!")
print("Reports saved in:", REPORT_DIR)
