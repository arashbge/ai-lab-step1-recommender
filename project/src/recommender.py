
"""
سیستم پیشنهاددهنده فیلم با قابلیت به‌روزرسانی محیط
(چالش کثیفی مجدد / تغییر در طول زمان)

ایده برگرفته از تمرین کلاسی ربات جاروبرقی و توسعه‌یافته
برای پروژه سیستم پیشنهاد فیلم.
"""

import pandas as pd


class MovieRecommender:
    """سیستم پیشنهاددهنده فیلم با قابلیت تطبیق با تغییرات محیط"""

    def __init__(self, ratings_df, movies_df):
        self.ratings = ratings_df.copy()
        self.movies = movies_df.copy()

    def get_popular_movies(self, top_k=5):
        """پیشنهاد فیلم‌های محبوب بر اساس میانگین امتیاز و تعداد رأی"""

        if self.ratings.empty:
            return self.movies.head(top_k)

        # محاسبه تعداد امتیازها و میانگین امتیاز هر فیلم
        movie_stats = self.ratings.groupby("movieId")["rating"].agg(
            ["mean", "count"]
        )

        # حذف فیلم‌هایی که کمتر از 5 امتیاز دارند
        popular_movies = movie_stats[movie_stats["count"] >= 5]

        # اگر فیلمی با حداقل 5 رأی وجود نداشت، از همه فیلم‌ها استفاده کن
        if popular_movies.empty:
            popular_movies = movie_stats

        # مرتب‌سازی بر اساس میانگین امتیاز و تعداد رأی
        popular_movies = popular_movies.sort_values(
            by=["mean", "count"],
            ascending=False
        )

        popular_ids = popular_movies.head(top_k).index

        return self.movies[
            self.movies["movieId"].isin(popular_ids)
        ].head(top_k)

    def recommend_for_user(self, user_id, top_k=5):
        """پیشنهاد فیلم بر اساس ژانرهای مورد علاقه کاربر"""

        # بررسی وجود کاربر در داده‌ها
        if user_id not in self.ratings["userId"].values:
            return self.get_popular_movies(top_k)

        # تمام فیلم‌هایی که کاربر قبلاً به آن‌ها امتیاز داده
        user_ratings = self.ratings[
            self.ratings["userId"] == user_id
        ]

        rated_movies = user_ratings["movieId"]

        # فیلم‌هایی که کاربر امتیاز 4 یا بیشتر داده است
        liked_movies = user_ratings[
            user_ratings["rating"] >= 4
        ]["movieId"]

        # پیدا کردن ژانرهای فیلم‌های مورد علاقه
        liked_genres = self.movies[
            self.movies["movieId"].isin(liked_movies)
        ]["genres"].dropna().str.split("|")

        genre_counts = pd.Series(
            [genre for sublist in liked_genres for genre in sublist]
        ).value_counts()

        # اگر ژانر مورد علاقه‌ای پیدا نشد
        if genre_counts.empty:
            return self.get_popular_movies(top_k)

        # انتخاب پرتکرارترین ژانر
        favorite_genre = genre_counts.index[0]

        # پیدا کردن فیلم‌های همان ژانر که کاربر قبلاً ندیده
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
    # شبیه‌سازی تغییر محیط در طول زمان
    # ---------------------------------------------------------

    def simulate_time_passing(
        self, user_id, new_rating_movie_id, new_rating_value
    ):
        """
        شبیه‌سازی گذر زمان:
        کاربر یک فیلم جدید می‌بیند و به آن امتیاز می‌دهد.
        """

        # بررسی معتبر بودن امتیاز
        if not 0.5 <= new_rating_value <= 5:
            raise ValueError("Rating must be between 0.5 and 5.")

        # بررسی اینکه فیلم در سیستم وجود دارد
        if new_rating_movie_id not in self.movies["movieId"].values:
            raise ValueError("Movie ID does not exist.")

        # اگر کاربر قبلاً به این فیلم امتیاز داده، امتیاز قبلی را به‌روزرسانی کن
        existing_rating = (
            (self.ratings["userId"] == user_id)
            & (self.ratings["movieId"] == new_rating_movie_id)
        )

        if existing_rating.any():
            self.ratings.loc[existing_rating, "rating"] = new_rating_value
            print("امتیاز قبلی کاربر به‌روزرسانی شد.")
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

            print("امتیاز جدید کاربر ثبت شد.")

        print(
            f"محیط تغییر کرد: کاربر {user_id} به فیلم "
            f"{new_rating_movie_id} امتیاز {new_rating_value} داد."
        )

        # تولید پیشنهادهای جدید با توجه به سلیقه به‌روز شده
        return self.recommend_for_user(user_id)

    def add_new_movie(self, movie_id, title, genres):
        """شبیه‌سازی اضافه شدن فیلم جدید به کاتالوگ"""

        # جلوگیری از ثبت فیلم تکراری
        if movie_id in self.movies["movieId"].values:
            print("این فیلم قبلاً در سیستم ثبت شده است.")
            return

        new_movie = pd.DataFrame({
            "movieId": [movie_id],
            "title": [title],
            "genres": [genres]
        })

        self.movies = pd.concat(
            [self.movies, new_movie],
            ignore_index=True
        )

        print(f"محیط تغییر کرد: فیلم جدید '{title}' به سیستم اضافه شد.")
