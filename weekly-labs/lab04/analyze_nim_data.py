
# ==========================================
# Nim Game - Data Quality and Statistical Analysis
# ==========================================

import os
import pandas as pd

# File paths
folder = os.path.dirname(__file__)
csv_path = os.path.join(folder, "nim_games.csv")
report_path = os.path.join(folder, "nim_data_analysis.txt")

# Read dataset
df = pd.read_csv(csv_path)


# Display and save results
with open(report_path, "w", encoding="utf-8") as report:

    def show(title, value):
        print(f"\n{title}")
        print(value)

        report.write(f"\n{title}\n")
        report.write(str(value))
        report.write("\n")

    print("========== NIM DATA ANALYSIS ==========")
    report.write("========== NIM DATA ANALYSIS ==========\n")

    # 1. Dataset shape
    show("1. DATASET SHAPE", df.shape)

    # 2. Missing values
    show("2. MISSING VALUES", df.isnull().sum())
    show("TOTAL MISSING VALUES", df.isnull().sum().sum())

    # 3. Duplicate rows
    show("3. DUPLICATE ROWS", df.duplicated().sum())

    # 4. Data types
    show("4. DATA TYPES", df.dtypes)

    # 5. Descriptive statistics
    show("5. DESCRIPTIVE STATISTICS", df.describe())

    # 6. Statistical measures
    numeric_columns = [
        "total",
        "nim_sum",
        "nodes_minimax",
        "nodes_alphabeta",
        "moves"
    ]

    statistics = df[numeric_columns].agg(
        ["mean", "var", "std", "median"]
    )

    show("6. STATISTICAL MEASURES", statistics)

    # 7. Analytical questions

    # Question 1:
    # What percentage of starting positions are winning for Player A?

    first_player_win_rate = (
        df["first_wins"].mean() * 100
    )

    show(
        "7. FIRST PLAYER WINNING POSITIONS (%)",
        round(first_player_win_rate, 2)
    )

    # Question 2:
    # Does nim_sum != 0 agree with first_wins?

    nim_sum_prediction = df["nim_sum"] != 0

    agreement = (
        nim_sum_prediction == df["first_wins"]
    ).mean() * 100

    show(
        "8. NIM-SUM AND FIRST-WINS AGREEMENT (%)",
        round(agreement, 2)
    )

    # Question 3:
    # What percentage of Minimax nodes does Alpha-Beta use?

    total_minimax_nodes = df["nodes_minimax"].sum()
    total_alphabeta_nodes = df["nodes_alphabeta"].sum()

    alphabeta_percentage = (
        total_alphabeta_nodes / total_minimax_nodes * 100
    )

    node_reduction = 100 - alphabeta_percentage

    show(
        "9. ALPHA-BETA NODES AS PERCENTAGE OF MINIMAX (%)",
        round(alphabeta_percentage, 3)
    )

    show(
        "NODE REDUCTION (%)",
        round(node_reduction, 3)
    )

    # Question 4:
    # What percentage of games does Smart Player A win against Random B?

    wins_a = (df["winner"] == "A").sum()
    total_games = len(df)

    smart_win_rate = wins_a / total_games * 100

    show("10. SMART PLAYER A WINS", wins_a)

    show(
        "SMART PLAYER A WIN RATE AGAINST RANDOM B (%)",
        round(smart_win_rate, 2)
    )

    # Additional analysis:
    # Player A win rate by total number of stones

    win_rate_by_total = (
        df.assign(A_win=(df["winner"] == "A"))
        .groupby("total")["A_win"]
        .mean() * 100
    )

    show(
        "11. PLAYER A WIN RATE BY TOTAL STONES (%)",
        win_rate_by_total.round(2)
    )

    # Correlation matrix

    correlation = df[
        ["total", "nodes_minimax", "nodes_alphabeta"]
    ].corr()

    show(
        "12. CORRELATION MATRIX",
        correlation.round(3)
    )

    print("\nAnalysis completed successfully.")
    report.write("\nAnalysis completed successfully.\n")

print("\nReport saved:", report_path)
