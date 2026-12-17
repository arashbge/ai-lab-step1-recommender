
# ==========================================
# Nim Game - Smart Player A vs Smart Player B
# Development Challenge: Two Intelligent Players
# ==========================================

import random
import csv
import os

from nim_minimax_alphabeta import moves, is_terminal, alpha_beta


# ==========================================
# Select Best Move
# ==========================================

def best_move(state, maximizing_player):

    if maximizing_player:
        best_score = float("-inf")
    else:
        best_score = float("inf")

    selected_state = None
    selected_move = None

    for new_state, move in moves(state):

        score, _ = alpha_beta(
            new_state,
            not maximizing_player,
            float("-inf"),
            float("inf"),
            [0],
            True
        )

        if maximizing_player:
            if score > best_score:
                best_score = score
                selected_state = new_state
                selected_move = move

        else:
            if score < best_score:
                best_score = score
                selected_state = new_state
                selected_move = move

    return selected_state, selected_move


# ==========================================
# Play One Game
# ==========================================

def play_game(initial_state):

    state = initial_state
    current_player = "A"
    number_of_moves = 0

    while not is_terminal(state):

        state, selected_move = best_move(
            state,
            current_player == "A"
        )

        number_of_moves += 1

        if current_player == "A":
            current_player = "B"
        else:
            current_player = "A"

    # The player who cannot move loses
    if current_player == "A":
        winner = "B"
    else:
        winner = "A"

    return winner, number_of_moves


# ==========================================
# Run Experiments
# ==========================================

def run_experiments(number_of_games=200):

    random.seed(42)
    results = []

    for game_number in range(1, number_of_games + 1):

        initial_state = (
            random.randint(1, 4),
            random.randint(1, 4),
            random.randint(1, 4)
        )

        winner, number_of_moves = play_game(initial_state)

        results.append({
            "game": game_number,
            "p1": initial_state[0],
            "p2": initial_state[1],
            "p3": initial_state[2],
            "total": sum(initial_state),
            "nim_sum": (
                initial_state[0]
                ^ initial_state[1]
                ^ initial_state[2]
            ),
            "moves": number_of_moves,
            "winner": winner
        })

        if game_number % 20 == 0:
            print(
                "Completed:",
                game_number,
                "/",
                number_of_games
            )

    return results


# ==========================================
# Save Results
# ==========================================

def save_results(results):

    output_path = os.path.join(
        os.path.dirname(__file__),
        "nim_smart_vs_smart.csv"
    )

    fieldnames = list(results[0].keys())

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nCSV file saved:", output_path)


# ==========================================
# Main
# ==========================================

if __name__ == "__main__":

    print("========== SMART vs SMART EXPERIMENT ==========")

    results = run_experiments(200)

    save_results(results)

    wins_a = sum(
        row["winner"] == "A"
        for row in results
    )

    wins_b = sum(
        row["winner"] == "B"
        for row in results
    )

    print("\n========== GAME SUMMARY ==========")
    print("Total Games:", len(results))
    print("Smart Player A Wins:", wins_a)
    print("Smart Player B Wins:", wins_b)

    print(
        "Smart Player A Win Rate:",
        round(wins_a / len(results) * 100, 2),
        "%"
    )

    print(
        "Smart Player B Win Rate:",
        round(wins_b / len(results) * 100, 2),
        "%"
    )

    print("\nAll experiments completed successfully.")
