
# ==========================================
# Nim: Smart Player vs Random Player
# 200 Random Games
# ==========================================

import random
import csv
import os

from nim_minimax_alphabeta import (
    moves,
    is_terminal,
    minimax,
    alpha_beta
)


# ==========================================
# Best Move for Smart Player A
# ==========================================

def best_move(state):

    possible_moves = moves(state)

    best_score = float("-inf")
    selected_state = None

    for new_state, move in possible_moves:

        score, _ = alpha_beta(
            new_state,
            False,
            float("-inf"),
            float("inf"),
            [0],
            True
        )

        if score > best_score:

            best_score = score
            selected_state = new_state

    return selected_state


# ==========================================
# Play One Game
# ==========================================

def play_game(initial_state):

    board = initial_state
    player = "A"
    number_of_moves = 0

    while not is_terminal(board):

        if player == "A":

            board = best_move(board)

        else:

            options = moves(board)

            selected_move = random.choice(options)

            board = selected_move[0]

        player = "B" if player == "A" else "A"

        number_of_moves += 1

    winner = "B" if player == "A" else "A"

    return winner, number_of_moves


# ==========================================
# Run 200 Experiments
# ==========================================

def run_experiments(number_of_games=200):

    random.seed(42)

    results = []

    for game_number in range(1, number_of_games + 1):

        # Random initial state

        initial_state = (
            random.randint(1, 4),
            random.randint(1, 4),
            random.randint(1, 4)
        )

        total_stones = sum(initial_state)

        # Nim Sum using XOR

        nim_sum = (
            initial_state[0]
            ^ initial_state[1]
            ^ initial_state[2]
        )

        # Minimax node count

        minimax_counter = [0]

        minimax_score, _ = minimax(
            initial_state,
            True,
            minimax_counter
        )

        # Alpha-Beta node count (without Move Ordering)

        alpha_beta_counter = [0]

        alpha_beta_score, _ = alpha_beta(
            initial_state,
            True,
            float("-inf"),
            float("inf"),
            alpha_beta_counter,
            False
        )

        # Play Smart A against Random B

        winner, number_of_moves = play_game(
            initial_state
        )

        results.append({

            "game": game_number,

            "p1": initial_state[0],
            "p2": initial_state[1],
            "p3": initial_state[2],

            "total": total_stones,

            "nim_sum": nim_sum,

            "first_wins": minimax_score > 0,

            "nodes_minimax": minimax_counter[0],

            "nodes_alphabeta": alpha_beta_counter[0],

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
# Save Results to CSV
# ==========================================

def save_results(results):

    output_path = os.path.join(
        os.path.dirname(__file__),
        "nim_games.csv"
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
# Main Program
# ==========================================

if __name__ == "__main__":

    print("========== SMART vs RANDOM EXPERIMENTS ==========")

    results = run_experiments(200)

    save_results(results)

    smart_wins = sum(
        row["winner"] == "A" for row in results
    )

    random_wins = sum(
        row["winner"] == "B" for row in results
    )

    print("\n========== GAME SUMMARY ==========")

    print("Total Games:", len(results))

    print("Smart Player A Wins:", smart_wins)

    print("Random Player B Wins:", random_wins)

    print(
        "Smart Player Win Rate:",
        round(smart_wins / len(results) * 100, 2),
        "%"
    )

    print("\nAll experiments completed successfully.")
