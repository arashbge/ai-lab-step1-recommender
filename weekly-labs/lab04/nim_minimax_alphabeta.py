
# ==========================================
# Nim Game
# Minimax, Alpha-Beta and Move Ordering
# 200 Random Experiments
# ==========================================

import random
import csv
import os
import statistics


# ==========================================
# Game Functions
# ==========================================

def moves(state):
    """Generate all legal moves."""

    possible_moves = []

    for heap_index in range(3):

        for stones in range(1, state[heap_index] + 1):

            new_state = list(state)
            new_state[heap_index] -= stones

            possible_moves.append(
                (tuple(new_state), (heap_index, stones))
            )

    return possible_moves


def is_terminal(state):
    """Check if the game is finished."""

    return all(stones == 0 for stones in state)


# ==========================================
# Minimax Algorithm
# ==========================================

def minimax(state, maximizing_player, counter):

    counter[0] += 1

    if is_terminal(state):

        if maximizing_player:
            return -1, None

        return 1, None

    possible_moves = moves(state)

    if maximizing_player:

        best_score = -float("inf")
        best_move = None

        for new_state, move in possible_moves:

            score, _ = minimax(
                new_state,
                False,
                counter
            )

            if score > best_score:

                best_score = score
                best_move = move

        return best_score, best_move

    else:

        best_score = float("inf")
        best_move = None

        for new_state, move in possible_moves:

            score, _ = minimax(
                new_state,
                True,
                counter
            )

            if score < best_score:

                best_score = score
                best_move = move

        return best_score, best_move


# ==========================================
# Alpha-Beta Algorithm
# ==========================================

def alpha_beta(
    state,
    maximizing_player,
    alpha,
    beta,
    counter,
    move_ordering=False
):

    counter[0] += 1

    if is_terminal(state):

        if maximizing_player:
            return -1, None

        return 1, None

    possible_moves = moves(state)

    # Move Ordering

    if move_ordering:

        possible_moves = sorted(
            possible_moves,
            key=lambda item: item[1][1],
            reverse=True
        )

    if maximizing_player:

        best_score = -float("inf")
        best_move = None

        for new_state, move in possible_moves:

            score, _ = alpha_beta(
                new_state,
                False,
                alpha,
                beta,
                counter,
                move_ordering
            )

            if score > best_score:

                best_score = score
                best_move = move

            alpha = max(alpha, best_score)

            if beta <= alpha:
                break

        return best_score, best_move

    else:

        best_score = float("inf")
        best_move = None

        for new_state, move in possible_moves:

            score, _ = alpha_beta(
                new_state,
                True,
                alpha,
                beta,
                counter,
                move_ordering
            )

            if score < best_score:

                best_score = score
                best_move = move

            beta = min(beta, best_score)

            if beta <= alpha:
                break

        return best_score, best_move


# ==========================================
# 200 Random Experiments
# ==========================================

def run_experiments(number_of_games=200):

    random.seed(42)

    results = []

    for game_number in range(1, number_of_games + 1):

        # Generate a random initial state

        initial_state = (
            random.randint(1, 4),
            random.randint(1, 4),
            random.randint(1, 4)
        )

        # Minimax

        minimax_counter = [0]

        minimax_score, minimax_move = minimax(
            initial_state,
            True,
            minimax_counter
        )

        # Alpha-Beta without Move Ordering

        alpha_beta_counter = [0]

        alpha_beta_score, alpha_beta_move = alpha_beta(
            initial_state,
            True,
            -float("inf"),
            float("inf"),
            alpha_beta_counter,
            False
        )

        # Alpha-Beta with Move Ordering

        ordered_counter = [0]

        ordered_score, ordered_move = alpha_beta(
            initial_state,
            True,
            -float("inf"),
            float("inf"),
            ordered_counter,
            True
        )

        # Check whether all algorithms agree

        same_result = (
            minimax_score == alpha_beta_score
            == ordered_score
        )

        results.append({

            "Game": game_number,

            "Heap_1": initial_state[0],
            "Heap_2": initial_state[1],
            "Heap_3": initial_state[2],

            "Minimax_Score": minimax_score,
            "Minimax_Nodes": minimax_counter[0],

            "AlphaBeta_Score": alpha_beta_score,
            "AlphaBeta_Nodes": alpha_beta_counter[0],

            "Ordered_Score": ordered_score,
            "Ordered_Nodes": ordered_counter[0],

            "Same_Result": same_result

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
        "nim_200_experiments.csv"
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
# Analyze Results
# ==========================================

def analyze_results(results):

    minimax_nodes = [
        row["Minimax_Nodes"] for row in results
    ]

    alpha_beta_nodes = [
        row["AlphaBeta_Nodes"] for row in results
    ]

    ordered_nodes = [
        row["Ordered_Nodes"] for row in results
    ]

    print("\n========== EXPERIMENT SUMMARY ==========")

    print("Total Experiments:", len(results))

    print(
        "All Algorithms Agree:",
        all(row["Same_Result"] for row in results)
    )

    print("\nAverage Visited Nodes:")

    print(
        "Minimax:",
        round(statistics.mean(minimax_nodes), 2)
    )

    print(
        "Alpha-Beta:",
        round(statistics.mean(alpha_beta_nodes), 2)
    )

    print(
        "Alpha-Beta + Move Ordering:",
        round(statistics.mean(ordered_nodes), 2)
    )

    minimax_reduction = (
        (
            statistics.mean(minimax_nodes)
            - statistics.mean(alpha_beta_nodes)
        )
        / statistics.mean(minimax_nodes)
    ) * 100

    ordering_reduction = (
        (
            statistics.mean(alpha_beta_nodes)
            - statistics.mean(ordered_nodes)
        )
        / statistics.mean(alpha_beta_nodes)
    ) * 100

    print("\nAverage Node Reduction:")

    print(
        "Alpha-Beta vs Minimax:",
        round(minimax_reduction, 2),
        "%"
    )

    print(
        "Move Ordering vs Alpha-Beta:",
        round(ordering_reduction, 2),
        "%"
    )


# ==========================================
# Main Program
# ==========================================

if __name__ == "__main__":

    print("========== NIM RANDOM EXPERIMENTS ==========")

    experiment_results = run_experiments(200)

    save_results(experiment_results)

    analyze_results(experiment_results)

    print("\nAll experiments completed successfully.")
