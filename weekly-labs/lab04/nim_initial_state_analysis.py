
# ==========================================
# Nim: Initial State Node Analysis
# Initial State: (3, 4, 5)
# ==========================================

from nim_minimax_alphabeta import minimax, alpha_beta


def analyze_initial_state():

    initial_state = (3, 4, 5)

    print("========== INITIAL STATE ANALYSIS ==========")
    print("Initial State:", initial_state)

    # Minimax

    minimax_counter = [0]

    minimax_score, _ = minimax(
        initial_state,
        True,
        minimax_counter
    )

    # Alpha-Beta without Move Ordering

    alphabeta_counter = [0]

    alphabeta_score, _ = alpha_beta(
        initial_state,
        True,
        float("-inf"),
        float("inf"),
        alphabeta_counter,
        False
    )

    # Alpha-Beta with Move Ordering

    ordered_counter = [0]

    ordered_score, _ = alpha_beta(
        initial_state,
        True,
        float("-inf"),
        float("inf"),
        ordered_counter,
        True
    )

    # Display Results

    print("\n========== RESULTS ==========")

    print("Minimax Score:", minimax_score)
    print("Minimax Nodes:", minimax_counter[0])

    print("\nAlpha-Beta Score:", alphabeta_score)
    print("Alpha-Beta Nodes:", alphabeta_counter[0])

    print("\nAlpha-Beta with Move Ordering Score:", ordered_score)
    print("Alpha-Beta with Move Ordering Nodes:", ordered_counter[0])

    # Compare Results

    print("\n========== COMPARISON ==========")

    print(
        "Minimax and Alpha-Beta Agree:",
        minimax_score == alphabeta_score
    )

    print(
        "Minimax and Ordered Alpha-Beta Agree:",
        minimax_score == ordered_score
    )

    reduction = (
        1 - alphabeta_counter[0] / minimax_counter[0]
    ) * 100

    ordered_reduction = (
        1 - ordered_counter[0] / minimax_counter[0]
    ) * 100

    print(
        "\nAlpha-Beta Node Reduction:",
        round(reduction, 2),
        "%"
    )

    print(
        "Alpha-Beta with Move Ordering Node Reduction:",
        round(ordered_reduction, 2),
        "%"
    )

    print("\nAnalysis completed successfully.")


if __name__ == "__main__":
    analyze_initial_state()
