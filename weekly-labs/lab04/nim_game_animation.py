
# ==========================================
# Nim Game Animation
# Minimax + Alpha-Beta + Move Ordering
# ==========================================

import matplotlib.pyplot as plt
import matplotlib.animation as animation


# ==========================================
# Game Functions
# ==========================================

def moves(state):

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

    return all(stones == 0 for stones in state)


# ==========================================
# Alpha-Beta with Move Ordering
# ==========================================

def alpha_beta(state, maximizing_player, alpha, beta):

    if is_terminal(state):

        if maximizing_player:
            return -1, None
        else:
            return 1, None

    possible_moves = moves(state)

    # Move Ordering:
    # Try removing more stones first

    possible_moves.sort(
        key=lambda item: item[1][1],
        reverse=True
    )

    if maximizing_player:

        best_score = float("-inf")
        best_move = None

        for new_state, move in possible_moves:

            score, _ = alpha_beta(
                new_state,
                False,
                alpha,
                beta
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
                beta
            )

            if score < best_score:

                best_score = score
                best_move = move

            beta = min(beta, best_score)

            if beta <= alpha:
                break

        return best_score, best_move


# ==========================================
# Generate Game History
# ==========================================

def generate_game(initial_state):

    state = initial_state

    current_player = True
    history = []

    history.append({
        "state": state,
        "player": 0,
        "move": None
    })

    while not is_terminal(state):

        score, best_move = alpha_beta(
            state,
            current_player,
            float("-inf"),
            float("inf")
        )

        heap_index, stones = best_move

        new_state = list(state)
        new_state[heap_index] -= stones

        state = tuple(new_state)

        player_number = 1 if current_player else 2

        history.append({
            "state": state,
            "player": player_number,
            "move": best_move
        })

        current_player = not current_player

    return history


# ==========================================
# Initial Game
# ==========================================

initial_state = (3, 4, 5)

game_history = generate_game(initial_state)


# ==========================================
# Animation Setup
# ==========================================

fig, ax = plt.subplots(figsize=(9, 5))


def update(frame):

    ax.clear()

    data = game_history[frame]

    state = data["state"]
    player = data["player"]
    move = data["move"]

    # Draw heaps

    ax.bar(
        ["Heap 1", "Heap 2", "Heap 3"],
        state
    )

    ax.set_ylim(0, max(initial_state) + 2)

    ax.set_ylabel("Number of Stones")

    ax.set_title("Nim Game - AI vs AI")

    # Display stone counts

    for index, value in enumerate(state):

        ax.text(
            index,
            value + 0.1,
            str(value),
            ha="center",
            fontsize=12
        )

    # Display current move

    if frame == 0:

        message = "Initial Game State"

    elif is_terminal(state):

        message = "Player {} Wins!".format(3 - player)

    else:

        message = (
            "Player {} removed {} stone(s) from Heap {}"
            .format(player, move[1], move[0] + 1)
        )

    ax.text(
        0.5,
        0.92,
        message,
        transform=ax.transAxes,
        ha="center",
        fontsize=11
    )

    ax.grid(axis="y", alpha=0.3)


# ==========================================
# Run Animation
# ==========================================

game_animation = animation.FuncAnimation(
    fig,
    update,
    frames=len(game_history),
    interval=1000,
    repeat=False
)

plt.tight_layout()

plt.show()


# ==========================================
# Game Summary
# ==========================================

print("\n========== GAME SUMMARY ==========")

print("Initial State:", initial_state)

print("Total Moves:", len(game_history) - 1)

print("Final State:", game_history[-1]["state"])

last_player = game_history[-1]["player"]

winner = 3 - last_player

print("Winner: Player", winner)
