
# ==========================================
# Nim Game Animation
# Smart Player A vs Random Player B
# ==========================================

import random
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
# Alpha-Beta Algorithm
# ==========================================

def alpha_beta(state, maximizing_player, alpha, beta):

    if is_terminal(state):
        if maximizing_player:
            return -1
        return 1

    possible_moves = moves(state)

    # Move Ordering: larger moves first
    possible_moves.sort(
        key=lambda item: item[1][1],
        reverse=True
    )

    if maximizing_player:
        best_score = float("-inf")

        for new_state, move in possible_moves:
            score = alpha_beta(
                new_state, False, alpha, beta
            )

            best_score = max(best_score, score)
            alpha = max(alpha, best_score)

            if beta <= alpha:
                break

        return best_score

    else:
        best_score = float("inf")

        for new_state, move in possible_moves:
            score = alpha_beta(
                new_state, True, alpha, beta
            )

            best_score = min(best_score, score)
            beta = min(beta, best_score)

            if beta <= alpha:
                break

        return best_score


# ==========================================
# Smart Player A
# ==========================================

def best_move(state):
    best_score = float("-inf")
    selected_state = None
    selected_move = None

    for new_state, move in moves(state):

        score = alpha_beta(
            new_state,
            False,
            float("-inf"),
            float("inf")
        )

        if score > best_score:
            best_score = score
            selected_state = new_state
            selected_move = move

    return selected_state, selected_move


# ==========================================
# Generate Game History
# ==========================================

def generate_game(initial_state):

    random.seed(42)

    state = initial_state
    current_player = "A"
    history = []

    history.append({
        "state": state,
        "player": None,
        "move": None
    })

    while not is_terminal(state):

        if current_player == "A":

            new_state, selected_move = best_move(state)

        else:

            selected_state, selected_move = random.choice(
                moves(state)
            )

            new_state = selected_state

        history.append({
            "state": new_state,
            "player": current_player,
            "move": selected_move
        })

        state = new_state

        current_player = (
            "B" if current_player == "A" else "A"
        )

    winner = "B" if current_player == "A" else "A"

    return history, winner


# ==========================================
# Initial Game
# ==========================================

initial_state = (3, 4, 5)

game_history, winner = generate_game(initial_state)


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

    ax.bar(
        ["Heap 1", "Heap 2", "Heap 3"],
        state
    )

    ax.set_ylim(0, max(initial_state) + 2)
    ax.set_ylabel("Number of Stones")

    ax.set_title("Nim Game - Smart A vs Random B")

    for index, value in enumerate(state):
        ax.text(
            index,
            value + 0.1,
            str(value),
            ha="center",
            fontsize=12
        )

    if frame == 0:

        message = "Initial Game State"

    elif is_terminal(state):

        message = "Game Over! Winner: Player " + winner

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
print("Winner: Player", winner)
