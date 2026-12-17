\# Nim Game - Smart Player A vs Smart Player B



\## Development Challenge Report



\### 1. Objective



The objective of this challenge is to compare two intelligent players in the standard Nim game.



Both players use the Alpha-Beta Pruning algorithm to select their moves. The purpose is to verify the optimal strategy of the game through multiple experiments.



\### 2. Methodology



The experiment was performed using the following settings:



\- Number of games: 200

\- Number of heaps: 3

\- Initial heap sizes: Random integers between 1 and 4

\- Player A: Uses Alpha-Beta Pruning

\- Player B: Uses Alpha-Beta Pruning

\- Game type: Standard Nim



Both players attempt to select the best possible move at each turn.



The initial states were generated randomly using Python's random module with a fixed seed of 42.



\### 3. Experimental Results



The experiment was completed successfully for all 200 games.



| Metric | Result |

|---|---:|

| Total Games | 200 |

| Player A Wins | 175 |

| Player B Wins | 25 |

| Player A Win Rate | 87.5% |

| Player B Win Rate | 12.5% |



\### 4. Nim-Sum Analysis



The Nim-sum is calculated using the bitwise XOR operation:



```python

nim\_sum = p1 ^ p2 ^ p3

