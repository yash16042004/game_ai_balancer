# Game AI Balancer

## Overview

**Game AI Balancer** is a reinforcement learning project designed to explore Dynamic Difficulty Adjustment (DDA) in games. The system utilizes **Q-Learning** to train agents and balance the game environment.

It appears to involve two distinct learning components:
1.  **Player Agent**: An agent that learns to play the game (`q_table_player`).
2.  **Difficulty/Game Agent**: An agent or system that adjusts the difficulty parameters (`q_table_difficulty`).

The goal of this project is likely to find an equilibrium where the game remains challenging yet playable, or to analyze the behavior of agents under varying difficulty settings.

## 📂 Repository Structure

The codebase is organized as follows:

- **`complete.py`**: The main Python script containing the game logic, Q-learning algorithm, and training loop. Run this file to start the simulation.
- **`q_table.npy` / `q_table_player.npy` / `q_table_difficulty.npy`**: NumPy binary files storing the trained Q-tables (policies) for the respective agents. These are saved states of what the AI has learned.
- **`q_plots/`**: Directory containing generated plots visualizing the training progress (likely rewards, win rates, or loss over time).
- **`q_plots_player/` & `q_plots_difficulty/`**: Specific plot directories for the player and difficulty agent metrics.
- **`q_summary.txt`**: A text log summarizing the results of the training session.

## 🛠️ Prerequisites

To run this project, you will need **Python 3.x** and the following libraries:

- **NumPy**: For matrix operations and handling `.npy` files.
- **Matplotlib**: For generating the plots in the `q_plots` directories.
