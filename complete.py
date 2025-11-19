"""
AI Game Balancer - Multi-Agent Version
Player Agent + Difficulty Agent
Q-learning + Engagement Predictor
"""

import os
import random
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# ---------------- Config ----------------
N_EPISODES = 1000

ALPHA = 0.35
GAMMA = 0.92

EPS_START = 0.9
EPS_END = 0.05
EPS_DECAY = 0.995

HEALTH_BINS = [0.34, 0.67]
TIME_BINS = [0.33, 0.66]

# Reward for Difficulty Agent (same as before)
DIFF_REWARD_MAP = {
    "engaged": +1.0,
    "bored": -0.7,
    "frustrated": -1.0,
}

# Reward for Player Agent (Option C: engagement-linked)
PLAYER_REWARD_MAP = {
    "engaged": +1.0,
    "bored": -0.3,
    "frustrated": -1.0,
}

# File paths for each agent
DIFF_QTABLE_PATH = "q_table_difficulty.npy"
PLAYER_QTABLE_PATH = "q_table_player.npy"

DIFF_QSUMMARY_PATH = "q_summary_difficulty.txt"
PLAYER_QSUMMARY_PATH = "q_summary_player.txt"

DIFF_QPLOT_DIR = "q_plots_difficulty"
PLAYER_QPLOT_DIR = "q_plots_player"


# ---------------- Engagement Predictor ----------------
class EngagementPredictor:
    def __init__(self, seed=42):
        self.rng = np.random.default_rng(seed)
        self.model = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=200))
        ])
        self._fit_synthetic()

    def _fit_synthetic(self, n=2500):
        X, y = [], []
        for _ in range(n):
            win = self.rng.integers(0, 2)
            health = float(self.rng.random())
            t = float(self.rng.random())

            # Heuristic labeling rules
            if win == 1 and 0.05 <= health <= 0.35 and 0.25 <= t <= 0.8:
                label = "engaged"
            elif win == 1 and ((health > 0.6 and t < 0.5) or t > 0.9):
                label = "bored"
            elif win == 0 and (t < 0.25 or (t > 0.6 and health < 0.15)):
                label = "frustrated"
            else:
                label = self.rng.choice(
                    ["engaged", "bored", "frustrated"],
                    p=[0.5, 0.25, 0.25]
                )

            X.append([win, health, t])
            y.append(label)

        self.model.fit(np.array(X), np.array(y))

    def predict_label(self, win, health_frac, time_frac):
        x = np.array([[win, health_frac, time_frac]])
        return self.model.predict(x)[0]


# ---------------- Generic Q-Learning Agent ----------------
class QAgent:
    def __init__(
        self,
        name,
        n_health_bins=3,
        n_time_bins=3,
        n_actions=6,
        qtable_path="q_table.npy",
        qsummary_path="q_summary.txt",
        qplot_dir="q_plots"
    ):
        self.name = name
        self.n_win = 2
        self.n_health = n_health_bins
        self.n_time = n_time_bins
        self.n_actions = n_actions

        self.eps = EPS_START

        self.qtable_path = qtable_path
        self.qsummary_path = qsummary_path
        self.qplot_dir = qplot_dir

        self.Q = np.zeros(
            (self.n_win, self.n_health, self.n_time, n_actions),
            dtype=np.float32
        )
        self.try_load()

    def try_load(self):
        if os.path.exists(self.qtable_path):
            try:
                self.Q = np.load(self.qtable_path)
                print(f"[{self.name}] Loaded Q-table: shape={self.Q.shape}")
            except Exception as e:
                print(f"[{self.name}] Warning: Failed to load Q-table: {e}")

    def save(self):
        np.save(self.qtable_path, self.Q)
        print(f"[{self.name}] Saved Q-table -> {self.qtable_path}")

    def state_index(self, win, health_frac, time_frac):
        hbin = 0 if health_frac <= HEALTH_BINS[0] else (1 if health_frac <= HEALTH_BINS[1] else 2)
        tbin = 0 if time_frac <= TIME_BINS[0] else (1 if time_frac <= TIME_BINS[1] else 2)
        return int(win), int(hbin), int(tbin)

    def act(self, s):
        # ε-greedy
        if random.random() < self.eps:
            return random.randrange(self.n_actions)
        return int(np.argmax(self.Q[s]))

    def update(self, s, a, r, s_next): 
        (w, h, t) = s
        (wn, hn, tn) = s_next
        q_sa = self.Q[w, h, t, a]
        target = r + GAMMA * np.max(self.Q[wn, hn, tn])
        self.Q[w, h, t, a] = (1 - ALPHA) * q_sa + ALPHA * target

    def decay_eps(self):
        self.eps = max(EPS_END, self.eps * EPS_DECAY)

    def print_summary(self):
        """Prints mean Q-values per action."""
        means = self.Q.reshape(-1, self.n_actions).mean(axis=0)
        print(f"\n=== {self.name} Q-table Summary ===")
        for a, q in enumerate(means):
            print(f"{self.name} | Action {a}: meanQ = {q:+.3f}")
        print("===================================")

        with open(self.qsummary_path, "w") as f:
            f.write("Action | mean Q-value\n")
            for a, q in enumerate(means):
                f.write(f"{a} | {q:+.3f}\n")
        print(f"[{self.name}] Saved summary -> {self.qsummary_path}")

    def plot_heatmaps(self):
        """Visualize Q-values as heatmaps."""
        os.makedirs(self.qplot_dir, exist_ok=True)
        for a in range(self.n_actions):
            plt.imshow(self.Q[..., a].reshape(-1, self.n_time), cmap="viridis")
            plt.title(f"{self.name} - Q-values for Action {a}")
            plt.colorbar(label="Q-value")
            plt.xlabel("Time bin")
            plt.ylabel("Win/Health bins")
            plt.tight_layout()
            plt.savefig(f"{self.qplot_dir}/action_{a}.png")
            plt.close()
        print(f"[{self.name}] Saved heatmaps -> {self.qplot_dir}/action_*.png")


# ---------------- Simulated Game (Environment) ----------------
class SimulatedGame:
    """
    Environment for a single player vs enemy, controlled by:
      - Difficulty Agent: modifies enemy_speed, enemy_health, tactic
      - Player Agent: modifies player behavior (aggressive, defensive, etc.)
    """

    def __init__(self, seed=42):
        self.rng = random.Random(seed)
        self.enemy_speed = 2.8
        self.enemy_health = 110
        self.tactic = "direct"

    def step(self, diff_action, player_action):
        # ----- Difficulty Agent actions (0-5) -----
        # 0: no change
        # 1: increase enemy speed
        # 2: decrease enemy speed
        # 3: increase enemy health
        # 4: decrease enemy health
        # 5: toggle tactic (direct <-> zigzag)
        if diff_action == 1:
            self.enemy_speed = min(self.enemy_speed + 0.3, 6.0)
        elif diff_action == 2:
            self.enemy_speed = max(self.enemy_speed - 0.3, 1.2)
        elif diff_action == 3:
            self.enemy_health = min(self.enemy_health + 10, 220)
        elif diff_action == 4:
            self.enemy_health = max(self.enemy_health - 10, 50)
        elif diff_action == 5:
            self.tactic = "zigzag" if self.tactic == "direct" else "direct"

        # ----- Player Agent actions (0-3) -----
        # 0: aggressive attack (higher win chance, lower health)
        # 1: defensive retreat (lower win chance, higher health)
        # 2: dodge / evasive (moderate win, higher health)
        # 3: balanced
        base_player_skill = 1.0
        health_factor = 1.0
        time_factor = 1.0

        if player_action == 0:  # aggressive
            player_skill = base_player_skill * 1.15
            health_factor = 0.9
            time_factor = 0.85
        elif player_action == 1:  # defensive / retreat
            player_skill = base_player_skill * 0.9
            health_factor = 1.15
            time_factor = 1.1
        elif player_action == 2:  # dodge
            player_skill = base_player_skill * 1.0
            health_factor = 1.2
            time_factor = 1.05
        else:  # balanced
            player_skill = base_player_skill
            health_factor = 1.0
            time_factor = 1.0

        # Enemy "difficulty" factor
        skill_factor = (self.enemy_health / 100.0 + self.enemy_speed / 3.0) / 2.0

        # Win probability based on both difficulty and player action
        win_prob = player_skill / (skill_factor + 0.2)
        win_prob = max(0.1, min(0.9, win_prob))

        win = 1 if self.rng.random() < win_prob else 0

        # Health fraction of player after fight
        base_health = 0.3 + self.rng.random() * 0.7 * (1 - skill_factor / 5.0)
        health_frac = base_health * health_factor
        health_frac = max(0.0, min(1.0, health_frac))

        # Normalized fight duration
        base_time = self.rng.random()
        time_frac = base_time * time_factor
        time_frac = max(0.0, min(1.0, time_frac))

        return win, health_frac, time_frac


# ---------------- Training Loop ----------------
def main():
    predictor = EngagementPredictor()

    # Difficulty Agent (6 actions, same as original)
    diff_agent = QAgent(
        name="DifficultyAgent",
        n_health_bins=3,
        n_time_bins=3,
        n_actions=6,
        qtable_path=DIFF_QTABLE_PATH,
        qsummary_path=DIFF_QSUMMARY_PATH,
        qplot_dir=DIFF_QPLOT_DIR,
    )

    # Player Agent (4 actions: 0..3)
    player_agent = QAgent(
        name="PlayerAgent",
        n_health_bins=3,
        n_time_bins=3,
        n_actions=4,
        qtable_path=PLAYER_QTABLE_PATH,
        qsummary_path=PLAYER_QSUMMARY_PATH,
        qplot_dir=PLAYER_QPLOT_DIR,
    )

    env = SimulatedGame()
    diff_rewards = []
    player_rewards = []

    print("=== Training AI Game Balancer (Multi-Agent, Q-table Mode) ===")

    # s_diff / s_player will be defined after first step
    s_diff = (0, 1, 1)
    s_player = (0, 1, 1)

    for ep in range(1, N_EPISODES + 1):
        # Select actions
        if ep == 1:
            diff_action = random.randint(0, diff_agent.n_actions - 1)
            player_action = random.randint(0, player_agent.n_actions - 1)
        else:
            diff_action = diff_agent.act(s_diff)
            player_action = player_agent.act(s_player)

        # Step environment
        win, health_frac, time_frac = env.step(diff_action, player_action)

        # New state (same obs used for both agents)
        s_diff = diff_agent.state_index(win, health_frac, time_frac)
        s_player = player_agent.state_index(win, health_frac, time_frac)

        # Engagement label
        label = predictor.predict_label(win, health_frac, time_frac)

        # Rewards
        r_diff = DIFF_REWARD_MAP[label]
        r_player = PLAYER_REWARD_MAP[label]

        # One-step episodes -> s_next = s
        s_next_diff = s_diff
        s_next_player = s_player

        # Q-learning updates
        diff_agent.update(s_diff, diff_action, r_diff, s_next_diff)
        player_agent.update(s_player, player_action, r_player, s_next_player)

        # Exploration decay
        diff_agent.decay_eps()
        player_agent.decay_eps()

        # Track rewards
        diff_rewards.append(r_diff)
        player_rewards.append(r_player)

        avg_diff = np.mean(diff_rewards[-20:])
        avg_player = np.mean(player_rewards[-20:])

        print(
            f"Ep {ep:03d} | A_D={diff_action} | A_P={player_action} | "
            f"Win={win} | H={health_frac:.2f} | T={time_frac:.2f} | "
            f"{label.upper():>11} | "
            f"R_D={r_diff:+.2f} | R_P={r_player:+.2f} | "
            f"AvgR_D={avg_diff:+.2f} | AvgR_P={avg_player:+.2f} | "
            f"EpsD={diff_agent.eps:.3f} | EpsP={player_agent.eps:.3f}"
        )

    # Save & summarize both agents
    diff_agent.save()
    diff_agent.print_summary()
    diff_agent.plot_heatmaps()

    player_agent.save()
    player_agent.print_summary()
    player_agent.plot_heatmaps()

    print("\nTraining complete. Multi-agent Q-tables and plots saved.")


if __name__ == "__main__":
    main()
