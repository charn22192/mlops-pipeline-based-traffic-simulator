import numpy as np
import pickle

class QLearningAgent:
    def __init__(self, actions=[0, 1], alpha=0.1, gamma=0.9, epsilon=0.1):
        """
        Q-learning Agent

        actions: possible actions (0,1)
        alpha: learning rate
        gamma: discount factor
        epsilon: exploration rate
        """
        self.q_table = {}   # dictionary: (state, action) -> value
        self.actions = actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon

    # -----------------------------
    # Get Q value
    # -----------------------------
    def get_q(self, state, action):
        return self.q_table.get((state, action), 0.0)

    # -----------------------------
    # ε-greedy action selection
    # -----------------------------
    def choose_action(self, state):
        # Exploration
        if np.random.rand() < self.epsilon:
            return np.random.choice(self.actions)

        # Exploitation
        q_values = [self.get_q(state, a) for a in self.actions]
        return self.actions[np.argmax(q_values)]

    # -----------------------------
    # Q-learning update rule
    # -----------------------------
    def update(self, state, action, reward, next_state):
        current_q = self.get_q(state, action)

        # Max Q value for next state
        max_next_q = max([self.get_q(next_state, a) for a in self.actions])

        # Q-learning formula
        new_q = current_q + self.alpha * (
            reward + self.gamma * max_next_q - current_q
        )

        self.q_table[(state, action)] = new_q

    # -----------------------------
    # Save model
    # -----------------------------
    def save(self, file_path):
        with open(file_path, "wb") as f:
            pickle.dump(self.q_table, f)

    # -----------------------------
    # Load model
    # -----------------------------
    def load(self, file_path):
        with open(file_path, "rb") as f:
            self.q_table = pickle.load(f)

    # -----------------------------
    # Get best action (no exploration)
    # -----------------------------
    def get_best_action(self, state):
        q_values = [self.get_q(state, a) for a in self.actions]
        return self.actions[np.argmax(q_values)]