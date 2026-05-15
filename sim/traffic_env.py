# sim/traffic_env.py

import numpy as np
import os
import csv
import datetime


class TrafficEnv:

    def __init__(self):

        self.state = None

        self.phase = 0

        # Create logs folder
        os.makedirs("logs", exist_ok=True)

        self.log_file = "logs/traffic_log.csv"

        # Create log file with header
        if not os.path.exists(self.log_file):

            with open(self.log_file, "w", newline="") as f:

                writer = csv.writer(f)

                writer.writerow([
                    "timestamp",
                    "north",
                    "south",
                    "east",
                    "west",
                    "action",
                    "reward",
                    "total_queue"
                ])

    # -----------------------------
    # Reset Environment
    # -----------------------------
    def reset(self):

        self.state = np.random.randint(
            0,
            5,
            size=4
        )

        self.phase = 0

        return self._get_state()

    # -----------------------------
    # Environment Step
    # -----------------------------
    def step(self, action):

        self.phase = action

        # North-South GREEN
        if action == 0:

            self.state[0] = max(
                0,
                self.state[0] - 2
            )

            self.state[1] = max(
                0,
                self.state[1] - 2
            )

        # East-West GREEN
        else:

            self.state[2] = max(
                0,
                self.state[2] - 2
            )

            self.state[3] = max(
                0,
                self.state[3] - 2
            )

        # New vehicles arrive
        self.state += np.random.randint(
            0,
            3,
            size=4
        )

        # Reward
        reward = -sum(self.state)

        # -----------------------------
        # Logging
        # -----------------------------
        with open(self.log_file, "a", newline="") as f:

            writer = csv.writer(f)

            writer.writerow([
                datetime.datetime.now(),
                self.state[0],
                self.state[1],
                self.state[2],
                self.state[3],
                action,
                reward,
                sum(self.state)
            ])

        return self._get_state(), reward

    # -----------------------------
    # State Representation
    # -----------------------------
    def _get_state(self):

        return tuple(self.state) + (self.phase,)