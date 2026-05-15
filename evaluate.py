# evaluate.py

import numpy as np
import pickle

from sim.traffic_env import TrafficEnv


env = TrafficEnv()


# -----------------------------
# Load Policies
# -----------------------------
with open(
    "models/policy_run_1.pkl",
    "rb"
) as f:

    q_table_1 = pickle.load(f)

with open(
    "models/policy_run_2.pkl",
    "rb"
) as f:

    q_table_2 = pickle.load(f)


# -----------------------------
# Action Function
# -----------------------------
def get_action(state, q_table):

    actions = [0, 1]

    qs = [
        q_table.get((state, a), 0)
        for a in actions
    ]

    return actions[np.argmax(qs)]


# -----------------------------
# Evaluation
# -----------------------------
def run(policy="fixed", q_table=None):

    state = env.reset()

    total_wait = 0

    for step in range(50):

        if policy == "fixed":
            action = step % 2

        else:
            action = get_action(
                state,
                q_table
            )

        state, _ = env.step(action)

        total_wait += sum(state[:4])

    return total_wait / 50


# -----------------------------
# Results
# -----------------------------
fixed_result = run("fixed")

policy1_result = run(
    "rl",
    q_table_1
)

policy2_result = run(
    "rl",
    q_table_2
)

print("\n=== Final Comparison ===")

print(
    f"Fixed Avg Wait: "
    f"{fixed_result:.2f}"
)

print(
    f"RL V1 Avg Wait: "
    f"{policy1_result:.2f}"
)

print(
    f"RL V2 Avg Wait: "
    f"{policy2_result:.2f}"
)