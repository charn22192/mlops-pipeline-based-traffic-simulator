import numpy as np
import pickle
from sim.traffic_env import TrafficEnv

env = TrafficEnv()

# -----------------------------
# Load policies
# -----------------------------
with open("models/policy_run_1.pkl", "rb") as f:
    q_table_1 = pickle.load(f)

with open("models/policy_run_2.pkl", "rb") as f:
    q_table_2 = pickle.load(f)

# -----------------------------
# Action function
# -----------------------------
def get_action(state, q_table):
    actions = [0, 1]
    qs = [q_table.get((state, a), 0) for a in actions]
    return actions[np.argmax(qs)]

# -----------------------------
# Simulation function
# -----------------------------
def run(policy="fixed", q_table=None):
    state = env.reset()
    total_wait = 0

    for step in range(50):
        if policy == "fixed":
            action = step % 2
        else:
            action = get_action(state, q_table)

        state, _ = env.step(action)
        total_wait += sum(state[:4])

    return total_wait / 50

# -----------------------------
# Run evaluations
# -----------------------------
fixed_result = run("fixed")
policy1_result = run("rl", q_table_1)
policy2_result = run("rl", q_table_2)

# -----------------------------
# Print results
# -----------------------------
print("\n=== Final Comparison ===")
print(f"Fixed Timer Avg Wait: {fixed_result:.2f}")
print(f"RL Policy V1 Avg Wait: {policy1_result:.2f}")
print(f"RL Policy V2 Avg Wait: {policy2_result:.2f}")