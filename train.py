import yaml
import csv
import os
import argparse
import datetime

from sim.traffic_env import TrafficEnv
from agents.q_learning import QLearningAgent

# -----------------------------
# Argument parser
# -----------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
args = parser.parse_args()

# -----------------------------
# Load config
# -----------------------------
with open(args.config) as f:
    config = yaml.safe_load(f)

env = TrafficEnv()

agent = QLearningAgent(
    alpha=config["alpha"],
    gamma=config["gamma"],
    epsilon=config["epsilon"]
)

results = []

# -----------------------------
# Training loop
# -----------------------------
for ep in range(config["episodes"]):
    state = env.reset()
    total_reward = 0
    total_wait = 0

    for step in range(config["steps"]):
        action = agent.choose_action(state)
        next_state, reward = env.step(action)

        agent.update(state, action, reward, next_state)

        total_reward += reward
        total_wait += sum(state[:4])

        state = next_state

    avg_reward = total_reward / config["steps"]
    avg_wait = total_wait / config["steps"]

    results.append([ep, avg_reward, avg_wait])

    print(f"Episode {ep}: Reward={avg_reward:.2f}, Wait={avg_wait:.2f}")

# -----------------------------
# Save per-episode results
# -----------------------------
os.makedirs("experiments", exist_ok=True)
file_path = f"experiments/results_{config['run_id']}.csv"

with open(file_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["episode", "avg_reward", "avg_wait"])
    writer.writerows(results)

# -----------------------------
# Save model
# -----------------------------
os.makedirs("models", exist_ok=True)
agent.save(f"models/policy_{config['run_id']}.pkl")

# -----------------------------
# 🔥 NEW: Run-level summary (MLOps requirement)
# -----------------------------
summary_file = "experiments/run_summary.csv"
file_exists = os.path.exists(summary_file)

# Calculate overall metrics
final_avg_reward = sum([r[1] for r in results]) / len(results)
final_avg_wait = sum([r[2] for r in results]) / len(results)

timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

with open(summary_file, "a", newline="") as f:
    writer = csv.writer(f)

    # Write header only once
    if not file_exists:
        writer.writerow([
            "run_id",
            "timestamp",
            "episodes",
            "final_avg_reward",
            "final_avg_wait",
            "epsilon",
            "alpha",
            "gamma"
        ])

    # Write run details
    writer.writerow([
        config["run_id"],
        timestamp,
        config["episodes"],
        round(final_avg_reward, 2),
        round(final_avg_wait, 2),
        config["epsilon"],
        config["alpha"],
        config["gamma"]
    ])

print("\n✅ Experiment saved:", file_path)
print("📊 Summary updated:", summary_file)