# train.py

import yaml
import csv
import os
import argparse
import datetime
import mlflow

from sim.traffic_env import TrafficEnv
from agents.q_learning import QLearningAgent


# --------------------------------------------------
# MLflow Tracking Location
# --------------------------------------------------
mlflow.set_tracking_uri("file:./mlruns")


# --------------------------------------------------
# Argument Parser
# --------------------------------------------------
parser = argparse.ArgumentParser()

parser.add_argument(
    "--config",
    required=True,
    help="Path to YAML config file"
)

args = parser.parse_args()


# --------------------------------------------------
# Load Configuration
# --------------------------------------------------
with open(args.config, "r") as f:

    config = yaml.safe_load(f)


# --------------------------------------------------
# MLflow Experiment
# --------------------------------------------------
mlflow.set_experiment("SmartTrafficRL")


# --------------------------------------------------
# Create Environment
# --------------------------------------------------
env = TrafficEnv()


# --------------------------------------------------
# Create Agent
# --------------------------------------------------
agent = QLearningAgent(
    alpha=config["alpha"],
    gamma=config["gamma"],
    epsilon=config["epsilon"]
)


# --------------------------------------------------
# Store Results
# --------------------------------------------------
results = []


# --------------------------------------------------
# Start MLflow Run
# --------------------------------------------------
with mlflow.start_run(run_name=config["run_id"]):

    # ----------------------------------------------
    # Log Parameters
    # ----------------------------------------------
    mlflow.log_param("alpha", config["alpha"])

    mlflow.log_param("gamma", config["gamma"])

    mlflow.log_param("epsilon", config["epsilon"])

    mlflow.log_param("episodes", config["episodes"])

    mlflow.log_param("steps", config["steps"])


    # ----------------------------------------------
    # Training Loop
    # ----------------------------------------------
    for ep in range(config["episodes"]):

        state = env.reset()

        total_reward = 0

        total_wait = 0


        # ------------------------------------------
        # Episode Steps
        # ------------------------------------------
        for step in range(config["steps"]):

            # Choose action
            action = agent.choose_action(state)

            # Environment step
            next_state, reward = env.step(action)

            # Update Q-table
            agent.update(
                state,
                action,
                reward,
                next_state
            )

            # Update metrics
            total_reward += reward

            total_wait += sum(state[:4])

            # Move to next state
            state = next_state


        # ------------------------------------------
        # Episode Metrics
        # ------------------------------------------
        avg_reward = total_reward / config["steps"]

        avg_wait = total_wait / config["steps"]


        # Store Results
        results.append([
            ep,
            avg_reward,
            avg_wait
        ])


        # ------------------------------------------
        # MLflow Metrics
        # ------------------------------------------
        mlflow.log_metric(
            "avg_reward",
            avg_reward,
            step=ep
        )

        mlflow.log_metric(
            "avg_wait",
            avg_wait,
            step=ep
        )


        # ------------------------------------------
        # Console Output
        # ------------------------------------------
        print(
            f"Episode {ep} | "
            f"Reward = {avg_reward:.2f} | "
            f"Wait = {avg_wait:.2f}"
        )


    # --------------------------------------------------
    # Save Experiment Results
    # --------------------------------------------------
    os.makedirs(
        "experiments",
        exist_ok=True
    )

    result_file = (
        f"experiments/results_{config['run_id']}.csv"
    )

    with open(
        result_file,
        "w",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "episode",
            "avg_reward",
            "avg_wait"
        ])

        writer.writerows(results)


    # --------------------------------------------------
    # Save Model
    # --------------------------------------------------
    os.makedirs(
        "models",
        exist_ok=True
    )

    model_path = (
        f"models/policy_{config['run_id']}.pkl"
    )

    agent.save(model_path)


    # --------------------------------------------------
    # Log Artifacts to MLflow
    # --------------------------------------------------
    mlflow.log_artifact(model_path)

    mlflow.log_artifact(result_file)


    # --------------------------------------------------
    # Run Summary CSV
    # --------------------------------------------------
    summary_file = "experiments/run_summary.csv"

    file_exists = os.path.exists(summary_file)


    # Final Metrics
    final_avg_reward = sum([
        r[1]
        for r in results
    ]) / len(results)

    final_avg_wait = sum([
        r[2]
        for r in results
    ]) / len(results)


    timestamp = datetime.datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )


    with open(
        summary_file,
        "a",
        newline=""
    ) as f:

        writer = csv.writer(f)

        # Write header once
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

        # Write run data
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


    # --------------------------------------------------
    # Final Output
    # --------------------------------------------------
    print("\n✅ Training Complete")

    print("✅ Model Saved")

    print("✅ Results Saved")

    print("✅ MLflow Logged")

    print("✅ Summary Updated")