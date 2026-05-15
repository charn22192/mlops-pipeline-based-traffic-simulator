# app/app.py

import streamlit as st
import numpy as np
import pickle
import matplotlib.pyplot as plt

from sim.traffic_env import TrafficEnv


# --------------------------------------------------
# Streamlit Configuration
# --------------------------------------------------
st.set_page_config(
    page_title="Smart Traffic RL",
    layout="wide"
)

st.title(
    "🚦 Smart Traffic Signal using Reinforcement Learning"
)


# --------------------------------------------------
# Drift Threshold
# --------------------------------------------------
DRIFT_THRESHOLD = 100


# --------------------------------------------------
# Environment
# --------------------------------------------------
env = TrafficEnv()


# --------------------------------------------------
# Load Models
# --------------------------------------------------
with open(
    "models/policy_run_1.pkl",
    "rb"
) as f:

    q1 = pickle.load(f)

with open(
    "models/policy_run_2.pkl",
    "rb"
) as f:

    q2 = pickle.load(f)


# --------------------------------------------------
# Action Selection Function
# --------------------------------------------------
def get_action(state, q_table):

    actions = [0, 1]

    qs = [
        q_table.get((state, a), 0)
        for a in actions
    ]

    return actions[np.argmax(qs)]


# --------------------------------------------------
# Simulation Function
# --------------------------------------------------
def simulate(
    policy="fixed",
    q_table=None
):

    state = env.reset()

    queue = []

    signal_history = []

    for step in range(50):

        # Fixed Timer Policy
        if policy == "fixed":

            action = step % 2

        # RL Policy
        else:

            action = get_action(
                state,
                q_table
            )

        # Environment Step
        state, reward = env.step(action)

        # Store queue length
        queue.append(
            sum(state[:4])
        )

        # Signal History
        if action == 0:

            signal_history.append(
                "NS_GREEN"
            )

        else:

            signal_history.append(
                "EW_GREEN"
            )

    return (
        queue,
        signal_history,
        state
    )


# --------------------------------------------------
# Run Simulation Button
# --------------------------------------------------
if st.button("Run Simulation"):

    # ----------------------------------------------
    # Run Policies
    # ----------------------------------------------
    fixed, _, _ = simulate(
        "fixed"
    )

    rl1, signals, final_state = simulate(
        "rl",
        q1
    )

    rl2, _, _ = simulate(
        "rl",
        q2
    )

    # ----------------------------------------------
    # Performance Metrics
    # ----------------------------------------------
    st.subheader("📊 Performance Metrics")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Fixed Avg Queue",
        f"{np.mean(fixed):.2f}"
    )

    c2.metric(
        "RL V1 Avg Queue",
        f"{np.mean(rl1):.2f}"
    )

    c3.metric(
        "RL V2 Avg Queue",
        f"{np.mean(rl2):.2f}"
    )

    # ----------------------------------------------
    # Signal Status
    # ----------------------------------------------
    st.subheader(
        "🚦 Current Traffic Signal"
    )

    latest_signal = signals[-1]

    if latest_signal == "NS_GREEN":

        col1, col2 = st.columns(2)

        with col1:

            st.success(
                "🟢 North-South GREEN"
            )

        with col2:

            st.error(
                "🔴 East-West RED"
            )

    else:

        col1, col2 = st.columns(2)

        with col1:

            st.error(
                "🔴 North-South RED"
            )

        with col2:

            st.success(
                "🟢 East-West GREEN"
            )

    # ----------------------------------------------
    # Queue Display
    # ----------------------------------------------
    st.subheader(
        "🚗 Current Vehicle Queue"
    )

    q1_col, q2_col, q3_col, q4_col = st.columns(4)

    q1_col.metric(
        "North",
        final_state[0]
    )

    q2_col.metric(
        "South",
        final_state[1]
    )

    q3_col.metric(
        "East",
        final_state[2]
    )

    q4_col.metric(
        "West",
        final_state[3]
    )

    # ----------------------------------------------
    # Monitoring Status
    # ----------------------------------------------
    st.subheader(
        "📡 Monitoring Status"
    )

    current_avg_queue = np.mean(rl2)

    st.write(
        f"Current Average Queue = "
        f"{current_avg_queue:.2f}"
    )

    st.write(
        f"Drift Threshold = "
        f"{DRIFT_THRESHOLD}"
    )

    # Drift Detection
    if current_avg_queue > DRIFT_THRESHOLD:

        st.error(
            "⚠ Traffic Drift Detected"
        )

        st.warning(
            "Automatic retraining may be triggered."
        )

    else:

        st.success(
            "✅ Traffic System Stable"
        )

    # ----------------------------------------------
    # Queue Comparison Graph
    # ----------------------------------------------
    st.subheader(
        "📈 Queue Length Comparison"
    )

    fig, ax = plt.subplots()

    ax.plot(
        fixed,
        label="Fixed Policy"
    )

    ax.plot(
        rl1,
        label="RL Policy V1"
    )

    ax.plot(
        rl2,
        label="RL Policy V2"
    )

    ax.legend()

    ax.set_xlabel(
        "Time Step"
    )

    ax.set_ylabel(
        "Queue Length"
    )

    ax.set_title(
        "Traffic Queue Comparison"
    )

    st.pyplot(fig)

    # ----------------------------------------------
    # Final Summary
    # ----------------------------------------------
    st.subheader(
        "📋 System Summary"
    )

    if np.mean(rl2) < np.mean(fixed):

        st.success(
            "✅ RL system is performing better than fixed timer."
        )

    else:

        st.warning(
            "⚠ RL system needs more training."
        )