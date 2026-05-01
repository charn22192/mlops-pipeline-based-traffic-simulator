import streamlit as st
import numpy as np
import pickle
import matplotlib.pyplot as plt
from sim.traffic_env import TrafficEnv

st.title("🚦 Smart Traffic Signal using RL")

env = TrafficEnv()

# Load policies
with open("models/policy_run_1.pkl", "rb") as f:
    q1 = pickle.load(f)

with open("models/policy_run_2.pkl", "rb") as f:
    q2 = pickle.load(f)

def get_action(state, q_table):
    actions = [0, 1]
    qs = [q_table.get((state, a), 0) for a in actions]
    return actions[np.argmax(qs)]

def simulate(policy="fixed", q_table=None):
    state = env.reset()
    queue = []

    for step in range(50):
        if policy == "fixed":
            action = step % 2
        else:
            action = get_action(state, q_table)

        state, _ = env.step(action)
        queue.append(sum(state[:4]))

    return queue

if st.button("Run Simulation"):

    fixed = simulate("fixed")
    rl1 = simulate("rl", q1)
    rl2 = simulate("rl", q2)

    st.subheader("📊 Results")

    st.write(f"Fixed Avg Queue: {np.mean(fixed):.2f}")
    st.write(f"RL V1 Avg Queue: {np.mean(rl1):.2f}")
    st.write(f"RL V2 Avg Queue: {np.mean(rl2):.2f}")

    fig, ax = plt.subplots()
    ax.plot(fixed, label="Fixed")
    ax.plot(rl1, label="RL V1")
    ax.plot(rl2, label="RL V2")
    ax.legend()
    ax.set_title("Queue Length Comparison")

    st.pyplot(fig)