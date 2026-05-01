import matplotlib.pyplot as plt
import csv

episodes = []
reward = []
wait = []

with open("experiments/results_run_1.csv") as f:
    reader = csv.DictReader(f)
    for row in reader:
        episodes.append(int(row["episode"]))
        reward.append(float(row["avg_reward"]))
        wait.append(float(row["avg_wait"]))

plt.plot(episodes, reward, label="Reward")
plt.plot(episodes, wait, label="Waiting Time")

plt.xlabel("Episodes")
plt.title("Training Performance")
plt.legend()

plt.savefig("experiments/performance_plot.png")
plt.show()

episodes = []
reward = []
wait = []

with open("experiments/results_run_2.csv") as f:
    reader = csv.DictReader(f)
    for row in reader:
        episodes.append(int(row["episode"]))
        reward.append(float(row["avg_reward"]))
        wait.append(float(row["avg_wait"]))

plt.plot(episodes, reward, label="Reward")
plt.plot(episodes, wait, label="Waiting Time")

plt.xlabel("Episodes")
plt.title("Training Performance")
plt.legend()

plt.savefig("experiments/performance_plot.png")
plt.show()