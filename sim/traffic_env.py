import numpy as np

class TrafficEnv:
    def __init__(self):
        self.state = None
        self.phase = 0

    def reset(self):
        self.state = np.random.randint(0, 5, size=4)  # N, S, E, W
        self.phase = 0
        return self._get_state()

    def step(self, action):
        self.phase = action

        # Cars move
        if action == 0:  # NS green
            self.state[0] = max(0, self.state[0] - 2)
            self.state[1] = max(0, self.state[1] - 2)
        else:  # EW green
            self.state[2] = max(0, self.state[2] - 2)
            self.state[3] = max(0, self.state[3] - 2)

        # New arrivals
        self.state += np.random.randint(0, 3, size=4)

        reward = -sum(self.state)
        return self._get_state(), reward
         
    def _get_state(self):
        return tuple(self.state) + (self.phase,)