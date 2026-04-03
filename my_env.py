import math

class DeliveryEnv:
    def __init__(self):
        self.locations = [(0, 0), (2, 3), (5, 1), (6, 4), (8, 2)]
        self.current = 0
        self.visited = set()

    async def reset(self):
        self.current = 0
        self.visited = {0}
        return type("Obj", (), {
            "observation": type("Obs", (), {"location": self.locations[self.current]}),
            "done": False
        })

    def distance(self, a, b):
        return math.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2)

    async def step(self, action):
        prev = self.current
        self.current = action

        dist = self.distance(self.locations[prev], self.locations[action])

        # Reward calculation (normalized 0–1)
        reward = max(0, 1 - dist / 10)

        # Add traffic penalty (real-world factor)
        if action == 3:
            reward -= 0.2

        reward = max(0, min(1, reward))

        self.visited.add(action)

        done = len(self.visited) == len(self.locations)

        return type("Obj", (), {
            "observation": type("Obs", (), {"location": self.locations[self.current]}),
            "reward": reward,
            "done": done
        })

    async def close(self):
        pass


class DeliveryAction:
    def __init__(self, location_index):
        self.location_index = location_index