"""Our reward functions, and the wrapper that swaps them in for the simulator's own."""
import gymnasium as gym

# name -> reward(prev, state, action, landed, crashed) -> dict of named parts.
# Never edit a reward that has been trained. Add v2, v3 and so on.
# "builtin" passes the simulator's own reward through, only to test the setup.
REWARDS = {"builtin": None}


class RewardWrapper(gym.Wrapper):
    def __init__(self, env, reward):
        super().__init__(env)
        self.reward = reward

    def reset(self, **kwargs):
        self.prev, info = self.env.reset(**kwargs)
        self.totals = {}
        return self.prev, info

    def step(self, action):
        state, original, terminated, truncated, info = self.env.step(action)
        landed = bool(terminated and original == 100)
        crashed = bool(terminated and not landed)
        if self.reward is None:
            parts = {"builtin": original}
        else:
            parts = self.reward(self.prev, state, action, landed, crashed)
        self.prev = state

        for name, value in parts.items():
            self.totals[name] = self.totals.get(name, 0.0) + float(value)
        info.update(parts=parts, landed=landed, crashed=crashed)
        if terminated or truncated:
            info["flight_parts"] = self.totals
        return state, float(sum(parts.values())), terminated, truncated, info


def make_env(name):
    return RewardWrapper(gym.make("LunarLander-v3"), REWARDS[name])
