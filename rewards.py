"""Our reward functions, and the wrapper that swaps them in for the simulator's own."""
from math import hypot

import gymnasium as gym


def v1(prev, state, action, landed, crashed):
    before = hypot(prev[0], prev[1])  # distance to the middle of the pad
    now = hypot(state[0], state[1])
    upright = abs(state[4]) < 0.2  # radians, about 11 degrees
    return {
        "closer": 100 * max(0, before - now),
        "upright_landing": 1000 if landed and upright else 0,
    }


def v2(prev, state, action, landed, crashed):
    # crashed covers both hitting the ground and leaving the screen
    return {**v1(prev, state, action, landed, crashed), "crash": -1000 if crashed else 0}


def v3(prev, state, action, landed, crashed):
    before = hypot(prev[2], prev[3])  # speed, from the sideways and vertical parts
    now = hypot(state[2], state[3])
    # positive when it slows down, negative when it speeds up
    return {**v2(prev, state, action, landed, crashed), "speed": 100 * (before - now)}


def v4a(prev, state, action, landed, crashed):
    # less fear: v3, but crashing costs 100 instead of 1000
    return {**v3(prev, state, action, landed, crashed), "crash": -100 if crashed else 0}


def v4b(prev, state, action, landed, crashed):
    # hurry up: v3, but every frame costs 0.3
    return {**v3(prev, state, action, landed, crashed), "time": -0.3}


def v5a(prev, state, action, landed, crashed):
    # engines cost: v3, but firing costs points (2 is the main engine, 1 and 3 the sides)
    engines = {0: 0, 1: -0.03, 2: -0.3, 3: -0.03}[int(action)]
    return {**v3(prev, state, action, landed, crashed), "engines": engines}


def v5b(prev, state, action, landed, crashed):
    # no free retreat: v3, but moving away loses what moving closer earns
    before = hypot(prev[0], prev[1])
    now = hypot(state[0], state[1])
    return {**v3(prev, state, action, landed, crashed), "closer": 100 * (before - now)}


def v6(prev, state, action, landed, crashed):
    # v5a, plus 100 when a leg touches the ground and minus 100 when it lifts off
    legs = (state[6] - prev[6]) + (state[7] - prev[7])
    return {**v5a(prev, state, action, landed, crashed), "legs": 100 * legs}


# name -> reward(prev, state, action, landed, crashed) -> dict of named parts.
# Never edit a reward that has been trained. Add v2, v3 and so on.
# "builtin" passes the simulator's own reward through, only to test the setup.
REWARDS = {
    "builtin": None, "v1": v1, "v2": v2, "v3": v3, "v4a": v4a, "v4b": v4b,
    "v5a": v5a, "v5b": v5b, "v6": v6,
}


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
