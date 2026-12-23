"""Checks the reward wrapper and the landing counts: uv run python test_rewards.py"""
import gymnasium as gym
import numpy as np
from gymnasium.envs.box2d.lunar_lander import heuristic

import rewards
from evaluate import count, fly

calls = []


def dummy(prev, state, action, landed, crashed):
    calls.append((prev, state, landed, crashed))
    return {"down": float(prev[1] - state[1]), "end": 5.0 * landed - 5.0 * crashed}


rewards.REWARDS["dummy"] = dummy

# Fly the same actions with and without the wrapper. The hand-written autopilot
# lands some flights, and doing nothing crashes them.
plain, builtin, ours = gym.make("LunarLander-v3"), rewards.make_env("builtin"), rewards.make_env("dummy")
endings = {"landed": 0, "crashed": 0}
for seed in range(20):
    state, _ = plain.reset(seed=seed)
    builtin.reset(seed=seed)
    start, _ = ours.reset(seed=seed)
    calls.clear()
    total, done = 0.0, False
    while not done:
        action = heuristic(plain.unwrapped, state) if seed < 10 else 0
        state, original, terminated, truncated, _ = plain.step(action)
        assert builtin.step(action)[1] == original
        ours_state, reward, _, _, info = ours.step(action)
        assert np.array_equal(ours_state, state)
        assert reward == sum(info["parts"].values())
        total += reward
        done = terminated or truncated
    assert info["landed"] == (terminated and original == 100)
    assert info["crashed"] == (terminated and original == -100)
    endings["landed"] += info["landed"]
    endings["crashed"] += info["crashed"]
    assert np.isclose(sum(info["flight_parts"].values()), total)
    # prev is always the state from the step before
    assert np.array_equal(calls[0][0], start)
    assert all(np.array_equal(b[0], a[1]) for a, b in zip(calls, calls[1:]))
assert endings["landed"] and endings["crashed"], endings
print("wrapper ok:", endings)

# Never landing or crashing is a timeout at 1000 steps, not a crash.
class Hover(gym.Wrapper):
    def step(self, action):
        state, _, _, truncated, info = self.env.step(0)
        self.env.unwrapped.lander.position = (10, 10)
        self.env.unwrapped.lander.linearVelocity = (0, 0)
        return state, 0.0, False, truncated, info

hover = rewards.RewardWrapper(Hover(gym.make("LunarLander-v3")), None)
flight = fly(hover, lambda state: 0, 0)
assert flight["end"] == "timeout" and len(flight["f"]) == 1000

pad = count([{"end": e, "f": [[x, 0, 0, 0]]} for e, x in
             [("landed", -0.1), ("landed", 0.2), ("crashed", 0.0), ("timeout", 0.0)]])
assert pad == {"flights": 4, "landed_on_pad": 1, "landed": 2, "crashed": 1, "timeout": 1}
print("scoring ok")

def at(x, y, angle=0.0):
    return [x, y, 0, 0, angle, 0, 0, 0]

# v1: moving 0.5 closer, moving away, then landing upright and landing tilted.
assert rewards.v1(at(0, 1), at(0, 0.5), 0, False, False) == {"closer": 50, "upright_landing": 0}
assert rewards.v1(at(0, 0.5), at(0, 1), 0, False, False) == {"closer": 0, "upright_landing": 0}
assert rewards.v1(at(0, 0), at(0, 0), 0, True, False) == {"closer": 0, "upright_landing": 1000}
assert rewards.v1(at(0, 0), at(0, 0, 0.3), 0, True, False) == {"closer": 0, "upright_landing": 0}
print("v1 ok")

# v2: the same as v1, plus -1000 once for hitting the ground or leaving the screen.
assert rewards.v2(at(0, 1), at(0, 0.5), 0, False, False) == {"closer": 50, "upright_landing": 0, "crash": 0}
assert rewards.v2(at(0, 0), at(0, 0), 0, True, False) == {"closer": 0, "upright_landing": 1000, "crash": 0}
env = rewards.make_env("v2")
for sideways in (0, 20):
    env.reset(seed=0)
    env.unwrapped.lander.linearVelocity = (sideways, 0)
    done = False
    while not done:
        state, _, done, _, info = env.step(0)
    assert (abs(state[0]) >= 1) == (sideways > 0)
    assert info["parts"]["crash"] == info["flight_parts"]["crash"] == -1000
print("v2 ok")

# v3: the same as v2, plus 100 per unit of speed lost and minus 100 per unit gained.
def moving(vx, vy):
    return [0, 1, vx, vy, 0, 0, 0, 0]

same = {"closer": 0, "upright_landing": 0, "crash": 0}
assert rewards.v3(moving(3, -4), moving(0, -3), 0, False, False) == {**same, "speed": 200}
assert rewards.v3(moving(0, -3), moving(3, -4), 0, False, False) == {**same, "speed": -200}
assert rewards.v3(moving(0, -3), moving(3, 0), 0, False, False) == {**same, "speed": 0}
assert rewards.v3(moving(0, 0), moving(0, 0), 0, False, True) == {**same, "crash": -1000, "speed": 0}
print("v3 ok")

# v4a and v4b: the same as v3 on every kind of frame, apart from their one change.
for landed, crashed in ((False, False), (True, False), (False, True)):
    frame = ([0, 1, 3, -4, 0, 0, 0, 0], [0, 0.5, 0, -3, 0, 0, 0, 0], 0, landed, crashed)
    v3 = rewards.v3(*frame)
    assert rewards.v4a(*frame) == {**v3, "crash": -100 if crashed else 0}
    assert rewards.v4b(*frame) == {**v3, "time": -0.3}
print("v4a and v4b ok")

# v5a and v5b: the same as v3 on every kind of frame, apart from their one change.
near, far = [0, 0.5, 0, -3, 0, 0, 0, 0], [0, 1, 3, -4, 0, 0, 0, 0]
for landed, crashed in ((False, False), (True, False), (False, True)):
    for action, cost in ((0, 0), (1, -0.03), (2, -0.3), (3, -0.03)):
        frame = (far, near, action, landed, crashed)
        assert rewards.v5a(*frame) == {**rewards.v3(*frame), "engines": cost}
    closer, away = (far, near, 0, landed, crashed), (near, far, 0, landed, crashed)
    assert rewards.v5b(*closer) == rewards.v3(*closer) and rewards.v5b(*closer)["closer"] == 50
    assert rewards.v5b(*away) == {**rewards.v3(*away), "closer": -50}
print("v5a and v5b ok")

# v6: the same as v5a, plus 100 per leg that touches down and minus 100 per leg that lifts off.
def legs(left, right):
    return [0, 0, 0, 0, 0, 0, left, right]

for before, after, points in (((0, 0), (1, 0), 100), ((1, 0), (1, 1), 100), ((0, 0), (1, 1), 200), ((1, 1), (1, 1), 0),
                              ((1, 1), (0, 1), -100), ((1, 1), (0, 0), -200), ((1, 0), (0, 1), 0)):
    for action in range(4):
        frame = (legs(*before), legs(*after), action, False, False)
        assert rewards.v6(*frame) == {**rewards.v5a(*frame), "legs": points}
print("v6 ok")
