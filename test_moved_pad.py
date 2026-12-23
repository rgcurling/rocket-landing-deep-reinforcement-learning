"""Checks the moved pad: uv run python test_moved_pad.py"""
import gymnasium as gym
import numpy as np
from gymnasium.envs.box2d.lunar_lander import heuristic

from evaluate import fly
from moved_pad import PADS, make_env

# With the pad at 0, every state is the same as in the untouched simulator, to the last bit.
plain, moved = gym.make("LunarLander-v3"), make_env(0.0)
for seed in range(20):
    a, b = plain.reset(seed=seed)[0], moved.reset(seed=seed)[0]
    done = False
    while not done:
        assert np.array_equal(a, b)
        action = heuristic(plain.unwrapped, a) if seed < 10 else seed % 4
        a, reward, terminated, truncated, _ = plain.step(action)
        b, moved_reward, moved_terminated, _, _ = moved.step(action)
        assert (reward, terminated) == (moved_reward, moved_terminated)
        done = terminated or truncated
print("pad 0 ok")

for pad in PADS:
    env, landed = make_env(pad), 0
    for seed in range(10):
        # Same start as always, but the pilot sees its distance from the new pad.
        start, state = plain.reset(seed=seed)[0], env.reset(seed=seed)[0]
        assert np.isclose(state[0], start[0] - pad) and np.array_equal(state[1:], start[1:])
        sim = env.unwrapped
        assert np.isclose((sim.helipad_x1 + sim.helipad_x2) / 2, 10 + 10 * pad)
        ground = {x: y for piece in sim.sky_polys for x, y in piece[:2]}
        flat = [y for x, y in ground.items() if sim.helipad_x1 <= x <= sim.helipad_x2]
        assert len(ground) == 11 and len(flat) == 3 and np.ptp(flat) < 1e-9
        # The hand-written autopilot aims for x = 0, so it should come down on the moved pad.
        flight = fly(env, lambda s: heuristic(sim, s), seed)
        landed += flight["end"] == "landed" and abs(flight["f"][-1][0]) < 0.2
    print(f"pad {pad:+.1f}: autopilot landed on it {landed} of 10")
    assert landed or abs(pad) > 0.6

# The screen edge stays with the screen: doing nothing but drifting right ends at 1.0 from the center.
env = make_env(0.4)
env.reset(seed=0)
env.unwrapped.lander.linearVelocity = (20, 0)
done = False
while not done:
    state, _, done, _, info = env.step(0)
assert info["crashed"] and 1.0 <= state[0] + 0.4 < 1.1
print("moved pad ok")
