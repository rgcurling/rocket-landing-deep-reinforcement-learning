"""Fly LunarLander-v3 with random actions on the 100 scoring seeds. Films the first flight."""
from collections import Counter
from pathlib import Path

import gymnasium as gym
import imageio

SEEDS = range(10000, 10100)

env = gym.make("LunarLander-v3", render_mode="rgb_array")
counts, steps, frames = Counter(), [], []

for seed in SEEDS:
    env.reset(seed=seed)
    env.action_space.seed(seed)
    n, done = 0, False
    while not done:
        state, reward, terminated, truncated, _ = env.step(env.action_space.sample())
        n += 1
        done = terminated or truncated
        if seed == SEEDS[0]:
            frames.append(env.render())
    if terminated and reward == 100:
        counts["landed"] += 1
        counts["landed on pad"] += abs(state[0]) < 0.2
    else:
        counts["crashed" if terminated else "timeout"] += 1
    steps.append(n)

assert counts["landed"] + counts["crashed"] + counts["timeout"] == len(SEEDS)
for name in ("landed on pad", "landed", "crashed", "timeout"):
    print(f"{name:14} {counts[name]}")
print(f"flight length  min {min(steps)}, mean {sum(steps) / len(steps):.0f}, max {max(steps)} steps")

Path("videos").mkdir(exist_ok=True)
imageio.mimsave("videos/random.mp4", frames, fps=env.metadata["render_fps"], macro_block_size=1)
print(f"videos/random.mp4: seed {SEEDS[0]}, {len(frames)} frames")
