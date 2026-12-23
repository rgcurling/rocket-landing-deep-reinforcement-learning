"""Film one flight of a trained pilot: uv run python film.py <pilot> <flight seed> [checkpoint steps]"""
import sys
from pathlib import Path

import gymnasium as gym
import imageio
from stable_baselines3 import PPO

from evaluate import fly
from rewards import RewardWrapper

name, seed = sys.argv[1], int(sys.argv[2])
if len(sys.argv) == 4:
    checkpoint = Path("checkpoints", name, f"{int(sys.argv[3]):07d}.zip")
    path = f"videos/{name}_{seed}_at_{sys.argv[3]}.mp4"
else:
    checkpoint = sorted(Path("checkpoints", name).glob("*.zip"))[-1]
    path = f"videos/{name}_{seed}.mp4"
model = PPO.load(checkpoint, device="cpu")
env = RewardWrapper(gym.make("LunarLander-v3", render_mode="rgb_array"), None)
frames = []


def choose(state):
    frames.append(env.render())
    return model.predict(state, deterministic=True)[0]


flight = fly(env, choose, seed)
frames.append(env.render())
Path("videos").mkdir(exist_ok=True)
imageio.mimsave(path, frames, fps=env.metadata["render_fps"], macro_block_size=1)
print(f"{path}: {flight['end']} at x = {flight['f'][-1][0]:.2f} after {len(flight['f'])} steps")
