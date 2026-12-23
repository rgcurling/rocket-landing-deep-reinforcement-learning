"""Film one flight of a trained pilot: uv run python film.py <reward name> <seed>"""
import sys
from pathlib import Path

import gymnasium as gym
import imageio
from stable_baselines3 import PPO

from evaluate import fly
from rewards import RewardWrapper

name, seed = sys.argv[1], int(sys.argv[2])
model = PPO.load(sorted(Path("checkpoints", name).glob("*.zip"))[-1], device="cpu")
env = RewardWrapper(gym.make("LunarLander-v3", render_mode="rgb_array"), None)
frames = []


def choose(state):
    frames.append(env.render())
    return model.predict(state, deterministic=True)[0]


flight = fly(env, choose, seed)
frames.append(env.render())
Path("videos").mkdir(exist_ok=True)
path = f"videos/{name}_{seed}.mp4"
imageio.mimsave(path, frames, fps=env.metadata["render_fps"], macro_block_size=1)
print(f"{path}: {flight['end']} at x = {flight['f'][-1][0]:.2f} after {len(flight['f'])} steps")
