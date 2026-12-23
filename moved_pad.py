"""Fly trained pilots at pads they never trained on: uv run python moved_pad.py"""
import csv
import inspect
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import MethodType

import gymnasium as gym
import imageio
import torch
from gymnasium.envs.box2d import lunar_lander
from stable_baselines3 import PPO

from evaluate import SAVED_FLIGHTS, SCORE_SEEDS, count, fly, save_flights
from rewards import RewardWrapper

PADS = [-0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8]
REWARDS = ["v5a", "v5b", "v6", "builtin"]
PILOTS = [f"{reward}_3m{seed}" for reward in REWARDS for seed in ("", "_seed1", "_seed2")]
COLUMNS = ["pilot", "pad", "flights", "landed_on_pad", "landed_off_pad", "hit_ground", "left_screen", "timeout"]


# The simulator fixes the pad at the middle of the screen inside reset(). This is its own
# reset() with only that middle changed, so everything else stays exactly the same.
source = inspect.cleandoc("\n" + inspect.getsource(lunar_lander.LunarLander.reset))
for old, new, times in (("CHUNKS // 2", "self.pad_chunk", 7), ("super().reset(", "gym.Env.reset(self, ", 1)):
    assert source.count(old) == times, "this gymnasium version builds the pad differently"
    source = source.replace(old, new)
code = {}
exec(source, vars(lunar_lander), code)


class MovedPad(gym.ObservationWrapper):
    """Moves the pad, its flat ground and its flags. The pilot sees x measured from the new pad.

    The rocket still starts at the center of the screen, and the screen edges stay where they are.
    """

    def __init__(self, env, pad):
        super().__init__(env)
        self.pad = pad
        env.unwrapped.pad_chunk = 5 + round(pad / 0.2)  # the ground is built in chunks 0.2 wide
        env.unwrapped.reset = MethodType(code["reset"], env.unwrapped)

    def observation(self, state):
        state[0] -= self.pad
        return state


def make_env(pad, **kwargs):
    return RewardWrapper(MovedPad(gym.make("LunarLander-v3", **kwargs), pad), None)


def load(pilot):
    return PPO.load(f"checkpoints/{pilot}/3000000.zip", device="cpu")


def score(pilot, pad):
    torch.set_num_threads(1)  # several of these run at once
    env, model = make_env(pad), load(pilot)
    flights = [fly(env, lambda state: model.predict(state, deterministic=True)[0], s) for s in SCORE_SEEDS]
    total = count(flights)  # x is still measured from the pad here
    for flight in flights:
        flight["f"] = [[x + pad, y, angle, action] for x, y, angle, action in flight["f"]]
    left = sum(f["end"] == "crashed" and abs(f["f"][-1][0]) >= 1 - 1e-6 for f in flights)
    save_flights(Path("flights/moved_pad", pilot, f"{pad:+.1f}.json"), [{"pad": pad, **f} for f in flights[:SAVED_FLIGHTS]])
    return {
        "pilot": pilot, "pad": pad, "flights": total["flights"], "landed_on_pad": total["landed_on_pad"],
        "landed_off_pad": total["landed"] - total["landed_on_pad"],
        "hit_ground": total["crashed"] - left, "left_screen": left, "timeout": total["timeout"],
    }


def film(pilot, pad, seed=10000):
    torch.set_num_threads(1)
    env, model, frames = make_env(pad, render_mode="rgb_array"), load(pilot), []

    def choose(state):
        frames.append(env.render())
        return model.predict(state, deterministic=True)[0]

    flight = fly(env, choose, seed)
    frames.append(env.render())
    path = Path("videos/moved_pad", f"{pilot}_{seed}_pad{pad:+.1f}.mp4")
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(path, frames, fps=env.metadata["render_fps"], macro_block_size=1)
    return f"{path}: {flight['end']} {flight['f'][-1][0]:+.2f} from the pad after {len(flight['f'])} steps"


if __name__ == "__main__":
    jobs = [(pilot, pad) for pilot in PILOTS for pad in PADS]
    with ProcessPoolExecutor(max_workers=6) as pool:
        films = [pool.submit(film, "v5a_3m", pad) for pad in PADS]
        rows = []
        for row in pool.map(score, *zip(*jobs)):
            print(row, flush=True)
            rows.append(row)
        print(*[f.result() for f in films], sep="\n")
    with open("moved_pad.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
