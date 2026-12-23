"""Score a trained pilot and save its flights: uv run python evaluate.py <pilot|random>"""
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from stable_baselines3 import PPO

from rewards import make_env

SCORE_SEEDS = range(10000, 10100)
SAVED_FLIGHTS = 50  # per checkpoint: the first 50 scoring seeds
COLUMNS = ["pilot", "steps", "flights", "landed_on_pad", "landed", "crashed", "timeout"]


def fly(env, choose, seed):
    """One flight. Each frame is an action and where the rocket was after it."""
    state, _ = env.reset(seed=seed)
    env.action_space.seed(seed)  # only matters for the random pilot
    frames, done = [], False
    while not done:
        action = int(choose(state))
        state, _, terminated, truncated, info = env.step(action)
        frames.append([float(state[0]), float(state[1]), float(state[4]), action])
        done = terminated or truncated
    end = "landed" if info["landed"] else "crashed" if info["crashed"] else "timeout"
    return {"end": end, "f": frames}


def count(flights):
    ends = [f["end"] for f in flights]
    return {
        "flights": len(flights),
        "landed_on_pad": sum(f["end"] == "landed" and abs(f["f"][-1][0]) < 0.2 for f in flights),
        "landed": ends.count("landed"),
        "crashed": ends.count("crashed"),
        "timeout": ends.count("timeout"),
    }


def save_flights(path, flights):
    path.parent.mkdir(parents=True, exist_ok=True)
    short = [{"end": f["end"], "f": [[round(v, 4) for v in row] for row in f["f"]]} for f in flights]
    path.write_text(json.dumps(short, separators=(",", ":")))


def save_result(row):
    """One row per pilot and step count. Scoring it again replaces the row."""
    path = Path("results.csv")
    rows = []
    if path.exists():
        with path.open(newline="") as file:
            rows = [r for r in csv.DictReader(file) if (r["pilot"], int(r["steps"])) != (row["pilot"], row["steps"])]
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, COLUMNS)
        writer.writeheader()
        writer.writerows(rows + [row])


def score_checkpoint(name, path, seeds):
    torch.set_num_threads(1)  # several of these run at once
    env = make_env("builtin")  # the reward is ignored here, only the endings count
    model = PPO.load(path, device="cpu")
    flights = [fly(env, lambda state: model.predict(state, deterministic=True)[0], s) for s in seeds]
    save_flights(Path("flights", name, f"{path.stem}.json"), flights[:SAVED_FLIGHTS])
    return {"pilot": name, "steps": int(path.stem), **count(flights)}


def evaluate(name):
    if name == "random":
        env = make_env("builtin")
        row = count([fly(env, lambda state: env.action_space.sample(), s) for s in SCORE_SEEDS])
        row = {"pilot": name, "steps": 0, **row}
    else:
        checkpoints = sorted(Path("checkpoints", name).glob("*.zip"))
        if not checkpoints:
            sys.exit(f"no checkpoints for {name}, train it first")
        # Score the last checkpoint, and 1,000,000 steps on the way there in a long run.
        scored = {checkpoints[-1].stem, "1000000"}
        seeds = [SCORE_SEEDS if c.stem in scored else SCORE_SEEDS[:SAVED_FLIGHTS] for c in checkpoints]
        with ProcessPoolExecutor(max_workers=4) as pool:
            for row in pool.map(score_checkpoint, [name] * len(checkpoints), checkpoints, seeds):
                print(row, flush=True)
                if row["flights"] == len(SCORE_SEEDS):
                    save_result(row)
        return row
    save_result(row)
    return row


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: uv run python evaluate.py <pilot|random>")
    print("scored:", evaluate(sys.argv[1]))
