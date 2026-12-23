"""Trains a dummy reward for 50,000 steps in a throwaway folder and scores it: uv run python test_pipeline.py"""
import csv
import json
import os
import tempfile
from pathlib import Path

import rewards
from evaluate import evaluate
from train import train

rewards.REWARDS["dummy"] = lambda prev, state, action, landed, crashed: {
    "down": float(prev[1] - state[1]),
    "end": 5.0 * landed - 5.0 * crashed,
}

if __name__ == "__main__":
    os.chdir(tempfile.mkdtemp())
    train("dummy", steps=50_000)
    assert sorted(p.name for p in Path("checkpoints/dummy").iterdir()) == ["0000000.zip", "0050000.zip"]
    log = list(csv.DictReader(open("logs/dummy/progress.csv")))
    assert log[-1]["parts/down"] and log[-1]["parts/end"]
    try:
        train("dummy", steps=50_000)
        raise SystemExit("train.py overwrote a trained reward")
    except FileExistsError:
        pass

    row = evaluate("dummy")
    assert evaluate("dummy") == row
    assert row["steps"] == 50_000 and row["flights"] == 100
    assert row["landed"] + row["crashed"] + row["timeout"] == 100
    assert len(list(csv.DictReader(open("results.csv")))) == 1
    for name in ("0000000", "0050000"):
        saved = json.loads(Path(f"flights/dummy/{name}.json").read_text())
        assert len(saved) == 50 and all(set(f) == {"end", "f"} and len(f["f"][0]) == 4 for f in saved)
    print("train and evaluate ok")
