"""Re-fly pilots on flat ground for the video and pack them into footage.zip: uv run python footage.py

For filming only. It needs the trained pilots and their saved flights, and writes nothing but the zip.
"""
import json
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from gymnasium.envs.box2d import lunar_lander
from stable_baselines3 import PPO

import moved_pad
from evaluate import fly

STARTS = range(10000, 10050)

# The moved pad reset, with every ground height set to pad height. It still draws the
# random heights first, so the starts stay the same.
line = "height[self.pad_chunk - 2] = self.helipad_y"
assert moved_pad.source.count(line) == 1
exec(moved_pad.source.replace(line, "height[:] = self.helipad_y"), vars(lunar_lander), moved_pad.code)

# folder, reward, seed, pilot, steps, pad
JOBS = [("v5a_learning", "v5a", 0, "v5a_3m", steps, 0.0) for steps in range(0, 3_000_001, 100_000)]
JOBS += [
    ("early_rewards", "v1", 0, "v1", 1_000_000, 0.0),
    ("early_rewards", "v2", 0, "v2", 1_000_000, 0.0),
    ("early_rewards", "v2", 1, "v2_seed1", 1_000_000, 0.0),
    ("early_rewards", "v2", 2, "v2_seed2", 1_000_000, 0.0),
    ("early_rewards", "v3", 0, "v3", 200_000, 0.0),
    ("early_rewards", "v3", 0, "v3", 1_000_000, 0.0),
    ("early_rewards", "v4a", 0, "v4a", 1_000_000, 0.0),
    ("early_rewards", "v4b", 0, "v4b", 1_000_000, 0.0),
    ("early_rewards", "v1", 0, "v1_3m", 3_000_000, 0.0),
    ("early_rewards", "v2", 0, "v2_3m", 3_000_000, 0.0),
]
JOBS += [("moved_pad", "v5a", 0, "v5a_3m", 3_000_000, pad) for pad in moved_pad.PADS]

# Picked by hand from these flights: title, file, start seed, what happens.
SHOTS = [
    ("1. 0 steps: tips over and hits the ground",
     "v5a_learning/v5a_seed0_0000000.json", 10023,
     "Tips past sideways and hits the ground between the flags after 126 steps.\n"
     "   Only 5 of the 50 untrained flights hit the ground. The other 45 leave the\n"
     "   screen."),
    ("2. v1: dives into the pad",
     "early_rewards/v1_seed0_1000000.json", 10048,
     "Leans in and hits the middle of the pad after 88 steps.\n"
     "   Wilder alternative: start 10035 comes down upside down, but it spends the\n"
     "   first part of the flight above the screen."),
    ("3. v3 at 1,000,000: lined up over the pad when time runs out",
     "early_rewards/v3_seed0_1000000.json", 10044,
     "Ends almost upright, 0.01 from the pad's middle and still clearly in the air\n"
     "   (y = 0.14)."),
    ("4. v4a: climbs off the top of the screen",
     "early_rewards/v4a_seed0_1000000.json", 10033,
     "Dips first, then climbs. It is fully off the top by step 75, so cut there.\n"
     "   The flight goes on out of view until step 280."),
    ("5. v4b: touches down, then hops with its engines on",
     "early_rewards/v4b_seed0_1000000.json", 10010,
     "Both legs are down at step 660. After that it leaves the ground 41 times\n"
     "   before time runs out. The hops are tiny, less than 2 pixels on a 600 x 400\n"
     "   picture, so zoom in and show the engines firing."),
    ("6. v5a_3m: a clean landing in the center",
     "v5a_learning/v5a_seed0_3000000.json", 10041,
     "Lands 0.01 from the pad's middle after 279 steps, with no bounce."),
    ("7. v5a_3m with the pad at -0.8: crosses the screen and lands",
     "moved_pad/v5a_seed0_3000000_pad-0.8.json", 10039,
     "Lands 0.01 from the pad's middle after 287 steps, with no bounce."),
]

CONTENTS = """FOOTAGE: rocket flights on flat ground, for filming only

These flights are data (JSON), not video files. Every pilot was flown again on
ground that is flat at pad height across the whole screen, from the usual 50
starts. The project's real scores come from the normal bumpy ground, so quote
those in the video, not the counts from these files.

BEST FLIGHT FOR EACH SHOT

{shots}

WHAT'S INSIDE (50 files)

v5a_learning/   v5a seed 0 learning to land, every 100,000 steps from 0 to
                3,000,000. 31 files.
early_rewards/  The rewards that failed: v1, v2, v3, v4a and v4b. 10 files.
moved_pad/      v5a seed 0 after 3,000,000 steps, with the pad at 9 positions.
                9 files. Position 0 is the same as the last v5a_learning file.

Names are <reward>_seed<seed>_<steps>.json, plus the pad position in moved_pad/.

FORMAT

reward   the reward the pilot trained with
seed     its training seed
steps    how long it had trained
pad      the middle of the pad, measured like x
flights  50 flights, each with:
  start  the start seed, 10000 to 10049
  end    "landed", "crashed" (hit the ground or left the screen) or "timeout"
  f      one row for every step: [x, y, angle, action]

x        0 is the center of the screen, -1 and 1 are the edges
y        0 is standing on the ground, flights start at about 1.4
angle    radians, 0 is upright, positive leans left
action   0 nothing, 1 left engine, 2 main engine, 3 right engine

Each row is the action taken and where the rocket was right after it.

DRAWING IT

- Play at 50 rows per second. 1,000 steps is 20 seconds.
- On the simulator's 600 x 400 picture, 1 of x is 300 pixels and 1 of y is 200.
  Pixel position from the top left: 300 + 300x across, 282 - 200y down.
- The ground is a flat line at y = -0.095 (301 pixels down).
- The flags stand 0.2 to the left and right of the pad's middle.

DID FLAT GROUND CHANGE ANYTHING?

Barely. {changed} of 2,500 flights ended differently. In the table:
pad = landed on the pad, off = landed off the pad, gnd = hit the ground,
left = left the screen, time = ran out of time, diff = flights that ended
differently from the original.

{gap}  FLAT GROUND              |  ORIGINAL                  |
{gap}  pad  off  gnd left time   |  pad  off  gnd left time   | diff
"""


def file_name(folder, reward, seed, pilot, steps, pad):
    return f"{folder}/{reward}_seed{seed}_{steps:07d}" + (f"_pad{pad:+.1f}" if folder == "moved_pad" else "") + ".json"


def refly(job):
    torch.set_num_threads(1)  # several of these run at once
    _, reward, seed, pilot, steps, pad = job
    env, model = moved_pad.make_env(pad), PPO.load(f"checkpoints/{pilot}/{steps:07d}.zip", device="cpu")
    flights = []
    for start in STARTS:
        flight = fly(env, lambda state: model.predict(state, deterministic=True)[0], start)
        rows = [[round(x + pad, 4), round(y, 4), round(angle, 4), action] for x, y, angle, action in flight["f"]]
        flights.append({"start": start, "end": flight["end"], "f": rows})
    return {"reward": reward, "seed": seed, "steps": steps, "pad": pad, "flights": flights}


def original(job):
    folder, _, _, pilot, steps, pad = job
    path = f"flights/moved_pad/{pilot}/{pad:+.1f}.json" if folder == "moved_pad" else f"flights/{pilot}/{steps:07d}.json"
    return json.loads(Path(path).read_text())


def ending(flight, pad):
    x = flight["f"][-1][0]
    if flight["end"] == "landed":
        return "pad" if abs(x - pad) < 0.2 else "off"
    if flight["end"] == "crashed":
        return "left" if abs(x) >= 1 else "gnd"
    return "time"


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=6) as pool:
        files = {file_name(*job): data for job, data in zip(JOBS, pool.map(refly, JOBS))}

    rows, changed = [], 0
    for job in JOBS:
        name, pad = file_name(*job), job[-1]
        flat = [ending(f, pad) for f in files[name]["flights"]]
        before = [ending(f, pad) for f in original(job)]
        different = sum(a != b for a, b in zip(flat, before, strict=True))
        changed += different
        counts = ["".join(f"{ends.count(e):5}" for e in ("pad", "off", "gnd", "left", "time")) for ends in (flat, before)]
        rows.append(f"{name:46}{counts[0]}   |{counts[1]}   | {different:4}")
    shots = "\n\n".join(
        f"{title}\n   {name}, start {start} (number {start - STARTS[0] + 1} of {len(STARTS)})\n   {note}"
        for title, name, start, note in SHOTS
    )

    with zipfile.ZipFile("footage.zip.new", "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("contents.txt", CONTENTS.format(shots=shots, changed=changed, gap=" " * 46) + "\n".join(rows) + "\n")
        for name, data in files.items():
            archive.writestr(name, json.dumps(data, separators=(",", ":")))
    os.replace("footage.zip.new", "footage.zip")
    print(f"footage.zip: {len(files)} files, {changed} flights ended differently on flat ground")
