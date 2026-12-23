# Story

## Step 1: random actions (2026-12-22)

**Tried:** set up the project and flew 100 flights with random actions, seeds
10000 to 10099. No learning involved.

**Prediction:** none asked for (no training run).

**Result:** 0 landed, 100 crashed, 0 timed out. Flights lasted 57 to 144
steps, mean 91. Film of seed 10000: videos/random.mp4.

**Learned:** the simulator also ends a flight with -100 when the rocket drifts
off the side (|x| >= 1). Under our definition that counts as crashed.

**Bugs:** none.

## Step 2: wrapper, training and scoring (2026-12-22)

**Tried:** built rewards.py (the wrapper), train.py and evaluate.py, then
tested them with a dummy reward for 50,000 steps. The dummy only checks the
plumbing. It is not one of our rewards, and its files were thrown away.

**Prediction:** none asked for (no real training run).

**Result:** all tests pass. Gymnasium's hand-written autopilot landed 10 of 10
test flights and the wrapper marked all of them landed. Doing nothing crashed
10 of 10 and the wrapper marked all of them crashed. Training twice with seed 0
gave identical networks. The random pilot is the first row in results.csv:
0 landed, 100 crashed.

**Learned:** PPO collects 16,384 steps at a time, so a 1,000,000 step run would
really end at 1,015,808. train.py stops it at exactly 1,000,000.

**Bugs:** none.

## Step 3: train on the builtin reward (2026-12-22)

**Prediction (before the run):** "I would guess we land correctly zero times."

**Result:** the final pilot landed 100 of 100 on the pad, 0 crashed, 0 timed
out. The prediction was wrong. Training took 1 minute 19 seconds.

**Check:** it also landed 100 of 100 on the pad on seeds 20000 to 20099, which
are not scoring seeds, flown without our wrapper.

**How it learned (50 flights per checkpoint):**

| Steps | On pad | Landed | Crashed | Timed out |
|---|---|---|---|---|
| 0 | 0 | 0 | 50 | 0 |
| 50,000 | 3 | 17 | 25 | 8 |
| 100,000 | 0 | 0 | 48 | 2 |
| 150,000 | 0 | 0 | 50 | 0 |
| 200,000 | 0 | 0 | 48 | 2 |
| 250,000 | 0 | 1 | 43 | 6 |
| 300,000 | 0 | 0 | 47 | 3 |
| 350,000 | 0 | 5 | 34 | 11 |
| 400,000 | 21 | 30 | 8 | 12 |
| 500,000 | 42 | 44 | 3 | 3 |
| 600,000 | 50 | 50 | 0 | 0 |
| 1,000,000 | 50 | 50 | 0 | 0 |

**Surprise:** it landed 17 of 50 at 50,000 steps, then got worse and landed
almost nothing until 350,000. We have not looked into why.

**Bugs:** none. Scoring was slow (39 seconds), so evaluate.py now scores 4
checkpoints at a time (15 seconds). The results are identical.

Film of seed 10000: videos/builtin_10000.mp4.
