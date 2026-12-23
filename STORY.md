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
