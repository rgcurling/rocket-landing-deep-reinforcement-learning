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
