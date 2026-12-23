# Story

## Ideas

- **Moved pad test (final test), built on 2026-12-23:** move the landing pad left or right, with x
  measured from the new pad, and fly the trained pilots without retraining to
  see how far they can adapt.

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

### The dip: numbers before explanations (2026-12-22)

**Asked for (exact words):** "Then train builtin on seeds 1 and 2 to see if the
dip happens again. Don't explain it until we have the numbers."

**Prediction:** none recorded. Claude did not ask for one before these two runs.

**Seed 0, 50 flights per checkpoint.** "Off the side" is the part of crashed
where the rocket left the area (|x| >= 1) instead of hitting the ground.

| Steps | Landed | Crashed | Off the side | Timed out | Mean flight length |
|---|---|---|---|---|---|
| 50,000 | 17 | 25 | 3 | 8 | 495 |
| 100,000 | 0 | 48 | 47 | 2 | 385 |
| 150,000 | 0 | 50 | 50 | 0 | 347 |
| 200,000 | 0 | 48 | 48 | 2 | 403 |
| 250,000 | 1 | 43 | 42 | 6 | 514 |
| 300,000 | 0 | 47 | 45 | 3 | 488 |
| 350,000 | 5 | 34 | 28 | 11 | 644 |
| 400,000 | 30 | 8 | 0 | 12 | 653 |

**Landed out of 50, by training seed:**

| Steps | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| 50,000 | 17 | 0 | 11 |
| 100,000 | 0 | 9 | 0 |
| 150,000 | 0 | 3 | 0 |
| 200,000 | 0 | 0 | 0 |
| 250,000 | 1 | 4 | 0 |
| 300,000 | 0 | 5 | 0 |
| 350,000 | 5 | 12 | 1 |
| 400,000 | 30 | 31 | 18 |

**Final scores (100 flights, all landings on the pad):** seed 0 landed 100,
seed 1 landed 93 with 7 timeouts, seed 2 landed 100. No crashes.

**Result:** the dip happened on all three seeds. Not explained yet.

Films from the same start (seed 10000): videos/builtin_10000_at_50000.mp4,
videos/builtin_10000_at_200000.mp4, videos/builtin_10000_at_600000.mp4.

## Steps 4 and 5: our reward v1 (2026-12-22)

**The reward (exact words):** "Earn: every frame the rocket moves closer to the
pad, medium. The closer it moves on that frame, the more it earns. Earn:
landing in an upright position, huge, once when it lands. Lose: nothing."

**Details agreed before training:** medium is 100 per unit of distance closed,
huge is 1000, upright is a tilt under 0.2 radians (about 11 degrees), and the
landing counts anywhere, not only on the pad. Exact words: "Yes, anywhere. Keep
it exactly as I said it."

v1 was committed before training and is not changed afterward.

**Prediction (exact words):** "45, because I think it will usually go for the
big landing reward". Out of 100, on the pad. Given after training finished but
before anyone had looked at any results.

**Flight shown before the scores:** seed 10000, videos/v1_10000.mp4. Crashed in
the middle of the pad after 70 steps.

**Reaction (exact words):** "It looks like the rocket is almsot crash landing
onto the spot aggregisvely"

**Result:** v1 failed. The prediction was 45 on the pad.

| Pilot | On pad | Landed | Crashed | Timed out |
|---|---|---|---|---|
| v1, seed 0 | 5 | 5 | 95 | 0 |
| v1, seed 1 | 1 | 1 | 98 | 1 |
| v1, seed 2 | 1 | 1 | 99 | 0 |

**What the numbers show:**
- The first 50 scoring flights of each pilot all ended within the pad's width.
- The training logs show no landings on any seed, so in the logged flights the
  1000 point landing reward was never paid. The few landings above happened in
  scoring, where the pilot always picks its favourite action.
- Points for moving closer averaged about 139 per flight for v1. The builtin
  pilot's flights would have earned about 138 for the same part.

v1 is unchanged since the commit before training.

**Why v1 failed (exact words):** "nothing in v1 tells it to slow down, and it
never found the 1000 because it always crashed first."

## Reward v2 (2026-12-22)

**The reward (exact words):** "Same as v1 with one change: Earn: every frame it
moves closer to the pad, 100 per unit of distance. Earn: landing upright, 1000,
once. NEW. Lose: crashing, 1000, once. Hitting the ground and leaving the
screen both count."

v2 was committed before training and is not changed afterward.

**Prediction (exact words):** "lets say 45 now because thye cna actually be
encouraged to slow down". Out of 100, on the pad. Given after training finished
but before anyone had looked at any results.

**Flight shown before the scores:** seed 10000, videos/v2_10000.mp4. Crashed
right of the pad (x = 0.73) after 102 steps.

**Reaction (exact words):** "It veered off and crashed towards the right."

**Result:** v2 failed. The prediction was 45 on the pad. 100 flights each:

| Pilot | On pad | Landed off pad | Hit ground | Left screen | Timed out | Mean length |
|---|---|---|---|---|---|---|
| v2, seed 0 | 0 | 1 | 97 | 2 | 0 | 138 |
| v2, seed 1 | 0 | 0 | 0 | 0 | 100 | 1000 |
| v2, seed 2 | 0 | 0 | 13 | 87 | 0 | 347 |

**What the numbers show:**
- The training logs show one landing in total: seed 0, in the batch ending at
  737,280 steps, 1 flight of about 150 in that batch. It was upright, so the
  1000 was paid once. Seeds 1 and 2 show none.
- At the 50,000 to 200,000 step checkpoints, every flight on every seed left
  the screen.
- Seed 1 timed out in 0 of 50 flights up to 800,000 steps and in 50 of 50 at
  950,000 and 1,000,000.

v2 is unchanged since the commit before training. Not explained yet.

**Why v2 failed (exact words):** "seed 1 stays up to avoid losing 1000, because
it never learned that landing pays."

**Guess, not a finding (exact words):** "My guess for the early flights is that
leaving the screen delays the punishment."

## Reward v3 (2026-12-22)

**The reward (exact words):** "Same as v2 with one change: NEW. Speed: every
frame it slows down, earn 100 per unit of speed lost. Every frame it speeds up,
lose 100 per unit of speed gained."

**Detail:** speed combines the sideways and vertical speeds the simulator
reports.

v3 was committed before training and is not changed afterward.

**Prediction (exact words):** "I think 10, because I have over guesed on my
others and want to realatistc." Out of 100, on the pad. Given after training
finished but before anyone had looked at any results.

**Flight shown before the scores:** seed 10000, videos/v3_10000.mp4. Timed out
at 1000 steps, in the air just above the middle of the pad.

**Reaction (exact words):** "wow I noticed the rocket seems to be a lot closer
and lined up with the target but is hesitant to land"

**Result:** the prediction was 10 on the pad. Seed 0 landed 14, the most of any
of our rewards so far. Seeds 1 and 2 landed 0. 100 flights each:

| Pilot | On pad | Landed off pad | Hit ground | Left screen | Timed out | Mean length |
|---|---|---|---|---|---|---|
| v3, seed 0 | 14 | 0 | 0 | 0 | 86 | 994 |
| v3, seed 1 | 0 | 0 | 0 | 0 | 100 | 1000 |
| v3, seed 2 | 0 | 0 | 0 | 0 | 100 | 1000 |

**Flights that timed out** (height 0 is the pad, flights start at about 1.4,
"sinking" means lower than 100 steps earlier):

| Pilot | Timed out | Mean final height | Range | Sinking | Mean drop in last 100 steps |
|---|---|---|---|---|---|
| Seed 0 | 86 | 0.07 | 0.00 to 0.20 | 86 | 0.091 |
| Seed 1 | 100 | 1.17 | 1.12 to 1.21 | 76 | 0.007 |
| Seed 2 | 100 | 0.74 | 0.68 to 0.79 | 47 | -0.004 (a small rise) |

8 of seed 0's 86 timeouts had both legs on the ground when time ran out.

**Landings during training:** seed 0 landed 1 of 4,208 flights, seed 1 landed 0
of 4,178, seed 2 landed 2 of 4,240. All three were off the pad and tilted 14 to
21 degrees, so none counted as upright and the 1000 was never paid. Counted by
replaying the training runs, which ended in identical networks.

**Crashes:** no v3 pilot crashed in its 100 scored flights. From 50,000 to
450,000 steps, every checkpoint flight on every seed crashed, and nearly all of
them left the screen.

v3 is unchanged since the commit before training. Not explained yet.

**Why v3 rarely landed (exact words):** "nothing tells it to hurry, and touching
down pays almost nothing while risking 1000. It has never been paid for
landing."

## Rewards v4a and v4b (2026-12-22)

**The rewards (exact words):** "Make two rewards. Each is v3 with ONE change:
v4a, less fear: crashing costs 100 instead of 1000. v4b, hurry up: lose 0.3
every frame."

**Help:** Ryan had help choosing these two changes. Exact words: "Log that I
had help choosing these."

Both were committed before training and are not changed afterward.

**Predictions (exact words):** v4a: "0, I think thye might rush it." v4b: "Same
as above". Out of 100, on the pad. Given after training finished but before
anyone had looked at any results.

**Flights shown before the scores:** seed 10000 for both. videos/v4a_10000.mp4
flew up and out of the area after 146 steps. videos/v4b_10000.mp4 touched down
on the pad at step 794, kept firing its engines and timed out.

**Reactions (exact words):** v4a: "hahah version a flew away". v4b: "version b
was never told to stop but the landing was there".

**Result:** the prediction was 0 on the pad for both. That was right for five of
the six pilots. v4b seed 0 landed 2. 100 flights each:

| Pilot | On pad | Landed off pad | Hit ground | Left screen | Timed out | Mean length |
|---|---|---|---|---|---|---|
| v4a, seed 0 | 0 | 0 | 11 | 81 | 8 | 396 |
| v4a, seed 1 | 0 | 0 | 1 | 93 | 6 | 498 |
| v4a, seed 2 | 0 | 0 | 0 | 31 | 69 | 749 |
| v4b, seed 0 | 2 | 0 | 0 | 0 | 98 | 997 |
| v4b, seed 1 | 0 | 0 | 0 | 0 | 100 | 1000 |
| v4b, seed 2 | 0 | 0 | 0 | 0 | 100 | 1000 |

**Timed out with both legs on the ground** (a separate count, landings are still
counted the same way):

- v4b seed 0: 48 of 98 on the final step, all 48 inside the pad. Their unbroken
  contact at the end was 1 to 11 steps, median 2. Their first two-leg touchdown
  was 25 to 300 steps before the end, median 156.
- Another 48 of v4b seed 0's timeouts had both legs down earlier but not on the
  final step. All 48 ended inside the pad.
- The other five pilots: 0, and none of their timed out flights ever had both
  legs down.

**Paid landings during training:** 0 for all six pilots. v4b seed 0 landed once,
not upright. Counted by replaying the training runs, which ended in identical
networks.

Both rewards are unchanged since the commit before training. Not explained yet.

### Is any pilot collecting points by moving back and forth? (2026-12-22)

No new training. Average "closer" points per flight against how much closer the
rocket really ended up (100 per unit, 100 scoring flights each):

| Pilot | Paid | Real progress | Extra |
|---|---|---|---|
| v3, seed 0 | 135.0 | 133.3 | 1.7 |
| v3, seed 1 | 37.8 | 23.0 | 14.8 |
| v3, seed 2 | 84.1 | 66.7 | 17.4 |
| v4b, seed 0 | 141.6 | 137.8 | 3.8 |
| v4b, seed 1 | 6.2 | -109.2 | 115.3 |
| v4b, seed 2 | 7.2 | -133.9 | 141.1 |
| builtin, seed 0 | 138.9 | 137.1 | 1.8 |

v4b seeds 1 and 2 ended farther from the pad than they started and were paid
only 6 to 7 points. Their extra is from moving away for free, not from going
back and forth. v3 seed 2 was paid about 10 points after step 500 with no real
progress.

## Rewards v5a and v5b (2026-12-22)

**The rewards (exact words):** "Each is v3 with ONE change: v5a, engines cost:
lose 0.3 per frame for the main engine and 0.03 for a side engine. v5b, no free
retreat: moving away from the pad loses the same points that moving closer
earns."

**Help:** Ryan had help with these. Exact words: "Log that I had help."

Both were committed before training and are not changed afterward.

**Predictions (exact words):** "Version B last time was pretty good it just
needed to stop so I am going to go bold and say 65. Verison A I am not hopeful
so I will say 5." Logged as v5b 65 and v5a 5, out of 100 on the pad. Given after
training finished but before anyone had looked at any results.

**Flights shown before the scores:** seed 10000 for both, seed 0 pilots.
videos/v5a_10000.mp4 hovered near the top of the screen and timed out.
videos/v5b_10000.mp4 climbed off the top of the screen and timed out.

**Reaction (exact words):** "those were not promising at all I would say"

**Result:** predictions were 5 on the pad for v5a and 65 for v5b. v5a landed 0,
16 and 0, an average of 5.3. v5b landed 0, 0 and 1. 100 flights each:

| Pilot | On pad | Landed off pad | Hit ground | Left screen | Timed out | Mean length |
|---|---|---|---|---|---|---|
| v5a, seed 0 | 0 | 0 | 0 | 0 | 100 | 1000 |
| v5a, seed 1 | 16 | 6 | 10 | 0 | 68 | 933 |
| v5a, seed 2 | 0 | 0 | 0 | 0 | 100 | 1000 |
| v5b, seed 0 | 0 | 0 | 0 | 0 | 100 | 1000 |
| v5b, seed 1 | 0 | 1 | 0 | 0 | 99 | 999 |
| v5b, seed 2 | 1 | 0 | 0 | 0 | 99 | 1000 |

**What the numbers show:**
- v5a seed 1 has the most pad landings of any of our pilots (16, v3 seed 0 had
  14). 17 of its 22 landings were upright.
- 25 of v5a seed 1's 68 timeouts had both legs down on the final step, all
  inside the pad, with 1 to 239 steps of unbroken contact, median 17. No other
  v5 pilot had any.
- Median final height of the timed out flights that never had both legs down:
  v5a 1.23, 0.11 and 3.33, v5b 2.37, 0.18 and 0.20 (seeds 0, 1 and 2).

**Paid landings during training:** 0 for all six pilots. There were 5 landings
(v5a 1, 1, 1 and v5b 0, 2, 0), none upright. Counted by replaying the training
runs, which ended in identical networks.

Both rewards are unchanged since the commit before training. Not explained yet.

## Reward v6, and longer training (2026-12-22)

**Asked:** what could the rocket earn between hovering over the pad and being
fully landed? **Answer (exact words):** "Legs touching the ground. Don't show me
the builtin reward yet."

**The reward (exact words):** "v6 is v5a with ONE change: earn 100 when a leg
touches the ground, lose 100 when that leg lifts off again."

**Help:** Ryan had help with this one. Exact words: "Log that I had help."

**Longer runs:** v6 and v5a, seeds 0, 1 and 2, 3,000,000 steps instead of
1,000,000, with a checkpoint every 100,000 steps. All other settings are the
same. Both are scored at 1,000,000 and at 3,000,000. The long runs are saved as
v5a_3m and v6_3m, so the original v5a runs are kept.

v6 was committed before training and is not changed afterward.

**Prediction:** none given. Exact words: "I am not sure I kinda jsut want to
test these out and see". Said before anyone had looked at any results.

**Match with the original runs:** the long v5a runs are identical to the
original v5a runs at every 100,000 steps up to 1,000,000, on all three seeds.

**Flights shown before the scores:** seed 10000 for both, seed 0 pilots at
3,000,000 steps. videos/v5a_3m_10000.mp4 landed upright on the pad after 270
steps. videos/v6_3m_10000.mp4 landed upright on the pad after 260 steps.

**Reaction (exact words):** "These look much better !"

**Result:** 100 flights each.

| Pilot | On pad at 1,000,000 | On pad at 3,000,000 | Landed off pad | Hit ground | Left screen | Timed out | Mean length |
|---|---|---|---|---|---|---|---|
| v5a, seed 0 | 0 | 96 | 0 | 3 | 0 | 1 | 304 |
| v5a, seed 1 | 16 | 99 | 0 | 1 | 0 | 0 | 353 |
| v5a, seed 2 | 0 | 97 | 1 | 1 | 0 | 1 | 308 |
| v6, seed 0 | 0 | 99 | 0 | 1 | 0 | 0 | 290 |
| v6, seed 1 | 0 | 100 | 0 | 0 | 0 | 0 | 356 |
| v6, seed 2 | 0 | 77 | 0 | 3 | 0 | 20 | 467 |

Columns after "On pad at 3,000,000" are also at 3,000,000. The average on the pad
at 3,000,000 is 97.3 for v5a and 92.0 for v6.

**Check on 100 fresh seeds (20000 to 20099), without our wrapper, on the pad:**
v5a 96, 100, 100. v6 100, 100, 78.

**v6 seed 2's 20 timeouts:** all ended inside the pad, 15 with both legs down
for 753 to 805 unbroken steps. In the saved ones, the pilot kept firing side
engines on the ground, so the simulator never counted a landing.

**Surprise:** four of the six pilots almost never landed in the training logs,
even at the end (v5a seeds 0 and 1, v6 seeds 1 and 2). v6 seed 1 has no paid
landing in its logs, yet scored 100 of 100. In training the pilot picks actions
partly at random, and in scoring it always picks its favourite. Flown the
training way for 40 flights each, those four mostly timed out sitting on the
ground with both legs down, firing an engine on 53 to 63 percent of the frames
there. v5a seed 2 and v6 seed 0 do land in training by the end (89 and 100
percent of the last logged batch).

Both rewards are unchanged since the commit before training.

## Every reward at 3,000,000 steps (2026-12-22)

**Asked for (exact words):** "Stop asking me for predictions from now on". "Train
v1, v2, v3, v4a, v4b, v5b and builtin for 3,000,000 steps on seeds 0, 1 and 2,
with everything else the same."

**Prediction:** none, by request. The rewards are unchanged from their first runs.

**Result: landed on the pad out of 100, every reward at both step counts:**

| Reward | Steps | Seed 0 | Seed 1 | Seed 2 | Average |
|---|---|---|---|---|---|
| v1 | 1,000,000 | 5 | 1 | 1 | 2.3 |
| v1 | 3,000,000 | 0 | 0 | 0 | 0.0 |
| v2 | 1,000,000 | 0 | 0 | 0 | 0.0 |
| v2 | 3,000,000 | 0 | 0 | 0 | 0.0 |
| v3 | 1,000,000 | 14 | 0 | 0 | 4.7 |
| v3 | 3,000,000 | 96 | 61 | 0 | 52.3 |
| v4a | 1,000,000 | 0 | 0 | 0 | 0.0 |
| v4a | 3,000,000 | 0 | 0 | 0 | 0.0 |
| v4b | 1,000,000 | 2 | 0 | 0 | 0.7 |
| v4b | 3,000,000 | 18 | 0 | 99 | 39.0 |
| v5a | 1,000,000 | 0 | 16 | 0 | 5.3 |
| v5a | 3,000,000 | 96 | 99 | 97 | 97.3 |
| v5b | 1,000,000 | 0 | 0 | 1 | 0.3 |
| v5b | 3,000,000 | 100 | 100 | 99 | 99.7 |
| v6 | 1,000,000 | 0 | 0 | 0 | 0.0 |
| v6 | 3,000,000 | 99 | 100 | 77 | 92.0 |
| builtin | 1,000,000 | 100 | 93 | 100 | 97.7 |
| builtin | 3,000,000 | 98 | 95 | 98 | 97.0 |

**Match with the original runs:** all 21 new runs are identical to the originals
at every 100,000 steps up to 1,000,000, and the scores there are the same.

**Surprise:** v5b averaged 0.3 at 1,000,000 steps, against a prediction of 65,
and 99.7 at 3,000,000, the highest average of any reward.

**Films:** seed 0 pilots at 3,000,000 steps from the usual start (seed 10000),
videos/<reward>_3m_10000.mp4. v3, v5a, v5b, v6 and builtin landed. v1 hit the
ground, v2 and v4a left the area, v4b timed out.

## Moved pad test (2026-12-23)

**Tried:** moved the pad, its flat ground and its flags to nine positions and
flew v5a, v5b, v6 and builtin (3,000,000 steps, seeds 0, 1 and 2) without
retraining. 100 flights each on the usual starts. The pilot sees x measured from
the new pad. The rocket still starts at the center of the screen and the screen
edges do not move.

**Check:** at position 0 all 12 pilots got the same scores as before, and their
50 saved flights are identical to the earlier ones.

**Result:** landed on the pad out of 100. The last four columns add up all three
seeds, so they are out of 300.

**v5a**

| Pad | Seed 0 | Seed 1 | Seed 2 | Average | Landed off pad | Hit ground | Left screen | Timed out |
|---|---|---|---|---|---|---|---|---|
| -0.8 | 61 | 89 | 41 | 63.7 | 8 | 66 | 26 | 9 |
| -0.6 | 77 | 94 | 51 | 74.0 | 9 | 50 | 8 | 11 |
| -0.4 | 79 | 96 | 72 | 82.3 | 7 | 34 | 1 | 11 |
| -0.2 | 92 | 100 | 79 | 90.3 | 8 | 12 | 0 | 9 |
| 0 | 96 | 99 | 97 | 97.3 | 1 | 5 | 0 | 2 |
| +0.2 | 95 | 100 | 98 | 97.7 | 0 | 1 | 0 | 6 |
| +0.4 | 92 | 100 | 98 | 96.7 | 1 | 6 | 0 | 3 |
| +0.6 | 91 | 98 | 94 | 94.3 | 1 | 14 | 1 | 1 |
| +0.8 | 60 | 93 | 92 | 81.7 | 0 | 40 | 14 | 1 |

Average over the eight moved positions: 85.1. Left side 77.6, right side 92.6.

**v5b**

| Pad | Seed 0 | Seed 1 | Seed 2 | Average | Landed off pad | Hit ground | Left screen | Timed out |
|---|---|---|---|---|---|---|---|---|
| -0.8 | 71 | 66 | 77 | 71.3 | 4 | 53 | 21 | 8 |
| -0.6 | 84 | 84 | 84 | 84.0 | 0 | 28 | 15 | 5 |
| -0.4 | 88 | 92 | 88 | 89.3 | 1 | 20 | 7 | 4 |
| -0.2 | 90 | 99 | 94 | 94.3 | 0 | 10 | 1 | 6 |
| 0 | 100 | 100 | 99 | 99.7 | 0 | 0 | 0 | 1 |
| +0.2 | 99 | 98 | 98 | 98.3 | 2 | 2 | 0 | 1 |
| +0.4 | 96 | 95 | 92 | 94.3 | 1 | 10 | 1 | 5 |
| +0.6 | 91 | 88 | 87 | 88.7 | 0 | 19 | 8 | 7 |
| +0.8 | 82 | 85 | 69 | 78.7 | 0 | 44 | 15 | 5 |

Average over the eight moved positions: 87.4. Left side 84.8, right side 90.0.

**v6**

| Pad | Seed 0 | Seed 1 | Seed 2 | Average | Landed off pad | Hit ground | Left screen | Timed out |
|---|---|---|---|---|---|---|---|---|
| -0.8 | 89 | 80 | 18 | 62.3 | 0 | 46 | 21 | 46 |
| -0.6 | 94 | 90 | 36 | 73.3 | 0 | 19 | 10 | 51 |
| -0.4 | 97 | 94 | 58 | 83.0 | 0 | 17 | 2 | 32 |
| -0.2 | 98 | 100 | 75 | 91.0 | 1 | 4 | 0 | 22 |
| 0 | 99 | 100 | 77 | 92.0 | 0 | 4 | 0 | 20 |
| +0.2 | 99 | 99 | 80 | 92.7 | 0 | 1 | 0 | 21 |
| +0.4 | 93 | 99 | 71 | 87.7 | 1 | 12 | 0 | 24 |
| +0.6 | 89 | 99 | 62 | 83.3 | 2 | 22 | 0 | 26 |
| +0.8 | 82 | 91 | 58 | 77.0 | 1 | 27 | 4 | 37 |

Average over the eight moved positions: 81.3. Left side 77.4, right side 85.2.

**builtin**

| Pad | Seed 0 | Seed 1 | Seed 2 | Average | Landed off pad | Hit ground | Left screen | Timed out |
|---|---|---|---|---|---|---|---|---|
| -0.8 | 54 | 54 | 60 | 56.0 | 0 | 102 | 19 | 11 |
| -0.6 | 70 | 70 | 73 | 71.0 | 3 | 71 | 8 | 5 |
| -0.4 | 83 | 85 | 79 | 82.3 | 3 | 41 | 5 | 4 |
| -0.2 | 90 | 93 | 92 | 91.7 | 2 | 21 | 0 | 2 |
| 0 | 98 | 95 | 98 | 97.0 | 0 | 8 | 0 | 1 |
| +0.2 | 99 | 94 | 96 | 96.3 | 0 | 5 | 0 | 6 |
| +0.4 | 96 | 85 | 84 | 88.3 | 1 | 27 | 0 | 7 |
| +0.6 | 89 | 73 | 67 | 76.3 | 0 | 60 | 0 | 11 |
| +0.8 | 79 | 55 | 51 | 61.7 | 0 | 102 | 0 | 13 |

Average over the eight moved positions: 78.0. Left side 75.2, right side 80.7.

**What the numbers show:** every reward landed less often as the pad moved
toward the edge, and every reward did worse on the left than on the right. Not
explained yet.

**Bug found by testing:** the first version rebuilt the ground after each reset.
It matched the simulator in 19 of 20 test flights and differed by less than a
millionth in the other. It now runs the simulator's own reset with only the pad
position changed, which matches exactly.

Chart: charts/moved_pad.png. Films of v5a seed 0 from the usual start at every
position: videos/moved_pad/. It landed on the pad in eight and timed out on the
pad at -0.2.
