# rocket-landing-deep-reinforcement-learning

Train a small neural network to land a rocket in LunarLander-v3 using PPO
and a reward function we design. It's for learning, my portfolio and later
a YouTube video.

## Stack
Python 3.12 with uv, gymnasium[box2d], stable-baselines3, imageio[ffmpeg].
Mac, CPU only. If Box2D won't build: `brew install swig`.

## Reward format
`reward(prev, state, action, landed, crashed) -> dict` of named parts, summed
for training and logged separately. A gym.Wrapper REPLACES the simulator's
reward with it.
- landed = terminated and original reward == 100
- crashed = terminated and not landed
- "builtin" passes the simulator's own reward through, only to test the setup.

## Training
PPO, MlpPolicy, 16 parallel envs, 1,000,000 steps, seed 0, RL Zoo settings
for LunarLander. Identical for every reward.

## Scoring
100 flights on seeds 10000 to 10099, deterministic actions. Count landed on
pad (|x| < 0.2), landed anywhere, crashed, timed out at 1000 steps. Judge by
landings, never by reward total.

## Save
- Checkpoints before training and every 50,000 steps.
- 50 flights per checkpoint, same seeds each time, in flights/ as JSON:
  `{"end": "landed" | "crashed" | "timeout", "f": [[x, y, angle, action], ...]}`
- results.csv: one row per scored pilot.
- STORY.md: what we tried, my predictions, results, surprises, bugs, and my
  exact words when I react. Facts only.
- Gitignore checkpoints/ and flights/.

## How we work
- You may write every file. After each step, run it, show me the result,
  explain it in a few sentences, then wait for me.
- Don't ask me for predictions. Just show me results when they're ready.
- If a reward fails, show me a flight first. We work out why together before
  you change anything.
- Never overwrite a reward. Save v1, v2, v3.
- Report results as they are. Commit after each step. No em dashes.

## Steps
1. Set up the project and run the simulator with random actions.
2. Build and test the wrapper, train.py and evaluate.py.
3. Train builtin to prove the setup works.
4. Design our reward. Ask me what should earn or lose points before you
   suggest anything.
5. Train it, score it and show me a flight.
