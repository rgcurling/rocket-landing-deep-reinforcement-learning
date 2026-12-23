# Rocket landing with deep reinforcement learning

**Can I teach a small neural network to land a rocket using a reward I designed myself?**

Yes. The rocket flies in Gymnasium's LunarLander-v3, and the pilot is a small
network trained with PPO. I threw away the simulator's own reward and wrote mine
in plain English, one change at a time. The first versions dived into the pad,
hovered until time ran out or flew off the screen. After 3,000,000 training
steps, the best ones land on the pad almost every time.

I built this with Claude's help. Claude wrote the code and ran the experiments.
I designed the rewards, with help choosing the changes from v4a onward. The full
log, including my wrong guesses, is in [STORY.md](STORY.md).

## Results

Each pilot flies the same 100 starts, and I count how many flights land on the
pad. Every number is the average of three training runs (seeds 0, 1 and 2), with
the three scores in brackets.

| Reward | What it pays for | 1,000,000 steps | 3,000,000 steps |
|---|---|---|---|
| v1 | Moving closer to the pad, and a big bonus for landing upright | 2.3 (5, 1, 1) | 0.0 (0, 0, 0) |
| v2 | v1, and crashing costs 1000 | 0.0 (0, 0, 0) | 0.0 (0, 0, 0) |
| v3 | v2, and slowing down earns while speeding up costs | 4.7 (14, 0, 0) | 52.3 (96, 61, 0) |
| v4a | v3, but crashing costs only 100 | 0.0 (0, 0, 0) | 0.0 (0, 0, 0) |
| v4b | v3, and every frame costs 0.3 | 0.7 (2, 0, 0) | 39.0 (18, 0, 99) |
| v5a | v3, and firing engines costs | 5.3 (0, 16, 0) | 97.3 (96, 99, 97) |
| v5b | v3, and moving away costs what moving closer earns | 0.3 (0, 0, 1) | 99.7 (100, 100, 99) |
| v6 | v5a, and each leg on the ground earns 100 | 0.0 (0, 0, 0) | 92.0 (99, 100, 77) |
| builtin | The simulator's own reward, for comparison | 97.7 (100, 93, 100) | 97.0 (98, 95, 98) |

Random actions landed 0 of 100.

- **Training time mattered most.** At 1,000,000 steps, none of my rewards
  averaged more than 5.3. The simulator's own reward got there much sooner.
- **v5a, v5b, v6 and builtin all work at 3,000,000 steps.** Three runs each are
  too few to say which of them is best.

The rewards are in [rewards.py](rewards.py), and every score is in
[results.csv](results.csv).

## Moving the pad

The pilots only ever trained with the pad in the middle. For the last test I
moved it left and right, told them where they were relative to the new pad, and
flew them without any retraining.

![Four line charts of landings by pad position, for v5a, v5b, v6 and builtin. All four are highest near the center and fall toward both edges, more on the left.](charts/moved_pad.png)

They still landed most of the time, and less often as the pad got closer to the
edge. All four did worse on the left than on the right. I haven't worked out why.
The numbers are in [moved_pad.csv](moved_pad.csv).

Two films from the same start: [v1 diving into the pad](videos/v1_10000.mp4) and
[v5a crossing the screen to a pad at the left edge](videos/moved_pad/v5a_3m_10000_pad-0.8.mp4).

## Run it

You need [uv](https://docs.astral.sh/uv/). It runs on a normal CPU. If Box2D
won't build on a Mac, run `brew install swig` first.

```bash
uv sync
uv run python random_pilot.py            # random actions, to see it crash
uv run python train.py v5b 0 3m          # train v5b on seed 0 for 3,000,000 steps
uv run python evaluate.py v5b_3m         # score it on the 100 starts
uv run python film.py v5b_3m 10000       # film one flight into videos/
```

Leave off `3m` to train for 1,000,000 steps. Seeds other than 0 are saved with
the seed in the name, such as `v5b_3m_seed1`. Trained networks aren't in this
repo, so train a pilot before you score or film it.

The moved pad test needs v5a, v5b, v6 and builtin trained with `3m` on seeds 0,
1 and 2:

```bash
uv run python moved_pad.py
uv run --with matplotlib python moved_pad_chart.py
```

Tests:

```bash
uv run python test_rewards.py
uv run python test_pipeline.py
uv run python test_moved_pad.py
```

## How it works

- **Training:** PPO with the RL Zoo settings for LunarLander, 16 rockets at once,
  the same for every reward.
- **Landed** means the simulator says the rocket came to rest. **On the pad**
  means it did so within 0.2 of the pad's middle, where 1 is the screen edge.
- **Crashed** covers hitting the ground and flying off the side. Flights stop at
  1,000 steps.
- Pilots are judged by landings, never by how much reward they collect.

## Limitations

- **Three runs per reward.** Results can swing a lot between seeds: v4b scored
  18, 0 and 99. Small gaps in the table may be luck.
- **I designed the rewards while watching these scores**, on the same 100 starts.
  I also flew v5a, v5b, v6 and builtin on 100 fresh starts, and the scores
  held up.
- **Only two training lengths.** The rewards that never landed might do so with
  more steps.
- **One simple simulator.** It is 2D, with no wind and the same rocket every
  time. None of this says anything about real rockets.

## Credits

- [Gymnasium](https://gymnasium.farama.org/) for LunarLander, which runs on Box2D
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) for PPO
- [RL Baselines3 Zoo](https://github.com/DLR-RM/rl-baselines3-zoo) for the training settings
- Claude, by Anthropic, for writing the code and running the experiments with me
