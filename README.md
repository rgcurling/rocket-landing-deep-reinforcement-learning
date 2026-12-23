# Rocket landing with deep reinforcement learning

<img src="charts/landing.gif" alt="A rocket descends, straightens up and lands between two flags" width="360">

**Can I teach a small neural network to land a rocket using a reward I designed
myself?** Yes. After 3,000,000 training steps, three of my eight rewards land on
the pad at least 92 times out of 100 on average.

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

Landings on the pad out of 100: the average of three training runs, with each run
in brackets. Random actions landed 0.

<img src="charts/moved_pad.png" alt="Four line charts of landings by pad position, for v5a, v5b, v6 and builtin. All four are highest near the center and fall toward both edges, more on the left." width="560">

I also moved the pad without retraining. The pilots still landed most of the time.

## The details

**[How it works](docs/how-it-works.md)** explains the whole project in plain
English, for anyone who knows Python but not reinforcement learning.

I built this with Claude's help. Claude wrote the code and ran the experiments.
I designed the rewards, with help choosing the changes from v4a onward. The full
log, including my wrong guesses, is in [STORY.md](STORY.md).

### What went wrong first

<img src="charts/failures.gif" alt="Three failed flights side by side: v1 crashes into the pad, v3 sinks slowly until time runs out, v4a climbs off the screen" width="760">

After 1,000,000 steps, each reward had taught the pilot something I didn't mean.
v1 paid for getting closer, and it dived. v3 added a big crash penalty and points
for slowing down, and it came down too slowly to finish. v4a made crashing
cheaper, and it flew away.

### Training time mattered most

<img src="charts/learning.png" alt="Nine line charts of landings against training steps. The simulator's reward takes off before 1 million steps. v5a, v5b and v6 take off after it. v1, v2 and v4a stay at zero." width="760">

At 1,000,000 steps, none of my rewards averaged more than 5.3 landings out of
100. The simulator's own reward got there much sooner. By 3,000,000 steps v5a,
v5b, v6 and builtin all work, and three runs each are too few to say which is
best.

### Moving the pad

<img src="charts/three_pads.gif" alt="The same pilot landing on a pad at the left edge, in the middle and at the right edge" width="760">

This is one v5a pilot with no retraining. Landings drop as the pad nears the edge,
and all four rewards did worse on the left than on the right. I haven't worked out
why.

### The files

The rewards are in [rewards.py](rewards.py), and the scores are in
[results.csv](results.csv), [learning.csv](learning.csv) and
[moved_pad.csv](moved_pad.csv). Films of whole flights are in [videos/](videos/).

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
1 and 2. The charts and GIFs are drawn from files already in this repo:

```bash
uv run python moved_pad.py
uv run --with matplotlib python visuals.py
```

[footage.py](footage.py) packs flights into a zip for video editing. It needs the
trained pilots and their saved flights.

Tests:

```bash
uv run python test_rewards.py
uv run python test_pipeline.py
uv run python test_moved_pad.py
```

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

## License

[MIT](LICENSE)
