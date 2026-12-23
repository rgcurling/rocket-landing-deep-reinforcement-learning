# How it works

This explains the project to someone who knows Python but has never used
reinforcement learning (RL). Links go to the exact lines, in this repo or in the
library versions it uses.

## 1. The problem

A rocket starts at the top of the screen with a random push. It has to come to
rest on a flat pad at the bottom. Fifty times a second, the pilot sees 8 numbers
and picks 1 of 4 actions.

**What it sees** ([source](https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/box2d/lunar_lander.py#L624-L633)):

| # | Number | Meaning |
|---|---|---|
| 1 | x | Distance sideways from the pad: 0 is the middle, 1 is the screen edge |
| 2 | y | Height: 0 is standing on the pad, flights start at about 1.4 |
| 3, 4 | Sideways and vertical speed | Negative means left or down |
| 5 | Angle | In radians, 0 is upright |
| 6 | Spin | How fast the angle is changing |
| 7, 8 | Left and right leg | 1 if that leg touches the ground, otherwise 0 |

<img src="../charts/what_it_sees.png" alt="A rocket above the pad, labeled with the 8 numbers the pilot gets at that moment" width="600">

The orange arrow is its speed. The pilot gets only the numbers, never the picture
or the shape of the ground.

**What it can do** ([source](https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/box2d/lunar_lander.py#L100-L103)): nothing,
fire the left engine, fire the main engine, or fire the right engine.

**How a flight ends** ([source](https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/box2d/lunar_lander.py#L655-L660)):

- **Landed:** the rocket comes fully to rest.
- **Crashed:** its body hits the ground, or it leaves the side of the screen.
- **Timed out:** [1,000 steps](https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/__init__.py#L97) pass, which is 20 seconds.

## 2. Why this is deep RL

In ordinary supervised learning, you show a model the right answers. Here nobody
knows the right engine to fire at each moment. The pilot tries things, gets a
number called the **reward**, and shifts toward whatever earned more. That is
reinforcement learning. It is *deep* RL because the pilot is a neural network.

The reward is the part I designed. Each one is a short Python function in
[rewards.py](../rewards.py#L7-L55).

Training repeats one cycle:

```mermaid
flowchart TD
    A["Pilot sees 8 numbers"] --> B["Pilot picks 1 of 4 actions"]
    B --> C["Simulator moves the rocket 1 step"]
    C --> D["Our reward scores the step"]
    D -->|"until 16 rockets x 1,024 steps = 16,384 are saved"| A
    D --> E["Critic: was each step better or worse than expected?"]
    E --> F["PPO nudges both networks: 4 passes, 64 steps at a time"]
    F -->|"next cycle, with a slightly better pilot"| A
```

Each cycle makes 1,024 small updates (16,384 / 64, times 4). A run of 3,000,000
steps is about 183 cycles.

While training, the pilot picks actions at random, weighted by how much it likes
each one, so it keeps exploring. At one real start, the trained v5b pilot gives
the main engine 83% and the right engine 17%. When we score it, it always takes
its favorite.

## 3. The network

There are two separate small networks
([default sizes](https://github.com/DLR-RM/stable-baselines3/blob/v2.9.2/stable_baselines3/common/policies.py#L500)):

```mermaid
flowchart LR
    S["8 numbers"] --> P1["64, Tanh"] --> P2["64, Tanh"] --> P3["Pilot: 4 action probabilities"]
    S --> C1["64, Tanh"] --> C2["64, Tanh"] --> C3["Critic: 1 guess at future reward"]
```

| | Pilot | Critic |
|---|---|---|
| Job | Choose an action | Guess how much reward is still to come |
| Input | 8 numbers | 8 numbers |
| Hidden layers | 64, then 64 | 64, then 64 |
| Activation | Tanh after each hidden layer | Tanh after each hidden layer |
| Output | 4 numbers, turned into probabilities | 1 number |
| Parameters | 4,996 | 4,801 |

That is 9,797 parameters in total. The critic only helps with training. Once
trained, the pilot flies alone.

**Why `MlpPolicy`?** An MLP is a plain stack of layers, which suits 8 plain
numbers.

- **Not a CNN:** those are built for images, and our pilot never gets one.
- **No memory:** memory helps when one moment doesn't tell you enough. Here the
  8 numbers already include speed and spin, so the pilot doesn't need to
  remember earlier frames to know how it is moving.

## 4. PPO

PPO (Proximal Policy Optimization) is the learning rule. It rests on two ideas.

**Advantage** asks: did this go better than the critic expected? If the critic
expected 100 points and the flight earned 120, the advantage is +20, so make that
action more likely. If it earned 80, the advantage is -20, so make it less likely.
The real calculation blends this over many steps
([source](https://github.com/DLR-RM/stable-baselines3/blob/v2.9.2/stable_baselines3/common/buffers.py#L433-L434)).

**Clipping** asks: how far may one cycle push the pilot? One lucky flight should
not rewrite everything it knows, so PPO stops rewarding changes beyond 20%
([source](https://github.com/DLR-RM/stable-baselines3/blob/v2.9.2/stable_baselines3/ppo/ppo.py#L222-L227)).

**A small example, with made-up numbers.** The pilot fired the main engine with
probability 0.25, and the advantage was +20. PPO compares new and old
probabilities, then scores the change:

| New probability | Ratio (new / 0.25) | Ratio after clipping | Score (ratio x 20) |
|---|---|---|---|
| 0.25 | 1.0 | 1.0 | 20 |
| 0.28 | 1.12 | 1.12 | 22.4 |
| 0.30 | 1.2 | 1.2 | 24 |
| 0.40 | 1.6 | **1.2** | **24** |

<img src="../charts/clipping.png" alt="Line chart: the score rises until the new probability reaches 0.30, then stays flat" width="560">

Going from 0.25 to 0.30 raises the score. Going on to 0.40 gains nothing, so this
step gives the pilot no reason to move further. If the action still looks good in
the next cycle, it can move again.

## 5. The tools

| Tool | What it does here |
|---|---|
| **Gymnasium** | The world: physics, the 8 numbers, the 4 actions and when a flight ends |
| **PyTorch** | The networks, and the calculus that updates them |
| **Stable-Baselines3** | PPO itself: collects flights, computes advantages, runs the updates |
| **Our code** | The rewards, the scoring and the experiments |

Our own pieces:

- [`RewardWrapper`](../rewards.py#L67-L92) throws away the simulator's reward and
  puts ours in. This is the heart of the project.
- [`train`](../train.py#L44-L62) sets up PPO and saves checkpoints as it goes.
- [`fly`](../evaluate.py#L18) and [`count`](../evaluate.py#L32) fly a pilot and
  count its landings.
- [`MovedPad`](../moved_pad.py#L33) shifts the pad for the final test.

## 6. The training settings

These are the same for every reward ([code](../train.py#L49-L60)). "RL Zoo" means
its published [LunarLander-v3 settings](https://github.com/DLR-RM/rl-baselines3-zoo/blob/d802099afb5ad62f75a0336e922416316162c07c/hyperparams/ppo.yml#L119-L128). "Default" means
Stable-Baselines3's [own choice](https://github.com/DLR-RM/stable-baselines3/blob/v2.9.2/stable_baselines3/ppo/ppo.py#L84-L95).

| Setting | Value | What it does | From |
|---|---|---|---|
| `n_envs` | 16 | Rockets flying at once | RL Zoo |
| `n_steps` | 1,024 | Steps per rocket in each cycle | RL Zoo |
| `batch_size` | 64 | Steps used in each small update | RL Zoo |
| `n_epochs` | 4 | Passes over the data in each cycle | RL Zoo |
| `gamma` | 0.999 | How much future reward counts. Near 1 means think far ahead | RL Zoo |
| `gae_lambda` | 0.98 | How far to trust real results over the critic's guesses | RL Zoo |
| `ent_coef` | 0.01 | Small bonus for staying unsure, so it keeps exploring | RL Zoo |
| `learning_rate` | 0.0003 | Size of each update | Default |
| `clip_range` | 0.2 | The 20% limit from section 4 | Default |
| `vf_coef` | 0.5 | How much the critic's error counts | Default |
| `max_grad_norm` | 0.5 | Caps any single update | Default |
| Total steps | 1,000,000 | Length of the first runs | RL Zoo |
| Total steps | 3,000,000 | Length of the long runs | Our choice |
| Seeds | 0, 1, 2 | Three separate runs per reward | Our choice |

## 7. How we scored

- **Landings, not reward.** Every version has a different reward, so their points
  can't be compared. A pilot can also collect points without landing: v1 earned
  plenty by diving at the pad. So we [count](../evaluate.py#L36) flights that
  come to rest within 0.2 of the pad's middle.
- **Fixed starts.** Every pilot flies the same
  [100 starts](../evaluate.py#L13), so no pilot gets easier ones. Training uses
  other seeds.
- **Three seeds.** The seed sets the network's first random values and its luck
  while training. The same reward can give very different pilots: v4b landed 18,
  0 and 99. One run could make a bad reward look good, or a good one look bad.
  Three is better than one, but still too few to settle close results.

The scores are in the [README](../README.md), and the full story, mistakes
included, is in [STORY.md](../STORY.md).
