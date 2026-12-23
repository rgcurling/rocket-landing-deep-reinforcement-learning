"""Train one pilot: uv run python train.py <reward name> [seed] [3m]"""
import sys
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure

from rewards import REWARDS, make_env


class Recorder(BaseCallback):
    """Saves checkpoints and logs each reward part, averaged per flight."""

    def __init__(self, folder, steps, every):
        super().__init__()
        self.folder, self.steps, self.every, self.flights = folder, steps, every, []

    def save(self):
        self.model.save(self.folder / f"{self.num_timesteps:07d}")

    def _on_training_start(self):
        self.save()

    def _on_step(self):
        self.flights += [i for i in self.locals["infos"] if "flight_parts" in i]
        if self.num_timesteps % self.every == 0:
            self.save()
        # PPO only stops between batches of 16,384 steps, so stop it on the exact step.
        return self.num_timesteps < self.steps

    def _on_rollout_end(self):
        if not self.flights:
            return
        n = len(self.flights)
        for name in self.flights[0]["flight_parts"]:
            self.logger.record(f"parts/{name}", sum(f["flight_parts"][name] for f in self.flights) / n)
        self.logger.record("flights/landed", sum(f["landed"] for f in self.flights) / n)
        self.logger.record("flights/crashed", sum(f["crashed"] for f in self.flights) / n)
        self.flights = []


def train(name, seed=0, steps=1_000_000, every=50_000):
    pilot = name + ("_3m" if steps == 3_000_000 else "") + (f"_seed{seed}" if seed else "")
    folder = Path("checkpoints") / pilot
    folder.mkdir(parents=True)  # fails if this pilot was already trained, so nothing is overwritten
    # RL Zoo settings for LunarLander-v3. Identical for every reward.
    model = PPO(
        "MlpPolicy",
        make_vec_env(lambda: make_env(name), n_envs=16),
        n_steps=1024,
        batch_size=64,
        gae_lambda=0.98,
        gamma=0.999,
        n_epochs=4,
        ent_coef=0.01,
        seed=seed,
        device="cpu",
    )
    model.set_logger(configure(f"logs/{pilot}", ["stdout", "csv"]))
    model.learn(steps, callback=Recorder(folder, steps, every))


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3, 4) or sys.argv[1] not in REWARDS or sys.argv[3:] not in ([], ["3m"]):
        sys.exit(f"usage: uv run python train.py <{'|'.join(REWARDS)}> [seed] [3m]")
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    if sys.argv[3:] == ["3m"]:  # the long run: same settings, 3 times the steps
        train(sys.argv[1], seed, steps=3_000_000, every=100_000)
    else:
        train(sys.argv[1], seed)
