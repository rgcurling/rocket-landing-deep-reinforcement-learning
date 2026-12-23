"""Draw every chart and GIF in the docs: uv run --with matplotlib python visuals.py"""
import csv

import gymnasium as gym
import imageio.v3 as iio
import matplotlib.pyplot as plt
import numpy as np
from gymnasium.envs.box2d.lunar_lander import heuristic
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

BLUE, ORANGE, GRAY, INK, MUTED = "#257de0", "#f47230", "#c4c4c4", "#191919", "#666666"
NAMES = {
    "v1": "v1, closer + upright landing", "v2": "v2, v1 + crash cost", "v3": "v3, v2 + speed",
    "v4a": "v4a, v3 + less fear", "v4b": "v4b, v3 + hurry up", "v5a": "v5a, engines cost",
    "v5b": "v5b, no free retreat", "v6": "v6, v5a + legs", "builtin": "builtin",
}
plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "text.color": INK})


def read(path):
    with open(path, newline="") as file:
        return list(csv.DictReader(file))


def panels(columns, size, rewards, seeds_of, x, title, xlabel, ylabel, top, path, marker=None, label_at=()):
    """One small chart per reward: each seed in gray, the average in blue."""
    figure, axes = plt.subplots(len(rewards) // columns, columns, figsize=size, sharex=True, sharey=True)
    for axis, reward in zip(axes.flat, rewards):
        seeds = seeds_of(reward)
        average = [sum(values) / 3 for values in zip(*seeds)]
        for values in seeds:
            axis.plot(x, values, color=GRAY, linewidth=1.3, label="Each seed")
        axis.plot(x, average, color=BLUE, linewidth=2.5, marker=marker, markersize=8, markeredgecolor="white", label="Average")
        for i in label_at:
            axis.annotate(f"{average[i]:.0f}", (x[i], average[i]), xytext=(0, -20), textcoords="offset points", ha="center",
                          fontweight="bold", bbox={"facecolor": "white", "edgecolor": "none", "pad": 1, "alpha": 0.85})
        axis.set_title(NAMES[reward], loc="left", fontweight="bold", color=INK, fontsize=11.5)
        axis.set_ylim(-top * 0.02, top * 1.05)
        axis.grid(axis="y", color="#ececec")
        axis.set_axisbelow(True)
        axis.tick_params(colors=MUTED, length=0, labelbottom=True)
        axis.spines[:].set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend([handles[3], handles[0]], [labels[3], labels[0]], loc="upper right", frameon=False, ncols=2, bbox_to_anchor=(0.985, 0.985))
    figure.suptitle(title, x=0.06, ha="left", fontsize=16, fontweight="bold")
    figure.supxlabel(xlabel, color=MUTED)
    figure.supylabel(ylabel, color=MUTED)
    return figure, axes, path


def save(figure, path):
    figure.tight_layout()
    figure.savefig(path, dpi=160, facecolor="white")
    plt.close(figure)


def moved_pad():
    rows = read("moved_pad.csv")
    pads = sorted({float(r["pad"]) for r in rows})
    score = {(r["pilot"], float(r["pad"])): int(r["landed_on_pad"]) for r in rows}
    figure, axes, path = panels(
        2, (11, 7.5), ["v5a", "v5b", "v6", "builtin"],
        lambda reward: [[score[f"{reward}_3m{s}", pad] for pad in pads] for s in ("", "_seed1", "_seed2")],
        pads, "Moving the pad without retraining (trained only at 0)",
        "Pad position (0 is the center of the screen, 1 is the edge)", "Landed on the pad, out of 100",
        100, "charts/moved_pad.png", marker="o", label_at=(0, 4, 8))
    axes.flat[0].set_xticks(pads, ["0" if p == 0 else f"{p:+.1f}" for p in pads])
    save(figure, path)


def learning():
    rows = read("learning.csv")
    steps = sorted({int(r["steps"]) for r in rows})
    score = {(r["reward"], r["seed"], int(r["steps"])): int(r["landed_on_pad"]) for r in rows}
    figure, axes, path = panels(
        3, (12, 8.5), list(NAMES),
        lambda reward: [[score[reward, seed, step] for step in steps] for seed in "012"],
        [step / 1e6 for step in steps], "How each reward learned to land",
        "Training steps, in millions", "Landed on the pad, out of 50", 50, "charts/learning.png")
    axes.flat[0].set_xticks([0, 1, 2, 3])
    save(figure, path)


def clipping():
    """The worked example in docs/how-it-works.md."""
    old, advantage, limit = 0.25, 20, 0.2
    new = np.linspace(0.15, 0.45, 301)
    figure, axis = plt.subplots(figsize=(8, 4.2))
    axis.plot(new, advantage * new / old, color=GRAY, linewidth=2, linestyle="--")
    axis.plot(new, advantage * np.minimum(new / old, 1 + limit), color=BLUE, linewidth=2.5)
    axis.annotate("Without clipping", (0.40, 32), xytext=(-12, 4), textcoords="offset points", ha="right", color=MUTED)
    axis.annotate("With clipping: no more to gain", (0.375, 24), xytext=(0, -20), textcoords="offset points", ha="center", fontweight="bold")
    for x, y, text, offset in ((0.25, 20, "Now: 0.25", (12, -14)), (0.30, 24, "Limit: 0.30", (-10, 10))):
        axis.plot(x, y, "o", color=BLUE, markersize=9, markeredgecolor="white")
        axis.annotate(text, (x, y), xytext=offset, textcoords="offset points", ha="left" if offset[0] > 0 else "right")
    axis.set_title("PPO stops rewarding a change after 20%", loc="left", fontsize=14, fontweight="bold", color=INK, pad=12)
    axis.set_xlabel("New probability of firing the main engine", color=MUTED)
    axis.set_ylabel("Score", color=MUTED)
    axis.grid(axis="y", color="#ececec")
    axis.set_axisbelow(True)
    axis.tick_params(colors=MUTED, length=0)
    axis.spines[:].set_visible(False)
    save(figure, "charts/clipping.png")


def sees():
    """A real moment from the simulator, labeled with the numbers the pilot gets."""
    env = gym.make("LunarLander-v3", render_mode="rgb_array")
    state, _ = env.reset(seed=57)
    for _ in range(70):
        state = env.step(heuristic(env.unwrapped, state))[0]
    picture = env.render()
    picture[(picture > 235).all(axis=-1)] = MOON
    x, y = 300 + 300 * state[0], 282 - 200 * state[1]  # the simulator's own scale, in pixels
    figure = plt.figure(figsize=(9, 6))
    axis = figure.add_axes((0, 0, 1, 1))
    axis.imshow(picture)
    axis.axis("off")
    line = {"arrowstyle": "<->", "color": "#7db8f7", "linewidth": 1.8}
    axis.annotate("", (300, y), (x, y), arrowprops=line)
    axis.annotate("", (300, 282), (300, y), arrowprops=line)
    speed = np.array([state[2] * 300, -state[3] * 200]) * 0.45
    axis.annotate("", (x + speed[0], y + speed[1]), (x, y), arrowprops={"arrowstyle": "-|>", "color": ORANGE, "linewidth": 2.5, "mutation_scale": 18})
    text = {"color": "white", "fontsize": 13}
    axis.text((300 + x) / 2, y - 8, "x", ha="center", **text)
    axis.text(292, (282 + y) / 2, "y", ha="right", va="center", **text)
    axis.text(x + speed[0] + 8, y + speed[1], "speed", va="center", **text)
    labels = ["x", "y", "sideways speed", "vertical speed", "angle", "spin", "left leg down", "right leg down"]
    for i, (label, value) in enumerate(zip(labels, state)):
        axis.text(44, 32 + 21 * i, label, **text)
        axis.text(225, 32 + 21 * i, f"{value:.0f}" if i > 5 else f"{value:+.2f}", ha="right", **text)
    figure.savefig("charts/what_it_sees.png", dpi=140)
    plt.close(figure)


# A fixed set of colors keeps the GIFs small and stops them flickering.
MOON = (190, 194, 204)  # the simulator's white ground would vanish into a white page
SHADES = [(255, 255, 255), MOON, (128, 102, 230), (77, 77, 128), (204, 204, 0), (255, 110, 90)]
PALETTE = Image.new("P", (1, 1))
PALETTE.putpalette([round(c * k / 8) for color in SHADES for k in range(1, 9) for c in color] + [0, 0, 0])
FONT = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 15)


def gif(path, clips, width=300, every=3):
    """Play films side by side. Each clip is (film, label, speed). Shorter ones hold their last frame."""
    height, bar = width * 2 // 3, 30 if clips[0][1] else 0
    films = []
    for film, _, speed in clips:
        frames = iio.imread(film)
        frames[(frames > 235).all(axis=-1)] = MOON
        picked = [*range(0, len(frames), every * speed), len(frames) - 1]
        films.append([Image.fromarray(frames[i]).resize((width, height), Image.LANCZOS) for i in picked])
    gap, images = 6 if len(clips) > 1 else 0, []
    for i in range(max(map(len, films)) + 20):
        image = Image.new("RGB", (len(clips) * (width + gap) - gap, height + bar), "white")
        for n, (film, (_, label, _)) in enumerate(zip(films, clips)):
            image.paste(film[min(i, len(film) - 1)], (n * (width + gap), bar))
            if label:
                ImageDraw.Draw(image).text((n * (width + gap) + width / 2, bar / 2), label, INK, FONT, anchor="mm")
        images.append(image.quantize(palette=PALETTE, dither=Image.Dither.NONE))
    images[0].save(path, save_all=True, append_images=images[1:], duration=every * 20, loop=0)


if __name__ == "__main__":
    moved_pad()
    learning()
    clipping()
    sees()
    gif("charts/landing.gif", [("videos/v5b_3m_10000.mp4", "", 1)], width=420)
    gif("charts/failures.gif", [
        ("videos/v1_10000.mp4", "v1 dives into the pad", 1),
        ("videos/v3_10000.mp4", "v3 runs out of time (4x speed)", 4),
        ("videos/v4a_10000.mp4", "v4a flies away", 1),
    ])
    gif("charts/three_pads.gif", [
        (f"videos/moved_pad/v5a_3m_10000_pad{pad}.mp4", label, 1)
        for pad, label in (("-0.8", "Pad at -0.8"), ("+0.0", "Pad at 0"), ("+0.8", "Pad at +0.8"))
    ])
