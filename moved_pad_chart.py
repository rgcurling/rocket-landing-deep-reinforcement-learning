"""Chart moved_pad.csv: uv run --with matplotlib python moved_pad_chart.py"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt

NAMES = {"v5a": "v5a, engines cost", "v5b": "v5b, no free retreat", "v6": "v6, v5a + legs", "builtin": "builtin"}
BLUE, GRAY, INK, MUTED = "#257de0", "#c4c4c4", "#191919", "#666666"

with open("moved_pad.csv", newline="") as file:
    rows = list(csv.DictReader(file))
pads = sorted({float(r["pad"]) for r in rows})

plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "text.color": INK})
figure, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True, sharey=True)
for axis, (reward, name) in zip(axes.flat, NAMES.items()):
    seeds = [
        [int(r["landed_on_pad"]) for pad in pads for r in rows if r["pilot"] == f"{reward}_3m{s}" and float(r["pad"]) == pad]
        for s in ("", "_seed1", "_seed2")
    ]
    average = [sum(values) / 3 for values in zip(*seeds)]
    for values in seeds:
        axis.plot(pads, values, color=GRAY, linewidth=1.5, label="Each seed")
    axis.plot(pads, average, color=BLUE, linewidth=2.5, marker="o", markersize=8, markeredgecolor="white", label="Average")
    for i in (0, 4, 8):
        axis.annotate(f"{average[i]:.0f}", (pads[i], average[i]), xytext=(0, -20), textcoords="offset points", ha="center",
                      fontweight="bold", bbox={"facecolor": "white", "edgecolor": "none", "pad": 1, "alpha": 0.85})
    axis.set_title(name, loc="left", fontweight="bold", color=INK)
    axis.set_ylim(0, 105)
    axis.set_xticks(pads, ["0" if p == 0 else f"{p:+.1f}" for p in pads])
    axis.grid(axis="y", color="#ececec")
    axis.set_axisbelow(True)
    axis.tick_params(colors=MUTED, length=0, labelbottom=True)
    axis.spines[:].set_visible(False)
handles, labels = axes[0, 0].get_legend_handles_labels()
figure.legend([handles[3], handles[0]], [labels[3], labels[0]], loc="upper right", frameon=False, ncols=2, bbox_to_anchor=(0.985, 0.985))
figure.suptitle("Moving the pad without retraining (trained only at 0)", x=0.06, ha="left", fontsize=16, fontweight="bold")
figure.supxlabel("Pad position (0 is the center of the screen, 1 is the edge)", color=MUTED)
figure.supylabel("Landed on the pad, out of 100", color=MUTED)
figure.tight_layout()
Path("charts").mkdir(exist_ok=True)
figure.savefig("charts/moved_pad.png", dpi=160)
