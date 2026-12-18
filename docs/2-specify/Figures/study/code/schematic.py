"""Draws the Jansen-Rit column, three populations and the connections between them, to the path given as the one argument."""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

POPULATIONS = {"pyramidal": (0.5, 0.78), "excitatory\ninterneurons": (0.16, 0.22), "inhibitory\ninterneurons": (0.84, 0.22)}
CONNECTIONS = [
    ("pyramidal", "excitatory\ninterneurons", "$C_1$", "#2c7fb8", -0.2),
    ("excitatory\ninterneurons", "pyramidal", "$C_2$", "#2c7fb8", -0.2),
    ("pyramidal", "inhibitory\ninterneurons", "$C_3$", "#d95f02", 0.2),
    ("inhibitory\ninterneurons", "pyramidal", "$C_4$", "#d95f02", 0.2),
]

fig, ax = plt.subplots(figsize=(2.4, 2.2))
for name, (x, y) in POPULATIONS.items():
    ax.text(x, y, name, ha="center", va="center", fontsize=7, bbox={"boxstyle": "round,pad=0.4", "fc": "white", "ec": "0.3"})
for source, target, label, colour, bend in CONNECTIONS:
    (x0, y0), (x1, y1) = POPULATIONS[source], POPULATIONS[target]
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops={"arrowstyle": "-|>", "color": colour, "shrinkA": 22, "shrinkB": 22, "connectionstyle": f"arc3,rad={bend}"},
    )
    ax.text(
        (x0 + x1) / 2 + bend * (y1 - y0),
        (y0 + y1) / 2 - bend * (x1 - x0),
        label,
        fontsize=7,
        color=colour,
        ha="center",
        va="center",
    )
ax.annotate(
    "$\\mu$", xy=(0.5, 0.86), xytext=(0.5, 1.02), ha="center", fontsize=7, arrowprops={"arrowstyle": "-|>", "color": "0.3"}
)
ax.set(xlim=(0, 1), ylim=(0, 1.05))
ax.axis("off")
fig.savefig(sys.argv[1], dpi=300, bbox_inches="tight")
