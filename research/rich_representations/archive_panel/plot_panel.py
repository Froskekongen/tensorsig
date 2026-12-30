"""Regenerate the figure from the validated score file."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import to_rgb
from summarize import FAMILIES, audit, scores

HERE = Path(__file__).parent
INK, MUTED = "#112e3d", "#456173"
TEAL = "#006752"


def tone(change):
    base = to_rgb("#f2f5f6")
    end = to_rgb("#11866e" if change > 0 else "#eb825d")
    frac = min(abs(change) / 32, 1) ** 0.66
    return tuple(a * (1 - frac) + b * frac for a, b in zip(base, end))


def plot(records):
    fig = plt.figure(figsize=(14.3, 7.85), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_axis_off()
    ax.set(xlim=(0, 14.3), ylim=(0, 7.85))

    def label(x, y, value, size=11.5, color=INK, bold=False, left=False):
        ax.text(
            x,
            y,
            value,
            va="center",
            ha="left" if left else "center",
            color=color,
            fontsize=size,
            weight="bold" if bold else "normal",
        )

    def line(x, end, y, c="#d3dfe4"):
        ax.plot([x, end], [y, y], lw=1.1, color=c)

    label(
        0.39, 7.36, "Which enrichment helped on each dataset?", 22, bold=True, left=True
    )
    label(
        0.39,
        6.88,
        "Outlined cells mark the choices made before fitting. Each swap replaces 168 of 420 polynomial features.",
        13,
        MUTED,
        left=True,
    )
    label(0.39, 6.25, "Dataset", 12, bold=True, left=True)
    label(
        5.82,
        6.25,
        "Change from polynomial baseline in percentage points",
        12,
        bold=True,
    )
    label(11.65, 6.25, "Test accuracy in percent", 12, bold=True)
    line(3.02, 8.64, 6.0)
    line(9.03, 13.99, 6.0)
    xs = [3.72 + 1.405 * i for i in range(4)]
    xx = [9.60, 10.80, 12.10, 13.37]
    for x, k in zip(xs, FAMILIES):
        label(x, 5.72, k, 11, MUTED)
    for x, k in zip(xx, ["Poly", "Predicted", "Mini 420", "Mini 9,996"]):
        label(x, 5.72, k, 11, TEAL if k == "Predicted" else MUTED, k == "Predicted")
    for i, r in enumerate(records):
        s = scores(r)
        y = 5.19 - i * 0.53 - (0.27 if i >= 4 else 0)
        if i in (0, 4):
            ax.text(
                0.285,
                y - 0.79,
                r["archive"],
                va="center",
                ha="center",
                rotation=90,
                fontsize=10,
                color=MUTED,
                weight="bold",
            )
        label(0.57, y, r["task"], 10.6, left=True)
        for x, k in zip(xs, FAMILIES):
            if k not in s:
                label(x, y, "—", 12, "#9fb0b9")
                continue
            v = s[k] - s["Poly"]
            pick = k == r["pick"]
            ax.add_patch(
                Rectangle(
                    (x - 0.667, y - 0.237),
                    1.334,
                    0.474,
                    facecolor=tone(v),
                    edgecolor=INK if pick else "none",
                    lw=2.0,
                )
            )
            label(
                x, y, f"{v:+.1f}" if v else "0.0", 12, "white" if v >= 17 else INK, pick
            )
        for x, k in zip(xx, ["Poly", "Pick", "Mini420", "Mini9996"]):
            label(x, y, f"{s[k]:.2f}", 11.7, TEAL if k == "Pick" else INK, k == "Pick")
    line(0.42, 13.99, 3.2)
    line(0.42, 13.99, 0.84)
    label(
        0.42,
        0.46,
        "MiniROCKET scores average five seeds on the official split. Orientation requires multiple channels. Colors indicate gains or losses.",
        11.1,
        MUTED,
        left=True,
    )
    fig.savefig(HERE / "panel.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    data = json.loads((HERE / "results.json").read_text())
    audit(data)
    plot(data["datasets"])
