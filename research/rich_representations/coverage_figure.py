"""Plot population projections for three equal-width archives."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from check_coverage import design, population, quadrature


def figure():
    scores, _, _ = population(48)
    x, w = quadrature(48)
    z, y = design(x)
    xx = np.linspace(-1, 1, 2401)
    grid, target = design(xx)
    cols = [0, 1, 2, 4]
    ink = "#152b3a"
    muted = "#516776"
    tones = ["#137667", "#2854a5", "#ab4f10"]
    fig, axes = plt.subplots(3, 4, figsize=(13.3, 7.1), facecolor="white")
    fig.subplots_adjust(
        left=0.177, right=0.975, top=0.735, bottom=0.108, wspace=0.19, hspace=0.29
    )

    def label(a, b, s, size, col=ink, weight="normal", ha="left"):
        fig.text(a, b, s, fontsize=size, color=col, weight=weight, va="center", ha=ha)

    label(0.028, 0.939, "What can four measurements recover?", 21, weight="bold")
    label(
        0.029,
        0.876,
        "Best linear prediction on uniform inputs from −1 to 1. Percentages show the fraction of target variance explained.",
        12,
        muted,
    )
    for i, (name, f) in enumerate(z.items()):
        means = w @ f
        fit = np.linalg.lstsq(
            np.sqrt(w[:, None]) * (f - means),
            np.sqrt(w[:, None]) * (y - w @ y),
            rcond=None,
        )[0]
        pred = (grid[name] - means) @ fit + w @ y
        ymid = axes[i, 0].get_position().y0 + axes[i, 0].get_position().height / 2
        label(
            0.029,
            ymid + 0.019,
            ["Powers", "Harmonics", "Intervals"][i],
            14,
            tones[i],
            "bold",
        )
        label(
            0.029,
            ymid - 0.019,
            ["Degrees 1 to 4", "Two sine–cosine pairs", "Five equal cells"][i],
            10,
            muted,
        )
        for j, k in enumerate(cols):
            ax = axes[i, j]
            if i == 0:
                label(
                    ax.get_position().x0 + ax.get_position().width / 2,
                    0.792,
                    ["Amplitude", "Two cycles", "Tail event", "Three cycles"][j],
                    12,
                    weight="bold",
                    ha="center",
                )
            ax.set_facecolor("#f4f7f9")
            ax.axhline(0, c="#ced9df", lw=0.8)
            ax.plot(xx, target[:, k], c="#8699a5", lw=3.7, alpha=0.82)
            ax.plot(xx, pred[:, k], c=tones[i], lw=1.8)
            ax.set(xlim=(-1.05, 1.05), ylim=((-0.48, 1.9) if k == 2 else (-1.42, 2.20)))
            ax.text(
                0.05,
                0.87,
                f"{scores[name][k]:.1%}",
                fontsize=12,
                color=tones[i],
                weight="bold",
                transform=ax.transAxes,
                va="center",
            )
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
    label(
        0.029,
        0.047,
        "Gray curves show the target. Colored curves show the projection. The tail event occurs when |x| > 0.6. All fits include an intercept.",
        10.8,
        muted,
    )
    fig.savefig(Path(__file__).with_name("coverage.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    figure()
