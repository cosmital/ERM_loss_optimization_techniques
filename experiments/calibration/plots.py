import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, NullLocator

ink = "#172F4B"
orange = "#B74714"
green = "#126C5D"
grey = "#40596A"
blue = "#DDEBF4"
grid = "#D1DCE3"
STYLE = {
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "font.size": 8.3,
    "text.color": ink,
    "axes.labelcolor": ink,
    "axes.spines.left": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#90a1ae",
    "xtick.color": grey,
    "ytick.color": grey,
    "pdf.fonttype": 42,
}


@mpl.rc_context(STYLE)
def draw(start, s, d, base):
    """Plot the fixed logistic curve and paired penalty comparison."""
    s = s[s.n >= start]
    d = d[d.n >= start]
    fig, axes = plt.subplots(1, 2, figsize=(7.52, 3.24))
    fig.subplots_adjust(left=0.074, right=0.992, bottom=0.195, top=0.765, wspace=0.235)
    xt = (
        [512, 768, 1536, 3072, 6144, 12288]
        if start == 512
        else [640, 1536, 3072, 6144, 12288]
    )
    titles = [
        r"A    Logistic risk at $\lambda = 0.05$",
        r"B    Risk at $\lambda = 0.10$ minus risk at $\lambda = 0.05$",
    ]
    for j, (ax, a, txt) in enumerate(zip(axes, [s, d], titles)):
        ax.set_title(txt, fontweight="bold", color=ink, loc="left", fontsize=9.0, pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="y", c=grid, lw=0.52)
        ax.set_xscale("log", base=2)
        ax.set_xlim(xt[0] * 0.93, xt[-1] * 1.19)
        ax.set_xticks(xt, [f"{v:,}" for v in xt], fontsize=7.55)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.tick_params(axis="x", length=2, pad=3.75)
        ax.tick_params(axis="y", length=0, pad=3.8, labelsize=7.65)
        ax.set_ylim(
            *(
                [-0.362, -0.205 if start == 512 else -0.223]
                if not j
                else [-0.026 if start == 512 else -0.021, 0.022]
            )
        )
        ax.set_yticks(
            (
                [-0.36, -0.33, -0.30, -0.27, -0.24, -0.21]
                if start == 512
                else [-0.36, -0.33, -0.30, -0.27, -0.24]
            )
            if not j
            else [-0.02, -0.01, 0, 0.01, 0.02]
        )
        ax.yaxis.set_major_formatter(
            FuncFormatter(
                lambda x, pos: "0" if abs(x) < 1e-10 else f"{x:.2f}".replace("-", "−")
            )
        )
        ax.fill_between(a.n, a.lo, a.hi, fc=blue, lw=0, zorder=1)
        ax.plot(a.n, a.risk, c=ink, marker="o", lw=1.65, ms=4, zorder=3)
        ax.plot(
            a.n,
            a.forecast,
            c=orange,
            marker="D",
            ls=(0, (3.2, 2)),
            mfc="white",
            mew=1.04,
            lw=1.34,
            ms=3.46,
            zorder=4,
        )
    ax = axes[1]
    ax.axhline(0, zorder=1.5, ls="-", lw=0.75, c="#788795")
    ax.axhline(d.cv.mean(), ls=(0, (2, 1.65)), lw=1.25, c=green, zorder=2)
    ax.text(
        13360,
        -0.0152,
        "Five-fold CV on 640 images",
        fontsize=7.5,
        color=green,
        ha="right",
    )
    ax.text(
        start, 0.016, r"$\lambda=0.05$ preferred", ha="left", fontsize=7.6, color=grey
    )
    ax.text(
        13200,
        -0.0063,
        r"$\lambda=0.10$ preferred",
        ha="right",
        fontsize=7.6,
        color=grey,
    )
    handles = [
        Line2D(
            [], [], c=orange, ls="--", mfc="white", lw=1.5, marker="D", mew=1.2, ms=4.2
        ),
        Line2D([], [], c=ink, lw=1.7, marker="o", ms=4.4),
        Patch(fc=blue, ec="none"),
    ]
    fig.legend(
        handles,
        ["Mean forecast", "Mean measured value", "10th–90th percentiles of forecasts"],
        loc="upper center",
        bbox_to_anchor=(0.51, 1.012),
        frameon=False,
        ncol=3,
        columnspacing=1.8,
        handlelength=2.1,
        fontsize=8.4,
    )
    fig.text(
        0.53,
        0.037,
        r"Training images in the target model, $n$  (log scale)",
        ha="center",
        size=8.55,
    )
    fn = base / f"MNIST_calibration_{start}"
    fig.savefig(str(fn) + ".pdf", metadata={"CreationDate": None})
    fig.savefig(str(fn) + ".png", dpi=320)
    plt.close(fig)


@mpl.rc_context(STYLE)
def training_losses(summary, base):
    """Use the same test criterion and axes for both training procedures."""
    fig, axes = plt.subplots(1, 2, figsize=(7.52, 3.24), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.2, top=0.755, wspace=0.12)
    for ax, method, title in zip(
        axes,
        ["matched", "fixed"],
        ["A    Constructed training loss", "B    Fixed logistic training loss"],
    ):
        a = summary[
            (summary.method == method) & (summary.lam == 0.05) & (summary.n >= 640)
        ]
        ax.set_title(
            title, loc="left", fontweight="bold", color=ink, fontsize=9.1, pad=7
        )
        ax.set_axisbelow(True)
        ax.grid(axis="y", c=grid, lw=0.52)
        ax.set_xscale("log", base=2)
        ax.set_xlim(590, 14000)
        ticks = [640, 1536, 3072, 6144, 12288]
        ax.set_xticks(ticks, [f"{v:,}" for v in ticks], fontsize=7.5)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.tick_params(axis="y", length=0, labelsize=7.5)
        ax.tick_params(axis="x", length=2, pad=4)
        band = ax.fill_between(a.n, a.lo, a.hi, fc=blue, lw=0)
        (obs,) = ax.plot(a.n, a.risk, c=ink, marker="o", lw=1.65, ms=4)
        (pred,) = ax.plot(
            a.n,
            a.forecast,
            c=orange,
            marker="D",
            ls="--",
            mfc="white",
            mew=1.04,
            lw=1.34,
            ms=3.46,
        )
    axes[0].set_ylabel("Shifted logistic test risk")
    fig.legend(
        [pred, obs, band],
        ["Mean forecast", "Mean measured risk", "10th–90th percentiles of forecasts"],
        frameon=False,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.52, 1.01),
        fontsize=8.3,
    )
    fig.text(
        0.53,
        0.037,
        r"Training images in the target model, $n$   (log scale)       $\lambda = 0.05$",
        ha="center",
        size=8.55,
    )
    fig.savefig(base / "MNIST_training_losses.pdf", metadata={"CreationDate": None})
    fig.savefig(base / "MNIST_training_losses.png", dpi=320)
    plt.close(fig)
