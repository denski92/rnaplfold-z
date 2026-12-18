"""Shared typography and layout in millimetres for 178 mm wide figures."""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.ticker import NullLocator

INK = "#1B293C"
GRAY = "#475B71"
EDGE = "#B5C4D0"
MIST = "#E4EBF1"
PALE = "#F2F6F9"
BLUE = "#15548E"
SKY = "#447EAE"
ICE = "#E6F1FB"
RED = "#B33D2D"
ROSE = "#FCF0EB"
GREEN = "#116D5B"
MINT = "#E6F3EF"
WHITE = "#FFFFFF"

STYLE = {
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": GRAY,
    "axes.linewidth": 0.6,
    "xtick.color": INK,
    "ytick.color": INK,
    "font.family": "DejaVu Sans",
    "font.size": 7.5,
    "axes.labelsize": 7.6,
    "xtick.labelsize": 7.1,
    "ytick.labelsize": 7.1,
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.pad": 2.5,
    "ytick.major.pad": 2.5,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.labelpad": 3,
    "pdf.fonttype": 42,
    "xtick.minor.visible": False,
    "ytick.minor.visible": False,
    "savefig.dpi": 180,
    "pdf.compression": 6,
    "axes.unicode_minus": True,
    "axes.axisbelow": True,
}


class Canvas:
    """Place panels from the top left. Plot data use ordinary Matplotlib axes."""

    width = 178

    def __init__(self, height):
        self.height = height
        self.fig = plt.figure(figsize=(self.width / 25.4, height / 25.4), dpi=140)
        self.page = self.fig.add_axes([0, 0, 1, 1])
        self.page.set(xlim=(0, self.width), ylim=(height, 0))
        self.page.axis("off")

    def axes(self, x, y, w, h):
        return self.fig.add_axes(
            [x / self.width, 1 - (y + h) / self.height, w / self.width, h / self.height]
        )

    def text(self, x, y, value, size=7.5, color=INK, bold=False, align="left"):
        self.page.text(
            x,
            y,
            value,
            fontsize=size,
            va="center",
            ha=align,
            color=color,
            weight="bold" if bold else "normal",
        )

    def center(self, *args):
        self.text(*args, align="center")

    def label(self, x, y, value):
        self.text(x, y, value, 8.7, INK, True)

    def line(self, x, y, x2, y2, color=EDGE, lw=0.7, ls="-"):
        self.page.plot([x, x2], [y, y2], lw=lw, color=color, ls=ls, solid_capstyle="butt")

    def box(self, x, y, w, h, color):
        self.page.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor="none", lw=0.6))

    def arrow(self, x, y, x2, y2, color):
        self.page.add_patch(
            FancyArrowPatch(
                (x, y),
                (x2, y2),
                arrowstyle="-|>",
                mutation_scale=7,
                color=color,
                lw=1,
                shrinkA=0,
                shrinkB=0,
            )
        )

    def key(self, x, y, label, color, marker="o", ls="-", fill=None):
        if ls:
            self.line(x, y, x + 7, y, color, 1.15, ls)
        self.page.plot(
            [x + 3.5], [y], marker=marker, ms=4.2, mec=color, mfc=fill or color, mew=0.9, ls="none"
        )
        self.text(x + 8.8, y, label, 7.3, color)


def log_grid(ax):
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_minor_locator(NullLocator())
    ax.grid(True, axis="y", color=MIST, lw=0.65)
