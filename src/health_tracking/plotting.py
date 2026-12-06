"""Shared matplotlib style for the notebooks: one palette, light grid, no chart junk."""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9a9a9a"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def apply_style() -> None:
    plt.rcParams.update({
        "figure.figsize": (10, 4), "figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.titlesize": 12,
        "axes.titleweight": "bold", "axes.titlecolor": TEXT, "axes.titlelocation": "left", "legend.frameon": False,
        "lines.linewidth": 2,
    })


def date_axis(ax) -> None:
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_minor_locator(mdates.WeekdayLocator(byweekday=0))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))


def context_bands(ax, daily: pd.DataFrame, flags=(("high_load", 0.10), ("sick", 0.28))) -> None:
    """Shade the periods from the context log, so a jump can be read against what was going on."""
    for flag, alpha in flags:
        on = daily[flag].astype(bool)
        starts = on.index[on & ~on.shift(1, fill_value=False)]
        ends = on.index[on & ~on.shift(-1, fill_value=False)]
        for a, b in zip(starts, ends):
            ax.axvspan(a - pd.Timedelta(hours=12), b + pd.Timedelta(hours=12), color=GREY, alpha=alpha, linewidth=0)
