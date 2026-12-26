"""One plain look for every chart: white ground, one typeface, thin lines, and colour only where it means something."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

from . import settings

INK, SOFT, FAINT, GRID = "#24244a", "#56567a", "#a3a3b9", "#e9e9f0"
BLUE, RED, GREEN, GOLD = "#6474e5", "#e06a50", "#2b9b88", "#b98a1f"  # checked for colour-blind readers, in this order
PALE = {BLUE: "#d5ddff", RED: "#ffd9c7", GREEN: "#d8efe4", GOLD: "#fff0c8", FAINT: "#ececf2"}
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#d5ddff", "#9aa6f0", "#6474e5", "#3a45a0", "#24244a"])
FIGURES = settings.REPORTS / "figures"


def use() -> None:
    for font in (Path(__file__).parent / "assets").glob("*.ttf"):
        font_manager.fontManager.addfont(font)
    mpl.rcParams.update({
        "font.family": "Archivo", "font.size": 11, "mathtext.fontset": "cm",
        "text.color": INK, "axes.labelcolor": SOFT, "axes.edgecolor": FAINT, "xtick.color": SOFT, "ytick.color": SOFT,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 6, "ytick.major.pad": 6,
        "axes.titlesize": 11.5, "axes.titleweight": 600, "axes.titlelocation": "left", "axes.titlepad": 10,
        "lines.linewidth": 2, "lines.solid_capstyle": "round", "lines.markersize": 6,
        "legend.frameon": False, "legend.fontsize": 10.5, "legend.labelcolor": INK,
        "axes.prop_cycle": mpl.cycler(color=[BLUE, RED, GREEN, GOLD]),
        "figure.dpi": 110, "figure.facecolor": "white", "savefig.facecolor": "white", "savefig.dpi": 200,
        "figure.constrained_layout.use": False,
    })  # fmt: skip


def figure(
    title: str,
    subtitle: str = "",
    size: tuple[float, float] = (9.5, 5.2),
    rows: int = 1,
    cols: int = 1,
    panel_titles: bool = False,
    **options,
):
    """A figure whose title says what it shows. Returns the figure and its axes."""
    fig, axes = plt.subplots(rows, cols, figsize=size, **options)
    lines = 1 + title.count("\n")
    height = size[1]
    top = height - 0.12
    fig.text(0.0, top / height, title, fontsize=16, fontweight=600, va="top", ha="left", linespacing=1.15)
    used = 0.12 + 0.29 * lines
    if subtitle:
        fig.text(
            0.0,
            (height - used - 0.06) / height,
            subtitle,
            fontsize=11,
            color=SOFT,
            va="top",
            ha="left",
            linespacing=1.35,
        )
        used += 0.06 + 0.23 * (1 + subtitle.count("\n"))
    fig.subplots_adjust(
        left=0.075,
        right=0.985,
        top=(height - used - (0.52 if panel_titles else 0.28)) / height,
        bottom=0.62 / height,
        wspace=0.28,
        hspace=0.45,
    )
    return fig, axes


def keep(fig, name: str) -> None:
    """Save the chart for the README and the website."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight", pad_inches=0.18)


def bare(ax, x: bool = False, y: bool = False) -> None:
    """Take away the axis lines and grids that aren't needed."""
    ax.grid(False)
    ax.grid(True, axis="x" if x else "y") if x != y else None
    ax.spines[["left", "bottom"]].set_visible(False)


def bars(ax, names, values, colours=BLUE, labels=None, height: float = 0.56) -> None:
    """Horizontal bars with the number at the tip."""
    place = np.arange(len(names))[::-1]
    ax.barh(place, values, height=height, color=colours)
    ax.set_yticks(place, names)
    for p, v, text in zip(place, values, labels or [f"{v:,.0f}" for v in values], strict=True):
        ax.annotate(text, (v, p), xytext=(6, 0), textcoords="offset points", va="center", fontsize=11, fontweight=600)
    bare(ax)
    ax.set_xticks([])
    ax.tick_params(axis="y", labelsize=11, labelcolor=INK)


def forest(ax, effects, colours=None, show=None) -> None:
    """Estimates as dots with their 95% ranges, one line each."""
    show = show or (lambda e: f"{e.estimate:+.2f}")
    for i, e in enumerate(effects):
        p, c = len(effects) - 1 - i, colours[i] if colours else BLUE
        ax.plot([e.low, e.high], [p, p], color=c, lw=2)
        ax.plot(e.estimate, p, "o", ms=9, color=c, mec="white", mew=1.6)
        ax.annotate(
            show(e),
            (e.high, p),
            xytext=(9, 0),
            textcoords="offset points",
            va="center",
            fontsize=11,
            fontweight=600,
            bbox={"fc": "white", "ec": "none", "pad": 1.5},
        )
    ax.axvline(0, color=FAINT, lw=1)
    ax.set_yticks(range(len(effects))[::-1], [e.name for e in effects])
    ax.set_ylim(-0.6, len(effects) - 0.4)
    ax.tick_params(axis="y", labelsize=11, labelcolor=INK)
    bare(ax, x=True)


# The file shortens many hub names. The big hubs get theirs back.
SHORT = {
    "Bangalore": "Bengaluru", "MAA": "Chennai", "Del": "Delhi", "FBD": "Faridabad", "GGN": "Gurgaon",
    "PNQ": "Pune", "CCU": "Kolkata", "Muzaffrpur": "Muzaffarpur", "Nelmngla": "Nelamangala",
    "Shamshbd": "Shamshabad", "Mehmdpur": "Mehmadpur", "Bomsndra": "Bommasandra", "KGAirprt": "Airport",
    "Mthurard": "Mathura Road", "Tathawde": "Tathawade", "Chndivli": "Chandivali", "Bbganj": "Bibiganj",
    "Trnsport": "Transport", "MilrGanj": "Millerganj", "Raiprvlg": "Raipur Village",
    "TgrniaRD": "Tigrania Road",
}  # fmt: skip


def hub_name(label: str) -> str:
    """'Bangalore_Nelmngla_H (Karnataka)' becomes 'Bengaluru Nelamangala'."""
    words = re.split(r"[_ ]+", str(label).split(" (")[0])
    if words == ["nan"]:
        return "Unnamed hub"
    words = [
        SHORT.get(w, w)
        for w in words
        if w not in {"Hub", "HUB", "DPC", "DPP", "PC", "Central"} and (len(w) > 2 or w == words[0])
    ] or words
    return re.sub(r"Sector0*(\d+)", r"Sector \1", " ".join(dict.fromkeys(words[:2])))


def india(
    ax,
    hubs: pd.DataFrame,
    flows: pd.DataFrame | None = None,
    size=None,
    colour=BLUE,
    line=FAINT,
    width=(0.3, 3.0),
    alpha=(0.12, 0.6),
) -> None:
    """The network as a map. The hubs themselves draw the country, so no border is needed."""
    where = hubs.set_index("hub")[["lon", "lat"]]
    if flows is not None:
        f = flows[flows.origin.isin(where.index) & flows.destination.isin(where.index)].sort_values("trucks")
        share = np.sqrt(f.trucks / f.trucks.max()).to_numpy()
        ends = np.stack([where.loc[f.origin].to_numpy(), where.loc[f.destination].to_numpy()], axis=1)
        rgba = np.tile(mpl.colors.to_rgba(line), (len(f), 1))
        rgba[:, 3] = alpha[0] + (alpha[1] - alpha[0]) * share
        ax.add_collection(
            LineCollection(
                ends, colors=rgba, linewidths=width[0] + (width[1] - width[0]) * share, capstyle="round", zorder=1
            )
        )
    ax.scatter(
        hubs.lon, hubs.lat, s=size if size is not None else 5, c=colour, linewidths=0.5, edgecolors="white", zorder=2
    )
    ax.set_aspect(1 / np.cos(np.radians(22)))
    ax.set_xlim(68.5, 97)
    ax.set_ylim(7.6, 33.6)
    ax.axis("off")


def name(ax, hubs: pd.DataFrame, places: dict[str, tuple], fontsize: float = 10) -> None:
    """Write a few hub names beside their dots. places: text -> (hub code, shift right, shift up)."""
    where = hubs.set_index("hub")
    for text, (hub, right, up) in places.items():
        ax.annotate(
            text,
            (where.lon[hub], where.lat[hub]),
            xytext=(right, up),
            textcoords="offset points",
            fontsize=fontsize,
            ha="left" if right >= 0 else "right",
            va="center",
            zorder=4,
        )
