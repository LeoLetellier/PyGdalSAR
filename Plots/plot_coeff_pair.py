#!/usr/bin/env python3
# -*- coding: utf-8 -*-
############################################
# Author        : Leo L
############################################

"""\
plot_dates.py
-------------

Usage: plot_dates.py <datefile> [--ncoeff=<n>] [--vmin=<vmin>] [--vmax=<vmax>] [--cpt=<cpt>] [--name=<name>] [--period=<d,d>] [--reverse]
       plot_dates.py  -h | --help

Options:
-h --help           Show this screen.
"""

import docopt
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from datetime import datetime
import matplotlib.dates as mdates
import cmcrameri.cm as cmc


def load_coeff_pair(file, ncoeffs):
    d1 = np.loadtxt(file, usecols=(0,), unpack=True, dtype=str)
    d1_dt = [datetime.strptime(d, "%Y%m%d") for d in d1]
    d2 = np.loadtxt(file, usecols=(1,), unpack=True, dtype=str)
    d2_dt = [datetime.strptime(d, "%Y%m%d") for d in d2]

    col = ncoeffs + 1
    coeffs = np.loadtxt(file, usecols=(col,), dtype=float)
    coeffs = np.atleast_1d(coeffs).ravel()

    return d1, d1_dt, d2, d2_dt, coeffs


def _in_period(d, mmdd_start, mmdd_end):
    """True if date d falls in the [mmdd_start, mmdd_end] window (handles year-wrap).
    Comparison is done on (month, day) tuples; both endpoints are inclusive."""
    # Normalise to (month, day) ints for unambiguous comparison
    s = (mmdd_start.month, mmdd_start.day)
    e = (mmdd_end.month,   mmdd_end.day)
    t = (d.month,          d.day)
    if s <= e:                      # normal range, e.g. Jun–Sep
        return s <= t <= e
    else:                           # year-wrap, e.g. Nov–Feb
        return t >= s or t <= e



def show_pair_coeff(d1_dt, d2_dt, coeff, cpt, vmin=None, vmax=None, period=None, reverse_period=False):
    """
    pimped by claude code sonnet for fancy indexing.
    period : list of two datetime objects with month/day only (year ignored),
             defining a recurring annual window to highlight on d2.
    """
    coeff = np.asarray(coeff, dtype=float).ravel()

    pairs = [(d1, d2, float(c))
             for d1, d2, c in zip(d1_dt, d2_dt, coeff) if d2 >= d1]

    unique_d1   = sorted(set(p[0] for p in pairs))
    unique_lags = sorted(set((p[1] - p[0]).days for p in pairs))

    d1_idx  = {d: j for j, d in enumerate(unique_d1)}
    lag_idx = {lg: i for i, lg in enumerate(unique_lags)}

    n_x, n_y = len(unique_d1), len(unique_lags)

    grid    = np.full((n_y, n_x), np.nan)
    d2_grid = np.empty((n_y, n_x), dtype=object)

    for d1, d2, c in pairs:
        lag = (d2 - d1).days
        i, j = lag_idx[lag], d1_idx[d1]
        grid[i, j]    = c
        d2_grid[i, j] = d2

    # --- colour limits ---
    if vmin is None and vmax is None:
        vmin, vmax = np.nanpercentile(grid, (1, 99))
    elif vmin is None:
        vmin = -vmax
    elif vmax is None:
        vmax = -vmin

    # --- figure ---
    fig, ax = plt.subplots(figsize=(max(8, min(16, n_x * 14 // 100)),
                                    max(4, min(10, n_y * 14 // 100))))

    im = ax.imshow(
        grid,
        cmap=cpt,
        aspect="auto",
        origin="lower",
        extent=[-0.5, n_x - 0.5, -0.5, n_y - 0.5],
        interpolation="nearest",
        vmin=vmin,
        vmax=vmax,
    )

    # --- X ticks ---
    date_range_days = (unique_d1[-1] - unique_d1[0]).days if n_x > 1 else 0
    if date_range_days > 365 * 2:
        date_fmt = "%Y"
    elif date_range_days > 60:
        date_fmt = "%b %Y"
    else:
        date_fmt = "%d %b"

    xtick_pos = [j for j in range(n_x)
                 if j == 0 or unique_d1[j].year != unique_d1[j - 1].year]
    ax.set_xticks(xtick_pos)
    ax.set_xticklabels([unique_d1[j].strftime(date_fmt) for j in xtick_pos],
                       rotation=45, ha="right")

    # --- Y ticks ---
    step_y = max(1, n_y // 10)
    ytick_pos = list(range(0, n_y, step_y))
    ax.set_yticks(ytick_pos)
    ax.set_yticklabels([f"{unique_lags[i]}d" for i in ytick_pos])

    # diagonal reference
    if 0 in lag_idx:
        ax.axhline(lag_idx[0], color="white", linewidth=1.2,
                   linestyle="--", alpha=0.7)

    # ------------------------------------------------------------------ #
    #  Period highlight                                                    #
    #  For each d1 column j, find which lag rows i have d2_grid[i,j]     #
    #  inside the requested seasonal window, then draw a rectangle per    #
    #  contiguous run of such rows.  One outline per column keeps the     #
    #  plot clean even with many columns.                                 #
    # ------------------------------------------------------------------ #
    if period is not None:
        mmdd_start, mmdd_end = period[0], period[1]

        # Boolean mask: True where d2 = d1 + lag falls inside the period window.
        # Computed from (d1, lag) directly so empty/NaN cells are still flagged
        # correctly — we don't rely on d2_grid being populated.
        from datetime import timedelta
        period_mask = np.zeros((n_y, n_x), dtype=bool)
        for j, d1 in enumerate(unique_d1):
            for i, lag in enumerate(unique_lags):
                d2_candidate = d1 + timedelta(days=lag)
                period_mask[i, j] = _in_period(d2_candidate, mmdd_start, mmdd_end) or _in_period(d1, mmdd_start, mmdd_end)
                if reverse_period:
                    period_mask[i, j] = not period_mask[i, j]

        # --- 1. Desaturate outside: grey semi-transparent overlay ---
        # Grey desaturation overlay: build an explicit RGBA array so every
        # cell maps 1-to-1 with the grid — no extent/alpha broadcast ambiguity
        overlay = np.zeros((n_y, n_x, 4), dtype=float)
        overlay[..., :3] = 0.5          # grey RGB
        overlay[..., 3]  = np.where(period_mask, 0.0, 0.55)   # alpha
        ax.imshow(
            overlay,
            aspect="auto", origin="lower",
            extent=[-0.5, n_x - 0.5, -0.5, n_y - 0.5],
            interpolation="nearest",
            zorder=2,
        )

        # --- 2. Contour boundary: single crisp outline around period region ---
        # contour on a float version of the mask; level=0.5 traces the boundary
        # contour uses cell-centre coordinates: pass explicit X,Y arrays
        # matching the integer pixel centres used by imshow
        cx = np.arange(n_x)
        cy = np.arange(n_y)
        ax.contour(
            cx, cy,
            period_mask.astype(float),
            levels=[0.5],
            colors=["white"],
            linewidths=[1.5],
            zorder=4,
        )

        ax.legend(handles=[
            mpatches.Patch(facecolor="white", edgecolor="white", linewidth=0.8,
                           label=f"period  {mmdd_start:%b %d} – {mmdd_end:%b %d}")
        ], loc="upper left", fontsize=9, framealpha=0.6)

    # --- colorbar ---
    cbar = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.035)
    cbar.set_label("Coefficient", fontsize=10)

    ax.set_xlabel("Date 1 (anchor)", fontsize=10)
    ax.set_ylabel("Lag  (days)",     fontsize=10)

    # --- pixel-accurate cursor ---
    def _format_coord(x, y):
        j = int(np.round(x))
        i = int(np.round(y))
        if 0 <= j < n_x and 0 <= i < n_y:
            val     = grid[i, j]
            d1      = unique_d1[j]
            d2      = d2_grid[i, j]
            val_str = f"{val:.4f}" if not np.isnan(val) else "NaN"
            d2_str  = d2.strftime("%Y-%m-%d") if d2 is not None else "–"
            return (f"Date1={d1.strftime('%Y-%m-%d')}   "
                    f"Date2={d2_str}   "
                    f"lag={unique_lags[i]}d   "
                    f"coeff={val_str}")
        return ""

    ax.format_coord = _format_coord
    plt.tight_layout()


if __name__ == "__main__":
    arguments = docopt.docopt(__doc__)

    file   = arguments["<datefile>"]
    ncoeff = int(arguments["--ncoeff"]) if arguments["--ncoeff"] is not None else 1
    vmin   = float(arguments["--vmin"]) if arguments["--vmin"]   is not None else None
    vmax   = float(arguments["--vmax"]) if arguments["--vmax"]   is not None else None
    cpt    = arguments["--cpt"]         if arguments["--cpt"]    is not None else cmc.hawaii
    name   = arguments["--name"]
    period = arguments["--period"]
    if period is not None:
        period = [datetime.strptime(k, "%m%d") for k in period.split(",", 2)]
    reverse_period = arguments["--reverse"]

    d1, d1_dt, d2, d2_dt, coeff = load_coeff_pair(file, ncoeff)

    show_pair_coeff(d1_dt, d2_dt, coeff, cpt=cpt, vmin=vmin, vmax=vmax, period=period, reverse_period=reverse_period)

    add_name = "" if name is None else f": {name}"
    plt.title("Heatcoeff" + add_name, fontsize=12, fontweight="bold")
    plt.show()