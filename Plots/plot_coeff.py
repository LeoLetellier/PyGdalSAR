#!/usr/bin/env python3
# -*- coding: utf-8 -*-
############################################
# Author        : Leo L
############################################


"""\
plot_dates.py
-------------


Usage: plot_dates.py <datefile> [--ncoeffs=<n>] [--ref=<r>]
plot_dates.py  -h | --help

Options:
-h --help           Show this screen.
"""

import docopt
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import matplotlib.dates as mdates
import cmcrameri.cm as cmc


def load_coeff(file, ncoeffs):
    d = np.loadtxt(file, usecols=(0), unpack=True, dtype=str)
    d_dt = [datetime.strptime(d, "%Y%m%d") for d in d]
    coeffs = np.loadtxt(file, usecols=tuple(range(1, ncoeffs + 1)), dtype=float)
    if coeffs.ndim == 1:
        coeffs = np.array([coeffs])
    return d, d_dt, coeffs


def show_ts(d_dt, coeffs, ref=False):
    fig, axs = plt.subplots(1, len(coeffs))
    if type(axs) is not list:
        axs = [axs]

    for i, ax in enumerate(axs):
        ax.plot(d_dt, coeffs[i], "-o")
        ax.set_xlabel("Date")
        ax.set_ylabel(f"Coefficient {i + 1}")
        if ref is not None:
            ax.axhline(ref, color='k')


def show_yearly_ts(d_dt, coeffs, ref=False, cmap=cmc.navia):
    fig, axs = plt.subplots(1, len(coeffs))
    if type(axs) is not list:
        axs = [axs]
    d_dt_yearly = [d.replace(year=2000) for d in d_dt]
    unique_years = sorted(set(d.year for d in d_dt))
    colors = [cmap(i) for i in np.linspace(0, 1, len(unique_years))]

    for i, ax in enumerate(axs):
        # Extract year for each point in d_dt (original dates)
        years = [d.year for d in d_dt]
        for year in unique_years:
            # Filter indices where the year matches
            indices = [j for j, y in enumerate(years) if y == year]
            ax.scatter(
                [d_dt_yearly[j] for j in indices],
                [coeffs[i][j] for j in indices],
                color=colors[unique_years.index(year)],
                label=f'Year {year}'
            )
            ax.set_xlabel("Yearly Date")
            ax.set_ylabel(f"Coefficient {i + 1}")
        if ref is not None:
            ax.axhline(ref, color='k')
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
        ax.legend(title='Year', loc='best')


if __name__ == "__main__":
    arguments = docopt.docopt(__doc__)

    file = arguments["<datefile>"]
    ncoeffs = arguments["--ncoeffs"]
    ncoeffs = int(ncoeffs) if ncoeffs is not None else 1
    ref = float(arguments["--ref"]) if arguments["--ref"] is not None else None

    d, d_dt, coeffs = load_coeff(file, ncoeffs)

    show_ts(d_dt, coeffs, ref=ref)
    show_yearly_ts(d_dt, coeffs, ref=ref)
    plt.show()
