#!/usr/bin/env python3
# -*- coding: utf-8 -*-
############################################
# Author        : Leo L
############################################

"""\
display_coh_col.py
-------------

Usage: display_coh_col.py <folder> <outfile> [--ifg=<i>] --pref=<p> --suff=<s> [--crop=<c>] [--s=<s>]
display_coh_col.py  -h | --help

Options:
-h --help           Show this screen.
"""

import numpy as np
from osgeo import gdal
import matplotlib.pyplot as plt
import docopt
from tqdm import tqdm
from glob import glob
from os.path import join

gdal.UseExceptions()


def read_ifg_list(ifg_list):
    d1, d2 = np.loadtxt(ifg_list, usecols=(0, 1), unpack=True, dtype="str")
    return d1, d2


def search_target(d1, d2, pref, suff, folder):
    t = join(folder, f"int_{d1}_{d2}", f"{pref}{d1}-{d2}{suff}.int")
    return glob(t)[0]


def mean_amp(raster, crop=None):
    ds = gdal.Open(raster)
    band = ds.GetRasterBand(1)
    if crop is None:
        array = band.ReasAsArray()
    else:
        array = band.ReadAsArray(crop[0], crop[2], crop[1] - crop[0], crop[3] - crop[2])
    amp = np.absolute(array)
    return np.mean(amp)


if __name__ == "__main__":
    arguments = docopt.docopt(__doc__)
    folder = arguments["<folder>"]
    ifg = arguments["--ifg"] if arguments["--ifg"] is not None else "interf_pair.rsc"
    pref = arguments["--pref"]
    suff = arguments["--suff"]
    crop = arguments["--crop"]
    if crop is not None:
        crop = [int(k) for k in crop.split(",", 4)]
    outfile = arguments["<outfile>"]
    search_for = arguments["--s"]

    d1, d2 = read_ifg_list(ifg)
    means_col = np.zeros(shape=len(d1))
    means_coh = np.zeros(shape=len(d1))

    if search_for == "coh":
        search_for = "coh_"
    elif search_for == "col":
        search_for = "col_"
    else:
        raise ValueError

    for k in tqdm(range(len(d1))):
        t_col = search_target(d1[k], d2[k], pref + search_for, suff, folder)
        means_col[k] = mean_amp(t_col, crop=crop)

    np.savetxt(outfile, np.column_stack([d1, d2, means_col]), '%s')
    print(f"Saved: {outfile}")
