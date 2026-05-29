#!/usr/bin/env python3
# -*- coding: utf-8 -*-
############################################
# Author        : Leo Letellier
############################################


"""\
3d_2_los.py
-----------

Project a 3D measurement into LOS (only projection, no inversion).

File should be provided as a 3d cube, with band1 being WE (eastwards), \
2 NS (southwards), 3 UD (downwards).

Angles are relative to the Line of Sight (not orbit...) in degrees

Usage: 3d_2_los.py <cube> <los_heading> <los_look_angle> --outfile=<o>
plot_dates.py  -h | --help

Options:
  -h, --help            Show this screen
  <cube>                Input file containing the measurements
  <los_heading>         Heading of the LoS in degrees
  <los_look_angle>      Look angle of the Los in degrees, between nadir and LoS
  --outfile=<o>         Outfile for result saving
"""

import docopt
import numpy as np
from osgeo import gdal

gdal.UseExceptions()


def open_gdal_cube(file):
    """ Open the raster as cube, will yield [band, ...]
    """
    ds = gdal.Open(file)
    data = ds.ReadAsArray()
    ndv = ds.GetRasterBand(1).GetNoDataValue()
    if ndv is not None:
        data = np.where(data==ndv, np.nan, data)
    return data


def save_gdal(data, outfile, template):
    """ Save the output while mirroring the input metadata
    """
    ds = gdal.Open(template)
    driver = gdal.GetDriverByName("GTiff")
    ds = driver.CreateCopy(outfile, ds)
    bd = ds.GetRasterBand(1)
    ndv = bd.GetNoDataValue()
    if ndv is not None:
        data = np.where(data==np.nan, ndv, data)
    bd.WriteArray(data)
    ds.FlushCache()


def los_2_vecproj(heading, look_angle):
    """ 3D unit vector of the LoS from angles
    """
    return np.array([
        - np.cos(heading) * np.sin(look_angle), # N > S
        np.sin(heading) * np.sin(look_angle), # W > E
        np.cos(look_angle) # U > D
    ])


def proj(cube, vec_proj):
    """ Project cube [b, N, M] with the projection vector into [N, M]
    """
    return np.einsum('kij,k->ij', cube, vec_proj)


if __name__ == "__main__":
    arguments = docopt.docopt(__doc__)
    file = arguments["<cube>"]
    los_heading = float(arguments["<los_heading>"])
    los_look_angle = float(arguments["<los_look_angle>"])
    outfile = arguments["--outfile"]

    cube = open_gdal_cube(file)
    print(f"Cube {file} opened")

    vec_proj = los_2_vecproj(np.deg2rad(los_heading), np.deg2rad(los_look_angle))
    print(f"Using LOS h:{los_heading} l:{los_look_angle} as vec: {vec_proj}")

    proj_data = proj(cube, vec_proj)
    print(f"Projected cube into los")

    save_gdal(proj_data, outfile, file)
    print(f"Saved data in {outfile}")
