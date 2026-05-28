#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Model coefficient estimation and removal for wrapped interferograms

Usage:
    flatten_stack.py estimate <phase_filt> <model> [--outfile=<outfile>] [--nreg=<nreg>] [--thresh_amp=<float>] [--thresh_cohreg=<float>] [--thresh_model=<float>] [--mask_center] [--thresh_std_model=<float>] [--thresh_min_pixel=<int>] [--cyclmax=<float>] [--plot_reg] [--plot] [--weightmedian] [--method=<name>] [--eps=<value>] [-v | --verbose] [--crop=<c>] [--thresh_expcoh=<t>]
    flatten_stack.py add <unwrapped> <model> --coeff=<coeff> [--outfile=<outfile>] [-v | --verbose]
    flatten_stack.py remove <phase> <model> --coeff=<coeff> [--outfile=<outfile>] [-v | --verbose]
    flatten_stack.py 2model <phase> <phase_filt> <model1> <model2> [--outfile=<outfile>] [--nreg=<float>] [--thresh_amp=<float>] [--thresh_cohreg=<float>] [--thresh_model=<float>] [--mask_center] [--thresh_std_model=<float>] [--thresh_model2=<float>] [--mask_center2] [--thresh_std_model2=<float>] [--thresh_min_pixel=<int>] [--cyclmax=<float>] [--plot] [--plot_reg] [--eps=<value>] [-v | --verbose] [--crop=<crop>]
    flatten_stack.py <phase> <phase_filt> <model> [--outfile=<outfile>] [--model2=<model>] [--nreg=<float>] [--thresh_amp=<float>] [--thresh_cohreg=<float>] [--thresh_model=<float>] [--mask_center] [--thresh_std_model=<float>] [--thresh_min_pixel=<int>] [--cyclmax=<float>] [--plot] [--plot_reg] [--weightmedian] [--eps=<value>] [-v | --verbose] [--thresh_model2=<float>] [--mask_center2] [--thresh_std_model2=<float>] [--crop=<crop>] [--thresh_expcoh=<t>] [--col]
    flatten_stack.py -h | --help

Options:
  -h --help           Display command details
  -v --verbose
  phase               None filtered interferogram (.int)       
  phase_filt          Filtered interferogram (.int)
  model               Model for the propotionality estimation (.r4)
  outfile             Outfile name
  nreg                Number of region in range, put 1 for 1 global region (default: 28)
  thresh_amp          Minimal value of amplitude for pixel selection (default: 0.1)
  thresh_cohreg       Minimal value of coherence for region selection (default: 0.2) 
  thresh_model        Minimal value of model for pixel selection (default: 0.4)
  mask_center         Mask asb(model) < thresh_model insted of model < thresh_model
  thresh_model2       Minimal value for model2 pixel selection (default: 0.4)
  mask_center2         Mask asb(model2) < thresh_model insted of model2 < thresh_model
  thresh_std_model    Minimal standard deviation within a window for estimation (default: 0.3)
  thresh_std_model2   Minimal standard deviation for model2 in a window (default: 0.3)
  thresh_min_pixel    Minimal percent of pixel per windows for estimation (default: 10)
  cyclmax             Maximum number of phase cycle (default: 5)
  plot                plot intermediate results
  plot_reg            plot each phase model relation per region
  weightmedian        if yes do a weighted median based on the increase of coherence before and after removing the model
  eps                 Minimal value of initial coherence to select a region before weightmedian (default: 0.3)
  method              Choose the minimisation method used: Grid search (gs), minimize (mini) (default: scipy.optimize.minimize)
"""

import numpy as np
import matplotlib.pyplot as plt
# from scipy.optimize import least_squares
from osgeo import gdal
# from numba import jit
import docopt
import sys
import os
from scipy.fftpack import dst
from scipy.optimize import minimize
import logging
import shutil
gdal.UseExceptions()

logger = logging.getLogger(__name__)


def plot_reg_model1(model1_region,phi_filt_region, list_coeff, list_coh, i, j):
    plt.figure(figsize=(5, 3))
    plt.scatter(np.angle(np.exp(1j*model1_region)), np.angle(np.exp(1j*phi_filt_region)), s=0.1, c='k', alpha=0.05, label="Data", rasterized=True)
    
    x_fit = np.linspace(np.nanmin(np.angle(np.exp(1j*model1_region))), np.nanmax(np.angle(np.exp(1j*model1_region))), 100)
    y_fit = np.angle(np.exp(1j*coeff*x_fit))

    x = np.angle(np.exp(1j*model1_region))
    y = np.angle(np.exp(1j*phi_filt_region))

    y_fit2 = np.angle(np.exp(1j*coeff*model1_region))
    cst =  np.nanmean(y - y_fit2)

    plt.plot(x_fit, y_fit + cst, 'r-', lw=2, label=f"Fit: coeff={list_coeff[i,j]:.3f}, coh={list_coh[i,j]:.3f}")
    plt.xlabel("Model")
    plt.ylabel("Phase filtered")
    plt.legend()
    plt.title(f"Window ({i}, {j})")
    plt.grid(True, ls='--', alpha=0.4)
    plt.tight_layout()
    plt.show()


def plot_reg_model2(alpha, model1_region, beta, model2_region, phi_filt_region, i, j):
    try:
        plt.figure(figsize=(5, 3))
        x = np.angle(np.exp(1j * (alpha * model1_region + beta * model2_region)))
        y = np.angle(np.exp(1j * phi_filt_region))
        plt.scatter(x, y, s=0.5, c='k', alpha=0.05, rasterized=True)
        plt.xlabel("Combined model angle")
        plt.ylabel("Phase filtered")
        plt.title(f"Window ({i}, {j})")
        plt.grid(True, ls='--', alpha=0.4)
        plt.tight_layout()
        plt.show()
    except Exception:
        pass


def plot_final(list_coeff, list_coh, model1_copy, plot):
    fig, axes = plt.subplots(1, 3, figsize=(14, 5)) 

    # Coefficients
    im1 = axes[0].imshow(list_coeff, cmap='RdBu_r', vmin=-cyclmax, vmax=cyclmax)
    axes[0].set_title('Coefficients')
    axes[0].axis('off')
    plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)

    # Coherence
    im2 = axes[1].imshow(list_coh, cmap='viridis')
    axes[1].set_title('Coherence')
    axes[1].axis('off')
    plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)

    # Model
    im3 = axes[2].imshow(model1_copy, cmap='RdBu_r',
                         vmin=np.nanpercentile(model1_copy, 2),
                         vmax=np.nanpercentile(model1_copy, 98))
    axes[2].set_title('Model')
    axes[2].axis('off')
    plt.colorbar(im3, ax=axes[2], fraction=0.046, pad=0.04)

    plt.tight_layout()
    fig.savefig('coefficients_flatmodel.png', format='PNG', dpi=150)
    if plot:
        plt.show()


def open_gdal(file, band=1, supp_ndv=None, complex=False, crop=None):
    """
    Use GDAL to open band as real value or complex interferogram.
    Returns (data, Xsize, Ysize)
    If complex=True: data = [amplitude, phase]
    """
    print('-----')
    print(file)
    if not os.path.isfile(file):
        raise FileNotFoundError('File does not exists: {}'.format(file))
    ds = gdal.Open(file)

    print('dims', ds.RasterXSize, ds.RasterYSize, ds.RasterCount)
    band = ds.GetRasterBand(band)
    ndv = band.GetNoDataValue()
    if crop is not None:
        data = band.ReadAsArray(crop[0], crop[2], crop[1] - crop[0], crop[3] - crop[2])
    else:
        data = band.ReadAsArray()
    Xsize = ds.RasterXSize
    Ysize = ds.RasterYSize
    if complex:
        amp = np.absolute(data)
        phi = np.angle(data)
        data = [amp, phi]
        ndv = 0.0
        if ndv is not None and ndv != np.nan:
            amp[amp==ndv] = np.nan
            phi[phi==ndv] = np.nan
        if supp_ndv is not None and supp_ndv != np.nan:
            amp[amp==supp_ndv] = np.nan
            phi[phi==supp_ndv] = np.nan
    else:
        if ndv is not None and ndv != np.nan:
            data[data==ndv] = np.nan
        if supp_ndv is not None and supp_ndv != np.nan:
            data[data==supp_ndv] = np.nan
    return data, Xsize, Ysize


def save_gdal(outfile, data, template=None, band=1, alt_ndv=None, roi_pac=True):
    """
    Create a new raster with same dims as the template or overwrite if exists.
    If data contains complex values (complex dtype), will write magnitude/phase splitted is not implemented.
    We assume template is a complex ROI_PAC-like stack when writing complex arrays.
    """

    if "." in outfile:
        final_outfile = outfile
    else:
        if template is None:
            raise RuntimeError("Template required when outfile has no extension")
        pos_rlks = template.rfind('rlks')
        pos_underscore = template.rfind('_', 0, pos_rlks)
        final_outfile = template[:pos_underscore+1] + outfile + '_' + template[pos_underscore+1:]


    # Create dataset
    ds_template = gdal.Open(template)
    driver = gdal.GetDriverByName("ROI_PAC" if roi_pac else "GTiff")
    ds = driver.CreateCopy(final_outfile, ds_template)

    band_obj = ds.GetRasterBand(band)
    ndv = alt_ndv if alt_ndv is not None else band_obj.GetNoDataValue()
    if ndv is not None:
        band_obj.SetNoDataValue(ndv)
        data = np.where(np.isnan(data), ndv, data)

    band_obj.WriteArray(data)
    ds.FlushCache()
    print(template, final_outfile)
    print("copy rsc:", template + '.rsc', "to", final_outfile + '.rsc')
    if os.path.exists(final_outfile + '.rsc'):
        os.remove(final_outfile + '.rsc')
    shutil.copyfile(template + '.rsc', final_outfile + '.rsc')

    print("save:", final_outfile)


def former_flatten_stack(phase, phase_filt, model1, model2=None, **kwargs):
    """
    Remove a pattern from a wrapped signal, as in flatten_stack.f from NSBAS
    """
    if model2 is not None:
        print(phase_filt)
        coeffs = estimate_coeff2([phase_filt[0][crop[2]:crop[3], crop[0]:crop[1]], phase_filt[1][crop[2]:crop[3], crop[0]:crop[1]]], model1[crop[2]:crop[3], crop[0]:crop[1]], model2[crop[2]:crop[3], crop[0]:crop[1]], **kwargs)
    else:
        coeffs = estimate_coeff(phase_filt, model1, **kwargs)

    if model2 is None:
        alpha = float(coeffs)
        beta = None
        nomodel_phifilt = remove_model_single(phase_filt[1], model1, alpha)
        nomodel_phi = remove_model_single(phase[1], model1, alpha)
    else:
        alpha, beta = coeffs
        nomodel_phifilt = remove_model_double(phase_filt[1], model1, model2, alpha, beta)
        nomodel_phi = remove_model_double(phase[1], model1, model2, alpha, beta)

    nomodel_phifilt[np.isnan(nomodel_phifilt)] = 0.0
    nomodel_phi[np.isnan(nomodel_phi)] = 0.0
    phase_filt[0][np.isnan(phase_filt[0])] = 0.0
    phase[0][np.isnan(phase[0])] = 0.0

    complex_nomodel_phifilt = phase_filt[0] * np.exp(1j*nomodel_phifilt)
    complex_nomodel_phi = phase[0] * np.exp(1j*nomodel_phi)

    try:
            fig, axes = plt.subplots(1, 3, figsize=(12, 5))
            im0 = axes[0].imshow(phase_filt[1], cmap='twilight')
            axes[0].set_title('phase_filt (orig)')
            plt.colorbar(im0, ax=axes[0])
            im1 = axes[1].imshow(nomodel_phifilt, cmap='twilight')
            axes[1].set_title('phase_filt (corrected)')
            plt.colorbar(im1, ax=axes[1])
            model = alpha * model1 if model2 is None else alpha * model1 + beta * model2
            im2 = axes[2].imshow(model, cmap='RdBu_r', vmin=np.nanpercentile(model, 2), vmax=np.nanpercentile(model, 98))
            # if model2 is None:
            #     im2 = axes[2].imshow(model1, cmap='RdBu_r', vmin=np.nanpercentile(model1, 2), vmax=np.nanpercentile(model1, 98))
            # else:
            #     im2 = axes[2].imshow(model1 + 0.0, cmap='RdBu_r', vmin=np.nanpercentile(model1, 2), vmax=np.nanpercentile(model1, 98))
            axes[2].set_title('Model')
            plt.colorbar(im2, ax=axes[2])
            fig.savefig('flatten_model.png', format='PNG', dpi=150)
            plt.tight_layout()
            if kwargs.get('plot', False):
                plt.show()
    except Exception:
            pass
    
    print('')
    if np.all(np.isnan(coeffs)):
        print("no solution found")
        save_gdal(kwargs['outfile'], phase_filt, template=arguments["<phase_filt>"])
        save_gdal(kwargs['outfile'], phase, template=arguments["<phase>"])
    else:
        save_gdal(kwargs['outfile'], complex_nomodel_phifilt, template=arguments["<phase_filt>"])
        save_gdal(kwargs['outfile'], complex_nomodel_phi, template=arguments["<phase>"])

    pos_rlks = arguments["<phase_filt>"].rfind('rlks')
    pos_underscore = arguments["<phase_filt>"].rfind('_', 0, pos_rlks)
    outfile = arguments["<phase_filt>"][:pos_underscore+1] + kwargs['outfile'] + '_' + arguments["<phase_filt>"][pos_underscore+1:]

    dates = next(part for part in outfile.split('_') if '-' in part)
    if kwargs['outfile'] != 'nomodel':
        dates = dates + '_' + kwargs['outfile']
    with open(f"{dates}.stack", 'w') as f:
        if beta is not None:
            f.write(f"{alpha:.10f} {beta:.10f}\n")
        else:
            f.write(f"{alpha:.10f}\n")


def estimate_coeff2(phase_filt, model1, model2, **kwargs) -> float:
    print("Estimate 2 coeffs with", kwargs)
    amp_filt = np.copy(phase_filt[0])
    phi_filt = np.copy(phase_filt[1])
    model1_copy = np.copy(model1)
    model2_copy = np.copy(model2)

    if not kwargs["mask_center"] and not kwargs["mask_center2"]:
        index = (np.isnan(amp_filt) | np.isnan(phi_filt)| np.isnan(model1_copy) | np.isnan(model2_copy) | (amp_filt < kwargs['thresh_amp']) | ((model1_copy < kwargs['thresh_model']) & (model2_copy < kwargs['thresh_model2'])))
    else:
        cond1 = np.abs(model1_copy) < kwargs['thresh_model'] if kwargs["mask_center"] else model1_copy < kwargs['thresh_model']
        cond2 = np.abs(model2_copy) < kwargs['thresh_model2'] if kwargs["mask_center2"] else model2_copy < kwargs['thresh_model2']
        index = (np.isnan(amp_filt) | np.isnan(phi_filt)| np.isnan(model1_copy) | np.isnan(model2_copy) | (amp_filt < kwargs['thresh_amp']) | (cond1 & cond2))

    amp_filt[index] = np.nan
    phi_filt[index] = np.nan
    model1_copy[index] = np.nan
    model2_copy[index] = np.nan

    nreg = kwargs["nreg"]
    print('---')
    print('Number of region :', nreg)
    if nreg != 1:
        amp_filt = reg_pad(amp_filt, nreg)
        phi_filt = reg_pad(phi_filt, nreg)
        model1_split = reg_pad(model1_copy, nreg)
        model2_split = reg_pad(model2_copy, nreg)
    else:
        amp_filt = np.array([[amp_filt]])
        phi_filt = np.array([[phi_filt]])
        model1_split = np.array([[model1_copy]])
        model2_split = np.array([[model2_copy]])
        # kwargs['thresh_cohreg'] = 0.0

    cyclmax = kwargs['cyclmax']
    ny = model1_split.shape[0]
    nx = model1_split.shape[1]

    list_coh = np.full((ny, nx), np.nan)
    list_model_mean = np.full((ny, nx), np.nan)
    if model2 is None:
        list_coeff = np.full((ny, nx), np.nan)
    else:
        list_alpha = np.full((ny, nx), np.nan)
        list_beta = np.full((ny, nx), np.nan)

    if kwargs['weightmedian']:
        list_coh_initial = np.full((ny, nx), np.nan)

    print('\nStarting maximisation')
    for i in range(ny):     
        for j in range(nx):
            # for each region
            phi_filt_region = phi_filt[i,j]
            model1_region = model1_split[i,j]
            model2_region = model2_split[i, j]

            # if np.all(model1_region[~np.isnan(model1_region)] == 0) and np.all(model2_region[~np.isnan(model2_region)] == 0):
            #     print("all zeros, skip")
            #     continue

            if kwargs['weightmedian']:
                if len(phi_filt_region) > 0 and not np.all(np.isnan(phi_filt_region)):
                    list_coh_initial[i,j] = np.abs(np.nanmean(np.exp(1j * phi_filt_region)))
                else:
                    list_coh_initial[i,j] = np.nan

            # #kwargs['thresh_std_model1'] = 0.0
            # if np.count_nonzero(~np.isnan(phi_filt_region)) < kwargs['thresh_min_pixel']:
            #     # print("skip not enough px", i, j)
            #     continue
            # elif np.nanstd(model1_region) < kwargs['thresh_std_model']:
            #     # print("skip not enough std", i, j)
            #     continue
            #kwargs['thresh_std_model2'] = 0.0
            # if np.nanstd(model2_region) < kwargs['thresh_std_model2']:
            #     continue
            
            if method == 'mini':
                print("mini mini")
                alpha = np.nan
                beta = np.nan
                model1_region = np.nan_to_num(model1_region)
                model2_region = np.nan_to_num(model2_region)
                # plt.figure()
                # plt.imshow(phi_filt_region)
                # plt.figure()
                # plt.imshow(model1_region, vmin=0, vmax=1)
                # plt.figure()
                # plt.imshow(model2_region, vmin=0, vmax=1)
                # plt.show()

                sparse_a = np.arange(-cyclmax, cyclmax, 2 * cyclmax / 15)
                sparse_b = np.arange(-cyclmax, cyclmax, 2 * cyclmax / 15)
                sparse_col = np.zeros(shape=(len(sparse_a), len(sparse_b)))
                sparse_col_med = []
                for k in range(len(sparse_a)):
                    for l in range(len(sparse_b)):
                        # print(k, l)
                        # x axis is second dimension of np array
                        col = colinearity(phi_filt_region - sparse_a[l] * model1_region - sparse_b[k] * model2_region)
                        sparse_col[k, l] = np.nanmean(col)
                        sparse_col_med.append(np.nanmedian(col))
                idx = np.argmax(sparse_col)
                id_b, id_a = np.unravel_index(idx, sparse_col.shape)
                print("begining as ", sparse_a[id_a], sparse_b[id_b])
                if kwargs['plot']:
                    plt.figure()
                    plt.imshow(sparse_col, extent=[sparse_a[0], sparse_a[-1], sparse_b[-1], sparse_b[0]])
                    plt.xlabel("alpha")
                    plt.ylabel("beta")
                    plt.colorbar()
                    plt.legend()
                    plt.show()
                    
                if np.allclose(model1_region, 0):
                    if np.allclose(model2_region, 0):
                        print("not enough data")
                        continue
                    # print(">>2 only")
                    res = minimize(misfit_single_col, x0=[sparse_b[id_b]], args=(phi_filt_region, model2_region),
                                bounds=[(-cyclmax, cyclmax)], method="Nelder-Mead")
                    beta = res.x[0]
                elif np.allclose(model2_region, 0):
                    # print(">>1 only")
                    res = minimize(misfit_single_col, x0=[sparse_a[id_a]], args=(phi_filt_region, model1_region),
                                bounds=[(-cyclmax, cyclmax)], method="Nelder-Mead")
                    alpha = res.x[0]
                else:
                    # print("both")
                    # print("cyclmax", cyclmax)
                    # print("init 0", misfit_double([0.0, 0.0], phi_filt_region, model1_region, model2_region))
                    # print("init 0.1", misfit_double([0.1, 0.1], phi_filt_region, model1_region, model2_region))
                    # print("init 1", misfit_double([1, 1], phi_filt_region, model1_region, model2_region))
                    # print("init -1", misfit_double([-1, -1], phi_filt_region, model1_region, model2_region))
                    res = minimize(misfit_double_col, x0=[sparse_a[id_a], sparse_b[id_b]], args=(phi_filt_region, model1_region, model2_region),
                                bounds=[(-cyclmax, cyclmax), (-cyclmax, cyclmax)], method="Nelder-Mead")
                    alpha = float(res.x[0])
                    beta = float(res.x[1])
                
                if kwargs['plot']:
                        plt.figure()
                        before = colinearity(phi_filt_region)
                        total = res.x[0] * model1_region + res.x[1] * model2_region
                        after = colinearity(np.angle(np.exp(1j * (phi_filt_region) * np.exp(-1j * total))))
                        plt.imshow(before)
                        plt.colorbar()
                        plt.figure()
                        plt.imshow(after)
                        plt.colorbar()
                        plt.figure()
                        evol = after - before
                        vminmax = np.nanpercentile(np.abs(evol), 95)
                        plt.imshow(evol, cmap="RdBu_r", vmin=-vminmax, vmax=vminmax)
                        plt.colorbar()
                        plt.show()
                # print(res, alpha, beta)
                # print()
                coh = np.abs(np.nanmean(np.exp(1j * phi_filt_region) * np.exp(-1j * (alpha * model1_region + beta * model2_region))))
                list_alpha[i, j] = alpha
                list_beta[i, j] = beta
                if coh > kwargs['thresh_cohreg']:
                    list_alpha[i, j] = alpha
                    list_beta[i, j] = beta
                    list_coh[i, j] = coh
                    list_model_mean[i, j] = np.nanmean(model1_region)

                if kwargs['plot_reg']:
                    plot_reg_model2(alpha, model1_region, beta, model2_region, phi_filt_region, i, j)
            
            if method == "gs":
                cs = np.linspace(-cyclmax, cyclmax, kwargs.get('n_gs', 50))
                cohs = []
                for c in cs:
                    coh = np.abs(np.nanmean(np.exp(1j * phi_filt_region) * np.exp(-1j * (c * model1_region))))
                    cohs.append(coh)

                cohs = np.array(cohs)
                idx = np.nanargmax(cohs)
                coeff = cs[idx]
                coh = cohs[idx]

                if coh > kwargs['thresh_cohreg']:
                    list_coeff[i, j] = coeff
                    list_coh[i, j] = coh

                if kwargs['plot_reg']:
                    #plot_reg_model1(model1_region, phi_filt_region, list_coeff, list_coh, i, j)
                    plt.figure(figsize=(6, 4))
                    plt.plot(cs, cohs, lw=1)
                    plt.axvline(coeff, linestyle='--', label=f'c = {coeff:.3f}')
                    plt.axhline(coh, linestyle=':', label=f'coh = {coh:.3f}')

                    plt.xlabel('Coefficient c')
                    plt.ylabel('Cohérence')
                    plt.title(f'Grid search – pixel ({i},{j})')
                    plt.legend()
                    plt.tight_layout()
                    plt.show()

    valid_alpha = list_alpha[~np.isnan(list_alpha)]
    valid_beta  = list_beta[~np.isnan(list_beta)]

    print("alpha (valid):", valid_alpha)
    print("beta  (valid):",  valid_beta)

    alpha_med = np.median(valid_alpha)
    beta_med  = np.median(valid_beta)
    print(f'--> coeff median: alpha={alpha_med:.3f}, beta={beta_med:.3f}')

    # === PLOTS ==========================================================
    if kwargs['plot']:
        fig, axes = plt.subplots(2, 5, figsize=(15, 10))

        # === MAPS ===
        im0 = axes[0, 0].imshow(list_alpha, cmap='RdBu_r',
                                vmin=-cyclmax, vmax=cyclmax)
        axes[0, 0].set_title("Alpha")
        axes[0, 0].axis('off')
        plt.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.04)

        im1 = axes[0, 1].imshow(list_beta, cmap='RdBu_r',
                                vmin=-cyclmax, vmax=cyclmax)
        axes[0, 1].set_title("Beta")
        axes[0, 1].axis('off')
        plt.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)

        im2 = axes[0, 2].imshow(list_coh, cmap='viridis')
        axes[0, 2].set_title("Coherence")
        axes[0, 2].axis('off')
        plt.colorbar(im2, ax=axes[0, 2], fraction=0.046, pad=0.04)

        im3 = axes[0, 3].imshow(model1_copy, cmap='RdBu_r',
                                vmin=np.nanpercentile(model1_copy, 2),
                                vmax=np.nanpercentile(model1_copy, 98))
        axes[0, 3].set_title("Model 1")
        axes[0, 3].axis('off')
        plt.colorbar(im3, ax=axes[0, 3], fraction=0.046, pad=0.04)

        im4 = axes[0, 4].imshow(model2_copy, cmap='RdBu_r',
                                vmin=np.nanpercentile(model2_copy, 2),
                                vmax=np.nanpercentile(model2_copy, 98))
        axes[0, 4].set_title("Model 2")
        axes[0, 4].axis('off')
        plt.colorbar(im4, ax=axes[0, 4], fraction=0.046, pad=0.04)

        # === SCATTER ===
        x = model1_split.ravel()
        y = list_coh.ravel()
        mask = np.isfinite(x) & np.isfinite(y)

        # axes[1, 0].scatter(x[mask], y[mask], s=5, alpha=0.5)
        # axes[1, 0].set_xlabel('Model 1')
        # axes[1, 0].set_ylabel('Coherence')
        # axes[1, 0].set_title('Coherence vs Model 1')
        # axes[1, 0].grid(alpha=0.3)

        plt.tight_layout()
        plt.show()

    return alpha_med, beta_med


def estimate_coeff(phase_filt, model, **kwargs) -> float:
    """
    Estimate coefficient(s) by maximizing coherence (minimizing misfit).
    """
    print("Estimate coeff with", kwargs)

    if kwargs["crop"] is None:
        crop = [0, phase_filt[0].shape[1], 0, phase_filt[0].shape[0]]
    else:
        crop = kwargs['crop']
        
    amp_filt = np.copy(phase_filt[0][crop[2]:crop[3], crop[0]:crop[1]])
    phi_filt = np.copy(phase_filt[1][crop[2]:crop[3], crop[0]:crop[1]])
    model_copy = np.copy(model[crop[2]:crop[3], crop[0]:crop[1]])
    
    
    if not kwargs["mask_center"]:
        index = (np.isnan(amp_filt) | np.isnan(phi_filt)| np.isnan(model_copy) | (amp_filt < kwargs['thresh_amp']) | (model_copy < kwargs['thresh_model']))
    else:
        index = (np.isnan(amp_filt) | np.isnan(phi_filt)| np.isnan(model_copy) | (amp_filt < kwargs['thresh_amp']) | (np.abs(model_copy) < kwargs['thresh_model']))

    if not kwargs["mask_center"]:
        index = (np.isnan(amp_filt) | np.isnan(phi_filt) | (amp_filt < kwargs['thresh_amp']))
    else:
        index = (np.isnan(amp_filt) | np.isnan(phi_filt) | (amp_filt < kwargs['thresh_amp']))
    
    amp_filt[index] = np.nan
    phi_filt[index] = np.nan
    model_copy[index] = np.nan

    ## Creation of sub-area
    nreg = kwargs["nreg"]
    print('---')
    print('Number of region :', nreg)
    if nreg != 1:
        amp_filt = reg_pad(amp_filt, nreg)
        phi_filt = reg_pad(phi_filt, nreg)
        model1_split = reg_pad(model_copy, nreg)
    else:
        amp_filt = np.array([[amp_filt]])
        phi_filt = np.array([[phi_filt]])
        model1_split = np.array([[model_copy]])
        kwargs['thresh_cohreg'] = 0.0
    print("region done")

    # Initialisation
    cyclmax = kwargs['cyclmax']
    ny = model1_split.shape[0]
    nx = model1_split.shape[1]

    list_coh = np.full((ny, nx), np.nan)
    list_model_mean = np.full((ny, nx), np.nan)
    list_coeff = np.full((ny, nx), np.nan)
    
    if kwargs['weightmedian']:
        list_coh_initial = np.full((ny, nx), np.nan)

    print('\nStarting maximisation')
    for i in range(ny):     
        for j in range(nx):
            phi_filt_region = phi_filt[i,j]
            model_region = model1_split[i,j]
            if np.all(model_region[~np.isnan(model_region)] == 0):
                print("all zeros, skip")
                continue

            print("Filtered phase")
            print("Min, Max, % :", np.nanmin(phi_filt_region), np.nanmax(phi_filt_region), np.count_nonzero(~np.isnan(phi_filt_region)) / phi_filt_region.size)
            print("Mean, Med, std :", np.nanmean(phi_filt_region), np.nanmedian(phi_filt_region), np.nanstd(phi_filt_region))

            print("Model")
            print("Min, Max, % :", np.nanmin(model_region), np.nanmax(model_region), np.count_nonzero(~np.isnan(model_region)) / model_region.size)
            print("Mean, Med, std :", np.nanmean(model_region), np.nanmedian(model_region), np.nanstd(model_region))

            initial_coh = np.abs(np.nanmean(np.exp(1j * phi_filt_region)))

            if kwargs['weightmedian']:
                if len(phi_filt_region) > 0 and not np.all(np.isnan(phi_filt_region)):
                    list_coh_initial[i,j] = np.abs(np.nanmean(np.exp(1j * phi_filt_region)))
                else:
                    list_coh_initial[i,j] = np.nan
            
            # if kwargs['thresh_min_pixel'] >= 1:
            #     if np.count_nonzero(~np.isnan(phi_filt_region)) < kwargs['thresh_min_pixel']:
            #         print("skip not enough nb px", i, j)
            #         continue
            # else:
            #     print(np.count_nonzero(~np.isnan(phi_filt_region)))
            #     print(phi_filt_region.size)
            #     if np.count_nonzero(~np.isnan(phi_filt_region)) / phi_filt_region.size < kwargs['thresh_min_pixel']:
            #         print("skip not enough % px", i, j)
            #         continue
            # if np.nanstd(model_region) < kwargs['thresh_std_model']:
            #     print(np.nanstd(model_region))
            #     print("skip not enough std", i, j)
            #     continue
            
            if method == 'mini':
                print("mini mini")
                model_region = np.nan_to_num(model_region)
                if use_col:
                    sparse_sol = np.arange(-cyclmax, cyclmax, 2 * cyclmax / 250)
                    sparse_col = []
                    sparse_col_med = []
                    for k in sparse_sol:
                        col = colinearity(np.angle(np.exp(1j * phi_filt_region) * np.exp(-1j * (k * model_region))))
                        print(k, np.nanmean(col))
                        sparse_col.append(np.nanmean(col))
                        sparse_col_med.append(np.nanmedian(col))
                    idx = np.argmax(sparse_col)
                    print("begining as ", sparse_sol[idx])

                    alpha = sparse_sol[idx]
                    alpha_2pi = alpha + 2*np.pi
                    print("alpha", alpha, misfit_single_col([alpha], phi_filt_region, model_region))
                    print("alpha 2pi", alpha_2pi, misfit_single_col([alpha_2pi], phi_filt_region, model_region))

                    if kwargs['plot']:
                        plt.figure()
                        plt.scatter(sparse_sol, sparse_col)
                        plt.xlabel("alpha")
                        plt.ylabel("colinearity")
                        plt.figure()
                        plt.scatter(sparse_sol, sparse_col_med, label="median")
                        plt.legend()
                        plt.figure()

                    res = minimize(misfit_single_col, x0=[sparse_sol[idx]], args=(phi_filt_region, model_region), 
                            bounds=[(-cyclmax, cyclmax)], method="Nelder-Mead")


                    if kwargs['plot']:
                        plt.figure()
                        before = colinearity(phi_filt_region)
                        after = colinearity(np.angle(np.exp(1j * phi_filt_region) * np.exp(-1j * (res.x[0] * model_region))))
                        plt.imshow(before)
                        plt.colorbar()
                        plt.figure()
                        plt.imshow(after)
                        plt.colorbar()
                        plt.figure()
                        evol = after - before
                        vminmax = np.nanpercentile(np.abs(evol), 99.8)
                        plt.imshow(evol, cmap="RdBu_r", vmin=-vminmax, vmax=vminmax)
                        plt.colorbar()
                        plt.show()
                else:
                    sparse_sol = np.arange(-cyclmax, cyclmax, 2 * cyclmax / 50)
                    sparse_col = []
                    for k in sparse_sol:
                        col =  np.abs(np.nanmean(np.exp(1j * phi_filt_region) * np.exp(-1j * (k * model_region))))
                        sparse_col.append(col)
                    idx = np.argmax(sparse_col)
                    print("begining as ", sparse_sol[idx])
                    # plt.figure()
                    # plt.scatter(sparse_sol, sparse_col)
                    # plt.show()
                    res = minimize(misfit_single, x0=[0.0], args=(phi_filt_region, model_region), 
                            bounds=[(-cyclmax, cyclmax)], method="Nelder-Mead")
                print(res)
                coeff = res.x[0]
                if coeff == 0:
                    coeff = np.nan
                print(coeff)
                coh = np.abs(np.nanmean(np.exp(1j * phi_filt_region) * np.exp(-1j * (coeff * model_region))))
                col = colinearity(np.angle(np.exp(1j * phi_filt_region) * np.exp(-1j * (coeff * model_region))))

                if use_col:
                    list_coeff[i,j] = coeff
                    # list_coh[i,j] = col
                    print('b', coeff)

                else:
                    if True:#coh > kwargs['thresh_cohreg'] and np.exp(coh) - np.exp(initial_coh) > kwargs['thresh_expcoh']:
                        list_coeff[i,j] = coeff
                        list_coh[i,j] = coh
                        list_model_mean[i, j] = np.nanmean(model_region)

                if kwargs['plot_reg']:
                    if len(list_coeff) > 0:
                        plot_reg_model1(model_region,phi_filt_region, list_coeff, list_coh, i, j)
            
            elif method == "gs":
                cs = np.linspace(-cyclmax, cyclmax, kwargs.get('n_gs', 50))
                cohs = []
                for c in cs:
                    coh = np.abs(np.nanmean(np.exp(1j * phi_filt_region) * np.exp(-1j * (c * model_region))))
                    cohs.append(coh)

                cohs = np.array(cohs)
                idx = np.nanargmax(cohs)
                coeff = cs[idx]
                coh = cohs[idx]

                if coh > kwargs['thresh_cohreg']:
                    list_coeff[i, j] = coeff
                    list_coh[i, j] = coh

                if kwargs['plot_reg']:
                    #plot_reg_model1(model1_region, phi_filt_region, list_coeff, list_coh, i, j)
                    plt.figure(figsize=(6, 4))
                    plt.plot(cs, cohs, lw=1)
                    plt.axvline(coeff, linestyle='--', label=f'c = {coeff:.3f}')
                    plt.axhline(coh, linestyle=':', label=f'coh = {coh:.3f}')

                    plt.xlabel('Coefficient c')
                    plt.ylabel('Cohérence')
                    plt.title(f'Grid search – pixel ({i},{j})')
                    plt.legend()
                    plt.tight_layout()
                    plt.show()
    
            print("Coherence maximization")
            print("Initial coherence:", initial_coh)
            print("New coherence:", coh)
            print("Coherence gain:", coh - initial_coh)
            print("Log coherence gain:", np.log(coh) - np.log(initial_coh))
            print("Exp coherence gain:", np.exp(coh) - np.exp(initial_coh))
            print("Square coherence gain:", np.square(coh) - np.square(initial_coh))
            print(coeff, list_coeff)
        
    if np.all(np.isnan(list_coeff)):
        print("AHHHHHHH")
        logger.info("No solution found: exiting")
        sys.exit(1)
    print(not kwargs['weightmedian'])
    if not kwargs['weightmedian']:
        print("here")
        print(list_coeff)
        med = np.nanmedian(list_coeff)
        print(med)
    else:
        print("and there")
        mask = np.isfinite(list_coh_initial) & np.isfinite(list_coh)
        
        weights = (list_coh - list_coh_initial) / (list_coh_initial + list_coh)
        weights[weights < 0] = 0
        med = weighted_average(list_coeff, weights)

        plt.figure(figsize=(6,4))
        plt.scatter(list_coeff.ravel(), weights.ravel(), c=list_model_mean.ravel() ,s=5, alpha=0.4, cmap='RdBu_r')
        cbar = plt.colorbar()
        cbar.set_label("Mean model value (window)")
        plt.xlabel("Coefficient")
        plt.ylabel("Weight")
        plt.grid()
    
    if len(list_coeff) > 0:
        plot_final(list_coeff, list_coh, model_copy, kwargs['plot'])

        plt.figure(figsize=(6,4))
        plt.scatter(list_coeff.ravel(), list_coh.ravel(), c=list_model_mean.ravel() ,s=5, alpha=0.4)
        cbar = plt.colorbar()
        cbar.set_label("Mean model value (window)")
        plt.xlabel("Coefficient")
        plt.ylabel("Coherence")
        plt.grid()

    print(f'--> coeff median: {med:.3f}')
    return med


def misfit_single(params, phi_filt_region, model_region):
    """
    params: [alpha]
    """
    alpha = params
    coh = np.nanmean(np.exp(1j * phi_filt_region) * np.exp(-1j * (alpha * model_region)))
    return 1 / np.abs(coh)


def misfit_single_col(params, phi_filt_region, model_region):
    """
    params: [alpha]
    """
    alpha = params
    col = np.nanmean(colinearity(np.angle(np.exp(1j * phi_filt_region) * np.exp(-1j * (alpha * model_region)))))
    print(col)
    return -col


def colinearity(phi, window_size=1):
    from numpy.lib.stride_tricks import sliding_window_view
    w = 2 * window_size + 1
    views = sliding_window_view(np.pad(phi, window_size, mode='constant'), (w, w))
    phi_mean = np.arctan2(np.sin(views).mean(axis=(-2,-1)),
                          np.cos(views).mean(axis=(-2,-1)))
    ci = views[:, :, window_size, window_size]
    mask = np.ones((w, w), dtype=bool)
    mask[window_size, window_size] = False
    phi_others = views[:, :, mask]
    term1 = np.maximum(np.cos(ci - phi_mean), 0)
    term2 = np.maximum(np.cos(phi_others - ci[:,:,None]).sum(axis=-1) / (w*w - 1), 0)
    return term1 * term2


def misfit_double(params, phi_filt_region, model1_region, model2_region):
    """
    params: [alpha, beta]
    """
    alpha = params[0]
    beta = params[1]
    total = alpha * model1_region + beta * model2_region
    coh = np.nanmean(np.exp(1j * phi_filt_region) * np.exp(-1j * total))
    return 1.0 / np.abs(coh)


def misfit_double_col(params, phi_filt_region, model1_region, model2_region):
    """
    params: [alpha, beta]
    """
    alpha = params[0]
    beta = params[1]
    total = alpha * model1_region + beta * model2_region
    col = np.nanmean(colinearity(np.angle(np.exp(1j * phi_filt_region) * np.exp(-1j * total))))
    print(col)
    return 1 / col


def reg_pad(array, block_nb_x):
    """
    Regionalize an array from a given block number in the x dimension.
    The squared block size is determined from the x dimension, by padding the array
    to ensure nx % block_size = 0.
    The number of blocks in the y dimension is determined by conserving the block size 
    constant between x and y axis.
    """
    ny, nx = array.shape
    # taille de bloc à nombre de blocs fixé
    dxy = nx // block_nb_x + 1
    pad_x = dxy * block_nb_x - nx

    # Nombre de blocs à taille de bloc fixée
    nby = ny // dxy + 1
    pad_y = dxy * nby - ny
    
    # Pad to ensure that it can perfectly be divided into blocks
    pad_array = np.pad(array, ((0, pad_y), (0, pad_x)), constant_values=np.nan)
    # Cut the different blocks into different sub-arrays
    y_blocks = np.array(np.array_split(pad_array, nby, axis=0))
    blocks = np.array([np.array_split(b, block_nb_x, axis=1) for b in y_blocks])
    
    return blocks


#@jit(nopython=True)
def remove_model_single(phase, model, coeff):
    """
    Remove a single model from wrapped phase values using coefficient coeff.
    phase : wrapped phase (radians)
    model : model raster
    """
    model_safe = np.nan_to_num(model)
    corrected_phase = np.angle(np.exp(1j*phase) * np.exp(-1j*(coeff*model_safe)))
    return corrected_phase


def remove_model_double(phase, model1, model2, alpha, beta):
    """
    Remove combined model alpha*model1 + beta*model2 from wrapped phase values.
    """
    total = alpha * np.nan_to_num(model1) + beta * np.nan_to_num(model2)
    corrected_phase = np.angle(np.exp(1j * phase) * np.exp(-1j * total))
    return corrected_phase


def weighted_average(values, weights):
    # Masquer les valeurs NaN
    mask = ~np.isnan(values)
    values = values[mask]
    weights = weights[mask]

    # Vérifier si le tableau est vide après masquage
    if len(values) == 0:
        return np.nan

    # Vérifier que les poids sont strictement positifs
    if np.any(weights < 0):
        raise ValueError("Les poids ne peuvent pas être négatifs.")

    # Calculer la moyenne pondérée
    weighted_avg = np.sum(values * weights) / np.sum(weights)

    return weighted_avg


def weighted_median(values, weights):
    mask = ~np.isnan(values)
    values = values[mask] ; weights = weights[mask]

    sorter = np.argsort(values)
    values = values[sorter]
    weights = weights[sorter]

    cumulative_weight = np.cumsum(weights)

    return values[cumulative_weight >= cumulative_weight[-1] / 2.0][0]


def add_model(phase, model, coeff):
    """
    Add a model to values given a proportionnality coefficient
    """
    model_safe = np.nan_to_num(model, nan=0.0)
    return (phase + coeff*model_safe)


def arg2value(value, conversion=None, default=None):
    """Convert a string argument if exists otherwise use default value"""
    if value is None:
        return default
    elif conversion is not None:
        return conversion(value)
    return value


if __name__ == '__main__':
    arguments = docopt.docopt(__doc__)

    if arguments["--verbose"]:
        logging.basicConfig(
            level=logging.INFO, format="%(levelname)s: %(asctime)s | %(message)s"
        )

    logger.info(f"Arguments: {arguments}")
    
    # Additionnal parameters
    outfile = arg2value(arguments["--outfile"], str, 'nomodel')
    nreg = arg2value(arguments["--nreg"], int, 30)
    thresh_amp = arg2value(arguments["--thresh_amp"], float, 0.1)
    thresh_cohreg = arg2value(arguments["--thresh_cohreg"], float, 0.2)
    thresh_model = arg2value(arguments["--thresh_model"], float, 0.4)
    thresh_expcoh = arg2value(arguments["--thresh_expcoh"], float, 0.05)
    thresh_model2 = arg2value(arguments.get("--thresh_model2"), float, 0.4)
    thresh_std_model = arg2value(arguments["--thresh_std_model"], float, 0.3)
    thresh_std_model2 = arg2value(arguments.get("--thresh_std_model2"), float, 0.3)
    thresh_min_pixel = arg2value(arguments["--thresh_min_pixel"], float, 10)
    cyclmax = arg2value(arguments["--cyclmax"], float, 5.)
    plot = arguments["--plot"]
    plot_reg = arguments["--plot_reg"]
    mask_center = arguments["--mask_center"]
    mask_center2 = arguments["--mask_center2"]
    weightmedian = arguments["--weightmedian"]
    method = arg2value(arguments["--method"], str, 'mini')
    eps = arg2value(arguments["--eps"], float, 0.05)
    crop = arguments["--crop"]
    if crop is not None:
        crop = [int(c) for c in crop.split(',', 4)]
    use_col = arguments["--col"]

    if arguments["estimate"]:
        # Find the optimal coefficient of proportionality between the phase and the model
        #phase, pXsize, pYsize = open_gdal(arguments["<phase>"], band=1, complex=True)
        
        phase_filt, pfXsize, pfYsize = open_gdal(arguments["<phase_filt>"], band=1, complex=True)
        model, mXsize, mYsize = open_gdal(arguments["<model>"])
        if not (pfXsize == mXsize and pfYsize == mYsize):
            sys.exit("Error: input rasters (phase, phase_filt, model) do not have the same dimensions.")
        print(crop)
        coeff = estimate_coeff(phase_filt, model, nreg=nreg, thresh_amp=thresh_amp, thresh_cohreg=thresh_cohreg,thresh_model=thresh_model, thresh_expcoh=thresh_expcoh,
                       thresh_std_model=thresh_std_model, thresh_min_pixel=thresh_min_pixel, cyclmax=cyclmax, plot=plot, plot_reg=plot_reg, mask_center=mask_center,  weightmedian=weightmedian, method=method, eps=eps, crop=crop)
    elif arguments["add"]:
        # Add the model to an unwrapped file
        unwrapped, unwXsize, unwYsize = open_gdal(arguments["<unwrapped>"], band=2)
        model, mXsize, mYsize = open_gdal(arguments["<model>"])
        if not (unwXsize == mXsize and unwYsize == mYsize):
            sys.exit("Error: input rasters (unw, model) do not have the same dimensions.")
        coeff = float(arguments["--coeff"])
        outfile = arguments["--outfile"]
        unw_plus_model = add_model(unwrapped, model, coeff)
        save_gdal(outfile, unw_plus_model, template=arguments["<unwrapped>"], band=2)
    elif arguments["remove"]:
        # Remove the model from wrapped signal
        phase, pXsize, pYsize = open_gdal(arguments["<phase>"], band=1, complex=True)
        model, mXsize, mYsize = open_gdal(arguments["<model>"])
        if not (pXsize == mXsize and pYsize == mYsize):
            sys.exit("Error: input rasters (phase, model) do not have the same dimensions.")

        coeff = float(arguments["--coeff"])
        outfile = arguments["--outfile"]
        phase_minus_model = remove_model_single(phase[1].astype(np.float64), model.astype(np.float64), float(coeff))

        complex_nomodel_phi = phase[0] * np.exp(1j*phase_minus_model)
        save_gdal(outfile, complex_nomodel_phi, template=arguments["<phase>"])

    elif arguments.get('2model'):
        # 2model mode: <phase> <phase_filt> <model1> <model2>

        phase, pX, pY = open_gdal(arguments["<phase>"], complex=True, crop=crop)
        phase_filt, pfX, pfY = open_gdal(arguments["<phase_filt>"], complex=True, crop=crop)
        model1, m1X, m1Y = open_gdal(arguments["<model1>"], crop=crop)
        model2, m2X, m2Y = open_gdal(arguments["<model2>"], crop=crop)

        if not (pX == pfX == m1X == m2X and pY == pfY == m1Y == m2Y):
            sys.exit("Error: input rasters do not have the same dimensions.")

        # run flatten for two models (silent: no printing of coeff)
        # former_flatten_stack(phase, phase_filt, model1, model2=model2, outfile=outfile, nreg=nreg, thresh_amp=thresh_amp, thresh_cohreg=thresh_cohreg, thresh_model=thresh_model, 
        #                         thresh_std_model=thresh_std_model, thresh_min_pixel=thresh_min_pixel, cyclmax=cyclmax, plot=plot, plot_reg=plot_reg, thresh_model2=thresh_model2, thresh_std_model2=thresh_std_model2, mask_center=mask_center, mask_center2=mask_center2, weightmedian=weightmedian, method=method, eps=eps)
        coeff = estimate_coeff2(phase_filt, model1, model2, nreg=nreg, thresh_amp=thresh_amp, thresh_cohreg=thresh_cohreg,thresh_model=thresh_model, 
                       thresh_std_model=thresh_std_model, thresh_min_pixel=thresh_min_pixel, cyclmax=cyclmax, plot=plot, plot_reg=plot_reg, mask_center=mask_center,  weightmedian=weightmedian, method=method, eps=eps, thresh_model2=thresh_model2, thresh_std_model2=thresh_std_model2, mask_center2=mask_center2)

    else:
        # Remove a pattern from a wrapped signal, as in flatten_stack.f from NSBAS
        phase, pXsize, pYsize = open_gdal(arguments["<phase>"], complex=True)
        phase_filt, pfXsize, pfYsize = open_gdal(arguments["<phase_filt>"], complex=True)
        model, mXsize, mYsize = open_gdal(arguments["<model>"])
        if arguments["--model2"] is not None:
            model2, m2Xsize, m2Ysize = open_gdal(arguments["--model2"])
        else:
            model2, m2Xsize, m2Ysize = None, None, None

        if not (pXsize == pfXsize == mXsize and pYsize == pfYsize == mYsize):
            sys.exit("Error: input rasters (phase, phase_filt, model) do not have the same dimensions.")
        phase_minus_model = former_flatten_stack(phase, phase_filt, model, model2=model2,
                                outfile=outfile, nreg=nreg, thresh_amp=thresh_amp, thresh_cohreg=thresh_cohreg, thresh_model=thresh_model, 
                                thresh_std_model=thresh_std_model, thresh_min_pixel=thresh_min_pixel, cyclmax=cyclmax, plot=plot, plot_reg=plot_reg, thresh_model2=thresh_model2,  mask_center=mask_center, mask_center2=mask_center2, weightmedian=weightmedian, method=method, eps=eps, crop=crop, thresh_expcoh=thresh_expcoh, use_col=use_col)

