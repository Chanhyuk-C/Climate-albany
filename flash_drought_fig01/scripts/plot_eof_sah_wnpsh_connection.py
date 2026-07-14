#!/usr/bin/env python3
"""Wide-domain Z200/Z500/Z850 EOFs and regional HFD relationships."""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import sys
sys.path.insert(0, "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
                "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap")

import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from fig_style_refined import *

apply_style()
plt.rcParams.update({
    "font.size": 12, "axes.labelsize": 12, "axes.titlesize": 13,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
})

G = 9.80665
YEAR0, YEAR1 = 1982, 2025
LEVELS = [200, 500, 850]
DOMAIN = [0, 180, 20, 90]
BASE = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
MONTHLY_DIR = "/data1/ERA5/pressure_level/monthly_1.0/000.priors/v2/000.geopotential.priors"
HFD_FILE = (BASE + "/003.Heatwave_Prcp/000.data/02.For_Satellite/"
            "ERA5-land_RZ_pentad_Flash_drought_19802025.nc")
OUTDIR = (BASE + "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap")
QUALITY_OUT = OUTDIR + "/FINAL_QUALITY"
SAH_TH, WNPSH_TH = 12520, 5880

REGION_ORDER = ["Mongolia", "SE China", "Korea", "Japan"]
REGIONS = {"Mongolia": {"lat": slice(42, 50), "lon": slice(85, 110)},
           "SE China": {"lat": slice(25, 35), "lon": slice(105, 122)},
           "Korea": {"lat": slice(33, 38), "lon": slice(125, 130)},
           "Japan": {"lat": slice(30, 40), "lon": slice(130, 142)}}
BOXES = {rn: ([bx["lon"].start, bx["lon"].stop],
              [bx["lat"].start, bx["lat"].stop])
         for rn, bx in REGIONS.items()}


def roll_lon(da):
    da = da.assign_coords(
        longitude=((da.longitude + 180) % 360) - 180).sortby("longitude")
    return da.sel(longitude=slice(DOMAIN[0], DOMAIN[1]))


def compute_eof(annual, lats, nmode=3):
    """Area-weighted EOFs of raw annual JA means (no linear detrending)."""
    nt, ny, nx = annual.shape
    anomaly = annual - np.nanmean(annual, axis=0, keepdims=True)
    flat = anomaly.reshape(nt, ny * nx)
    valid = np.isfinite(flat).all(axis=0)
    latw = np.sqrt(np.clip(np.cos(np.deg2rad(lats.astype(float))), 0, None))
    weights = np.broadcast_to(latw[:, None], (ny, nx)).ravel()
    weighted = flat[:, valid] * weights[valid][None, :]
    weighted -= weighted.mean(axis=0, keepdims=True)

    eigval, eigvec = np.linalg.eigh(weighted @ weighted.T)
    order = np.argsort(eigval)[::-1]
    eigval = np.maximum(eigval[order], 0)
    eigvec = eigvec[:, order]
    sval = np.sqrt(eigval)

    pcs, patterns, fractions = [], [], []
    for k in range(nmode):
        pc = eigvec[:, k] * sval[k]
        pc = (pc - pc.mean()) / pc.std(ddof=1)
        pattern = np.full(ny * nx, np.nan)
        pattern[valid] = pc @ flat[:, valid] / (pc @ pc)
        pattern = pattern.reshape(ny, nx)
        iy, ix = np.unravel_index(np.nanargmax(np.abs(pattern)), pattern.shape)
        if pattern[iy, ix] < 0:
            pc *= -1
            pattern *= -1
        pcs.append(pc)
        patterns.append(pattern)
        fractions.append(eigval[k] / eigval.sum())
    return np.asarray(pcs), np.asarray(patterns), np.asarray(fractions)


def setup_map(ax):
    ax.set_extent(DOMAIN, crs=PROJ)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#F2F1ED", zorder=0)
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="white", zorder=0)
    ax.coastlines("50m", linewidth=0.48, color="#333333", zorder=4)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.25,
                   edgecolor="#777777", zorder=4)
    ax.set_xticks([0, 30, 60, 90, 120, 150, 180], crs=PROJ)
    ax.set_yticks([20, 40, 60, 80], crs=PROJ)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(length=2.5, width=0.6, direction="out")


def load_pressure_data(years):
    annual = {level: [] for level in LEVELS}
    lats_out = lons_out = None
    for year in years:
        if year >= 2024:
            # daily data only through May 2024; use monthly JA means for 2024-2025
            frames = []
            for month in [7, 8]:
                ds = xr.open_dataset(f"{MONTHLY_DIR}/ERA5m_{year}{month:02d}.nc")
                z = roll_lon(
                    (ds["z"].sel(level=LEVELS, latitude=slice(90, 20)) / G).load()
                ).squeeze("time")
                ds.close()
                frames.append(z)
            z_ja = xr.concat(frames, dim="tmp").mean("tmp")
            if lats_out is None:
                lats_out = z_ja.latitude.values
                lons_out = z_ja.longitude.values
            for level in LEVELS:
                annual[level].append(z_ja.sel(level=level).values)
        else:
            ds = xr.open_dataset(f"{DAILY}/ERA5davg_{year}.nc")
            z = roll_lon((ds["z"].sel(
                level=LEVELS, latitude=slice(90, 20),
                time=slice(f"{year}-07-01", f"{year}-08-31")) / G).load())
            ds.close()
            if lats_out is None:
                lats_out = z.latitude.values
                lons_out = z.longitude.values
            for level in LEVELS:
                annual[level].append(z.sel(level=level).mean("time").values)
    return ({level: np.asarray(values, dtype=float)
             for level, values in annual.items()},
            lats_out, lons_out)


def load_hfd_indices(years):
    ds = xr.open_dataset(HFD_FILE)
    hfd = ds["HFD"].sel(time=slice(f"{YEAR0}", f"{YEAR1}")).load()
    ds.close()
    time = pd.to_datetime(hfd.time.values)
    ja = (time.month >= 7) & (time.month <= 8)
    hfd = hfd.isel(time=ja)
    hfd_year = time[ja].year
    indices = {}
    for region in REGION_ORDER:
        hh = hfd.sel(**REGIONS[region])
        frequency, duration = [], []
        for year in years:
            active = hh.isel(time=hfd_year == year).values > 0.5
            onset = active.copy()
            onset[1:] = active[1:] & ~active[:-1]
            frequency.append(np.nanmean(onset.sum(axis=0)))
            duration.append(np.nanmean(active.sum(axis=0)))
        indices[(region, "Frequency")] = np.asarray(frequency, dtype=float)
        indices[(region, "Duration")] = np.asarray(duration, dtype=float)
    return indices


def main():
    years = np.arange(YEAR0, YEAR1 + 1)
    print("Loading JA Z200/Z500/Z850...", flush=True)
    annual, lats, lons = load_pressure_data(years)

    eof = {}
    for level in LEVELS:
        print(f"Computing Z{level} EOF1-3...", flush=True)
        eof[level] = compute_eof(annual[level], lats)

    print("Computing regional HFD frequency/duration...", flush=True)
    hfd = load_hfd_indices(years)
    index_order = [(region, metric) for region in REGION_ORDER
                   for metric in ["Frequency", "Duration"]]
    correlations = {}
    for level in LEVELS:
        pcs = eof[level][0]
        for k in range(3):
            for region, metric in index_order:
                values = hfd[(region, metric)]
                valid = np.isfinite(values)
                correlations[(level, k, region, metric)] = stats.pearsonr(
                    pcs[k, valid], values[valid])

    print("Plotting...", flush=True)
    fig = plt.figure(figsize=(20, 19))
    gs = fig.add_gridspec(4, 3, left=0.05, right=0.985, top=0.958,
                          bottom=0.07, hspace=0.40, wspace=0.15,
                          height_ratios=[1, 1, 1, 0.72])
    letters = "abcdefghijkl"
    row_cfs = {}

    for row, level in enumerate(LEVELS):
        pcs, patterns, fractions = eof[level]
        if level == 500:
            vmax = 30.0
        elif level == 850:
            vmax = 20.0
        else:
            vmax = max(10, 5 * np.ceil(
                np.nanpercentile(np.abs(patterns), 98) / 5))
        clevels = np.linspace(-vmax, vmax, 17)
        climatology = np.nanmean(annual[level], axis=0)
        for k in range(3):
            ax = fig.add_subplot(gs[row, k], projection=PROJ)
            setup_map(ax)
            cf = ax.contourf(lons, lats, patterns[k], levels=clevels,
                             cmap=CMAP_DIV, transform=PROJ, extend="both", zorder=2)
            if level == 200:
                ax.contour(lons, lats, climatology, levels=[SAH_TH],
                           colors="#1A237E", linewidths=1.55,
                           transform=PROJ, zorder=7)
            elif level == 500:
                ax.contour(lons, lats, climatology, levels=[WNPSH_TH],
                           colors="#8B1A1A", linewidths=1.55,
                           transform=PROJ, zorder=7)
            for lonbox, latbox in BOXES.values():
                ax.add_patch(Rectangle(
                    (lonbox[0], latbox[0]), lonbox[1]-lonbox[0], latbox[1]-latbox[0],
                    fill=False, edgecolor="black", linewidth=1.2,
                    transform=PROJ, zorder=9))
            ax.set_title(f"({letters[row*3+k]}) Z{level} EOF{k+1} "
                         f"({fractions[k]*100:.1f}%)",
                         loc="left", fontweight="bold", pad=4)
            row_cfs[level] = cf

        cax = fig.add_axes([0.22, 0.742 - row * 0.232, 0.60, 0.009])
        cb = fig.colorbar(row_cfs[level], cax=cax, orientation="horizontal",
                          extend="both")
        cb.set_label(f"Z{level} regression (gpm per 1 SD PC)", fontsize=10.5)
        cb.ax.tick_params(labelsize=9)

    corr_axes = []
    for col, level in enumerate(LEVELS):
        ax = fig.add_subplot(gs[3, col])
        matrix = np.array([
            [correlations[(level, k, region, metric)][0]
             for region, metric in index_order] for k in range(3)])
        im = ax.imshow(matrix, cmap=CMAP_DIV, vmin=-0.6, vmax=0.6,
                       aspect="auto", interpolation="nearest")
        for k in range(3):
            for j, (region, metric) in enumerate(index_order):
                r, p = correlations[(level, k, region, metric)]
                star = "**" if p < 0.01 else "*" if p < 0.05 else ""
                color = "white" if abs(r) >= 0.34 else "#222222"
                ax.text(j, k, f"{r:+.2f}{star}", ha="center", va="center",
                        fontsize=8.5, color=color,
                        fontweight="bold" if star else "normal")
        labels = [f"{region.replace('Mongolia', 'Mon.')}\n"
                  f"{'Freq.' if metric == 'Frequency' else 'Dur.'}"
                  for region, metric in index_order]
        ax.set_xticks(np.arange(8)); ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_yticks(np.arange(3)); ax.set_yticklabels(["PC1", "PC2", "PC3"])
        ax.set_title(f"({letters[9+col]}) Z{level} PCs vs regional HFD",
                     loc="left", fontweight="bold", pad=5)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_linewidth(0.65); spine.set_color("#555555")
        corr_axes.append(ax)

    cb_corr = fig.colorbar(im, ax=corr_axes, orientation="horizontal",
                           fraction=0.055, pad=0.18, aspect=45)
    cb_corr.set_label("Pearson correlation (r); * p<0.05, ** p<0.01")
    fig.suptitle("Wide-domain Eurasian EOFs of annual JA means at Z200, Z500, and Z850 "
                 "(0°–180°E, 20°–90°N; 1982–2025; no detrending)",
                 fontsize=17, fontweight="bold", y=0.988)

    for ext in ["png", "pdf"]:
        path = f"{QUALITY_OUT}/Fig_EOF_SAH_WNPSH_connection.{ext}"
        fig.savefig(path, dpi=450, bbox_inches="tight", pad_inches=0.04,
                    facecolor="white")
        print(f"Saved: {path}")
    plt.close(fig)

    print("Significant HFD relationships:", flush=True)
    for key, (r, p) in correlations.items():
        if p < 0.05:
            level, k, region, metric = key
            print(f"  Z{level} PC{k+1} vs {region} {metric}: "
                  f"r={r:+.3f}, p={p:.4f}", flush=True)


if __name__ == "__main__":
    main()
