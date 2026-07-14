#!/usr/bin/env python3
"""SAH + WNPSH core latitude scatter map — show core positions on map."""
import os, sys, warnings, glob
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
warnings.filterwarnings("ignore")
sys.path.insert(0, "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
                "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap")
import numpy as np, pandas as pd, xarray as xr
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.cm as cm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from fig_style_refined import *

apply_style()
plt.rcParams.update({"font.size": 15, "axes.labelsize": 15, "axes.titlesize": 16,
                     "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 14})

G = 9.80665; Y0, Y1 = 1982, 2025
BASE = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
DAILY_GPH = "/data1/ERA5/pressure_level/daily_1.0/geopotential"
OUT = BASE + "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY"
years = np.arange(Y0, Y1 + 1); nt = len(years)

def roll_lon(da):
    return da.assign_coords(longitude=((da.longitude+180)%360)-180).sortby("longitude").sel(longitude=slice(-40,180))

def main():
    print("Computing SAH/WNPSH core positions...", flush=True)
    sah_core_lat, sah_core_lon = [], []
    wnp_core_lat, wnp_core_lon = [], []

    for year in years:
        if year <= 2023:
            ds = xr.open_dataset(f"{DAILY}/ERA5davg_{year}.nc")
            sel = dict(latitude=slice(60,5), time=slice(f"{year}-07-01",f"{year}-08-31"))
            z200 = roll_lon((ds["z"].sel(level=200, **sel)/G).mean("time").load())
            z500 = roll_lon((ds["z"].sel(level=500, **sel)/G).mean("time").load())
            ds.close()
        else:
            flist = sorted(glob.glob(f"{DAILY_GPH}/ERA5d_{year}07*.nc") +
                           glob.glob(f"{DAILY_GPH}/ERA5d_{year}08*.nc"))
            ds = xr.open_mfdataset(flist, combine="by_coords")
            z_raw = ds["z"].sel(latitude=slice(60,5)).load()
            z_raw = z_raw.assign_coords(longitude=((z_raw.longitude+180)%360)-180
                                        ).sortby("longitude").sel(longitude=slice(-40,180))
            z200 = (z_raw.sel(level=200).mean("time")/G)
            z500 = (z_raw.sel(level=500).mean("time")/G)
            ds.close()

        ld = z200.latitude.values; lo = z200.longitude.values
        z2v = z200.values; z5v = z500.values
        lat_m = (ld>=15)&(ld<=50)

        # SAH core (Z200, 30-140E) — full extent
        sah_lon_m = (lo>=30)&(lo<=140)
        sub_sah = z2v[np.ix_(lat_m, sah_lon_m)]
        idx_flat = np.argmax(sub_sah)
        iy, ix = np.unravel_index(idx_flat, sub_sah.shape)
        sah_core_lat.append(ld[lat_m][iy])
        sah_core_lon.append(lo[sah_lon_m][ix])

        # WNPSH core (Z500, 100-180E) — full extent
        wnp_lon_m = (lo>=100)&(lo<=180)
        sub_wnp = z5v[np.ix_(lat_m, wnp_lon_m)]
        idx_flat2 = np.argmax(sub_wnp)
        iy2, ix2 = np.unravel_index(idx_flat2, sub_wnp.shape)
        wnp_core_lat.append(ld[lat_m][iy2])
        wnp_core_lon.append(lo[wnp_lon_m][ix2])
        print(f"  {year}", end=" ", flush=True)
    print()

    sah_core_lat = np.array(sah_core_lat); sah_core_lon = np.array(sah_core_lon)
    wnp_core_lat = np.array(wnp_core_lat); wnp_core_lon = np.array(wnp_core_lon)

    # Trends
    sl_sah, _, _, p_sah, _ = stats.linregress(years, sah_core_lat)
    sl_wnp, _, _, p_wnp, _ = stats.linregress(years, wnp_core_lat)
    star = lambda p: "***" if p<.001 else "**" if p<.01 else "*" if p<.05 else ""

    # Year colormap
    cmap_yr = mcolors.LinearSegmentedColormap.from_list(
        "yr", ["#2166AC","#4393C3","#92C5DE","#D1E5F0","#FFFFFF",
               "#FDDBC7","#F4A582","#D6604D","#B2182B"])
    norm_yr = mcolors.TwoSlopeNorm(vmin=Y0, vcenter=2002, vmax=Y1)

    # ---- PLOT ----
    print("Plotting...", flush=True)
    fig = plt.figure(figsize=(14, 9))
    ax = fig.add_subplot(111, projection=PROJ)
    ax.set_extent([25, 185, 10, 55], crs=PROJ)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#F5F4F0")
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#f0f4f8")
    ax.coastlines("50m", lw=.7, color="k", zorder=5)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), lw=.35, edgecolor="k", zorder=5)
    ax.set_xticks(np.arange(30, 185, 15), crs=PROJ)
    ax.set_yticks([15, 25, 35, 45], crs=PROJ)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(labelsize=14, length=3.5, width=.7)
    ax.gridlines(draw_labels=False, linewidth=0.15, color="#bbb", alpha=0.4)

    # SAH domain box (30-140E)
    ax.add_patch(Rectangle((30, 15), 110, 35, fill=False, lw=2.0, ec="#D32F2F",
                            ls="--", transform=PROJ, zorder=8))
    ax.text(85, 12, "SAH domain (30\u2013140\u00b0E)", fontsize=14, ha="center",
            color="#D32F2F", fontweight="bold", transform=PROJ, zorder=9)

    # WNPSH domain box (100-180E)
    ax.add_patch(Rectangle((100, 15), 80, 35, fill=False, lw=2.0, ec="#1565C0",
                            ls="--", transform=PROJ, zorder=8))
    ax.text(140, 52, "WNPSH domain (100\u2013180\u00b0E)", fontsize=14, ha="center",
            color="#1565C0", fontweight="bold", transform=PROJ, zorder=9)

    # Scatter SAH cores
    for i in range(nt):
        c = cmap_yr(norm_yr(years[i]))
        ax.scatter(sah_core_lon[i], sah_core_lat[i], c=[c], s=55, marker="^",
                   edgecolors="white", linewidth=0.5, transform=PROJ, zorder=7)

    # Scatter WNPSH cores
    for i in range(nt):
        c = cmap_yr(norm_yr(years[i]))
        ax.scatter(wnp_core_lon[i], wnp_core_lat[i], c=[c], s=55, marker="o",
                   edgecolors="white", linewidth=0.5, transform=PROJ, zorder=7)

    # Legend
    ax.legend([Line2D([],[],marker="^",color="none",markerfacecolor="#666",ms=10,markeredgecolor="white"),
               Line2D([],[],marker="o",color="none",markerfacecolor="#666",ms=10,markeredgecolor="white")],
              [f"SAH core lat (shift: {sl_sah*10:+.1f}\u00b0/dec{star(p_sah)})",
               f"WNPSH core lat (shift: {sl_wnp*10:+.1f}\u00b0/dec{star(p_wnp)})"],
              loc="upper right", fontsize=14, frameon=True, fancybox=True,
              framealpha=0.9, edgecolor="#ccc")

    ax.set_title("SAH + WNPSH core latitude migration", loc="left",
                 fontweight="bold", fontsize=16, pad=6)

    # Year colorbar
    sm = cm.ScalarMappable(cmap=cmap_yr, norm=norm_yr); sm.set_array([])
    cax = fig.add_axes([0.25, 0.06, 0.50, 0.02])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label("Year", fontsize=14, labelpad=2)
    cb.ax.tick_params(labelsize=14); cb.set_ticks(np.arange(1985, 2030, 5))
    cb.outline.set_linewidth(.5)

    for ext in ["png", "pdf"]:
        p = f"{OUT}/SAH_WNPSH_core_scatter.{ext}"
        fig.savefig(p, dpi=450, bbox_inches="tight", pad_inches=.04, facecolor="white")
        print(f"Saved: {p}")
    plt.close(fig)

if __name__ == "__main__":
    main()
