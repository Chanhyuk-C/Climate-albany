#!/usr/bin/env python3
"""VON-associated SST anomaly composite.
Monthly SST at lag -3, -2, -1, 0 months relative to VON onset.
Also Hovmöller: meridional mean SST at key latitude bands.
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import sys
sys.path.insert(0, "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
                "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap")

import numpy as np, pandas as pd, xarray as xr
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from fig_style_refined import apply_style, PROJ, despine
import matplotlib.colors as mcolors
import warnings; warnings.filterwarnings("ignore")

apply_style()
plt.rcParams.update({"font.size": 14, "axes.titlesize": 15,
                     "xtick.labelsize": 13, "ytick.labelsize": 13})

G = 9.80665
YEAR0, YEAR1 = 1982, 2024
BASE = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
SST_DIR = "/data1/ERA5/single_level/monthly_1.0/sea_surface_temperature"
OUTD = BASE + "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap"
QUALITY_OUT = OUTD + "/FINAL_QUALITY"
SAH_TH, WNP_TH = 12520, 5880
VON_W, VON_E = 115, 145

SST_DOMAIN = [-80, 180, -30, 70]
MONTH_LAGS = [-3, -2, -1, 0]

CMAP_SST = mcolors.LinearSegmentedColormap.from_list("sst_div",
    ["#08306b", "#2171b5", "#6baed6", "#c6dbef", "#ffffff",
     "#ffffff", "#fee0d2", "#fc9272", "#de2d26", "#67000d"])


def roll_lon(da):
    da = da.assign_coords(longitude=((da.longitude + 180) % 360) - 180).sortby("longitude")
    return da


def setup_map(ax):
    ax.set_extent(SST_DOMAIN, crs=PROJ)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#E8E6E0", zorder=4)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.5, zorder=5)
    ax.set_xticks([-60, -30, 0, 30, 60, 90, 120, 150, 180], crs=PROJ)
    ax.set_yticks([-20, 0, 20, 40, 60], crs=PROJ)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(labelsize=12, length=3, width=0.7)


def main():
    years = np.arange(YEAR0, YEAR1 + 1)

    # ---- Find VON onset dates ----
    print("Finding VON onset dates...", flush=True)
    onset_dates = []
    for year in years:
        ds = xr.open_dataset(f"{DAILY}/ERA5davg_{year}.nc")
        zdata = roll_lon(ds["z"].sel(level=[200, 500], latitude=slice(80, 5),
                                      time=slice(f"{year}-07-01", f"{year}-08-31")).load())
        ds.close()
        lats = zdata.latitude.values; lons = zdata.longitude.values
        td = pd.to_datetime(zdata.time.values)
        ps = pd.Timestamp(f"{year}-07-01")
        while ps <= pd.Timestamp(f"{year}-08-26"):
            pe = ps + pd.Timedelta(days=4)
            m = (td >= ps) & (td <= pe)
            if m.sum() == 0:
                ps += pd.Timedelta(days=5); continue
            p = zdata.isel(time=m).mean("time")
            z2 = (p.sel(level=200) / G).values
            z5 = (p.sel(level=500) / G).values
            lm = (lons >= VON_W) & (lons <= VON_E)
            ov = (z2[:, lm] >= SAH_TH) & (z5[:, lm] >= WNP_TH)
            if ov.any():
                ra = ov.any(axis=1); ni = np.where(ra)[0]
                if len(ni) > 0 and lats[ni[0]] >= 33:
                    onset_dates.append(ps)
            ps += pd.Timedelta(days=5)
    print(f"  VON onset dates: {len(onset_dates)}")

    # Unique onset year-months
    onset_ym = list(set([(d.year, d.month) for d in onset_dates]))
    onset_ym.sort()
    print(f"  Unique onset year-months: {len(onset_ym)}")

    # ---- Load SST monthly data and build climatology ----
    print("Loading SST monthly data...", flush=True)
    sst_all = {}
    for year in range(YEAR0 - 1, YEAR1 + 1):
        for month in range(1, 13):
            f = f"{SST_DIR}/ERA5m_{year}{month:02d}.nc"
            try:
                ds = xr.open_dataset(f)
                sst = roll_lon(ds["sst"].load())
                if "time" in sst.dims:
                    sst = sst.isel(time=0)
                sst_all[(year, month)] = sst.values
                if (year, month) == (YEAR0 - 1, 1):
                    sst_lats = sst.latitude.values
                    sst_lons = sst.longitude.values
                ds.close()
            except Exception:
                pass
    print(f"  Loaded {len(sst_all)} months")

    ny, nx = len(sst_lats), len(sst_lons)

    # Monthly climatology per calendar month
    sst_clim = {}
    for mon in range(1, 13):
        vals = [sst_all[(y, mon)] for y in range(YEAR0, YEAR1 + 1) if (y, mon) in sst_all]
        if vals:
            sst_clim[mon] = np.nanmean(vals, axis=0)

    # ---- Composite SST anomaly at each month-lag ----
    print("Computing SST composites...", flush=True)
    comp_sst = {}
    nev = {}
    for mlag in MONTH_LAGS:
        fields = []
        for yr, mn in onset_ym:
            target_mn = mn + mlag
            target_yr = yr
            if target_mn <= 0:
                target_mn += 12; target_yr -= 1
            if target_mn > 12:
                target_mn -= 12; target_yr += 1
            if (target_yr, target_mn) in sst_all and target_mn in sst_clim:
                anom = sst_all[(target_yr, target_mn)] - sst_clim[target_mn]
                fields.append(anom)
        if fields:
            comp_sst[mlag] = np.nanmean(fields, axis=0)
            nev[mlag] = len(fields)
            print(f"  lag={mlag:+d} months: n={nev[mlag]}")

    # VON frequency per year → top vs bottom tercile
    von_freq = {}
    for yr in years:
        von_freq[yr] = sum(1 for d in onset_dates if d.year == yr)
    freq_vals = np.array([von_freq[yr] for yr in years])
    q33 = np.percentile(freq_vals, 33)
    q67 = np.percentile(freq_vals, 67)
    von_years = [yr for yr in years if von_freq[yr] >= q67]
    non_von_years = [yr for yr in years if von_freq[yr] <= q33]
    print(f"  High-VON years (>={q67:.0f}): {len(von_years)}, Low-VON years (<={q33:.0f}): {len(non_von_years)}")

    # JA mean SST for VON years
    von_ja_sst = []
    for yr in von_years:
        vals = []
        for mn in [7, 8]:
            if (yr, mn) in sst_all and mn in sst_clim:
                vals.append(sst_all[(yr, mn)] - sst_clim[mn])
        if vals:
            von_ja_sst.append(np.nanmean(vals, axis=0))
    von_ja_mean = np.nanmean(von_ja_sst, axis=0) if von_ja_sst else None

    non_von_ja_sst = []
    for yr in non_von_years:
        vals = []
        for mn in [7, 8]:
            if (yr, mn) in sst_all and mn in sst_clim:
                vals.append(sst_all[(yr, mn)] - sst_clim[mn])
        if vals:
            non_von_ja_sst.append(np.nanmean(vals, axis=0))
    non_von_ja_mean = np.nanmean(non_von_ja_sst, axis=0) if non_von_ja_sst else None

    # Difference: VON years - non-VON years
    if von_ja_mean is not None and non_von_ja_mean is not None:
        sst_diff = von_ja_mean - non_von_ja_mean
    else:
        sst_diff = None

    # ---- Plot ----
    print("Plotting...", flush=True)
    n_panels = len(MONTH_LAGS) + 1  # +1 for VON vs non-VON diff
    fig, axes = plt.subplots(1, n_panels, figsize=(n_panels * 7, 8),
                              subplot_kw={"projection": PROJ})
    fig.subplots_adjust(left=0.03, right=0.97, top=0.92, bottom=0.10, wspace=0.06)

    vmax = 0.5
    levels = np.linspace(-vmax, vmax, 17)

    labels = [chr(ord('a') + i) for i in range(n_panels)]

    for i, mlag in enumerate(MONTH_LAGS):
        ax = axes[i]
        setup_map(ax)
        if mlag not in comp_sst:
            continue
        cf = ax.contourf(sst_lons, sst_lats, comp_sst[mlag], levels=levels,
                         cmap=CMAP_SST, transform=PROJ, extend="both", zorder=2)
        ax.contour(sst_lons, sst_lats, comp_sst[mlag],
                   levels=[-0.3, -0.2, 0.2, 0.3], colors="#333",
                   linewidths=0.5, transform=PROJ, zorder=3)
        fw = "bold" if mlag == 0 else "normal"
        month_name = {-3: "Apr-May", -2: "May-Jun", -1: "Jun", 0: "Jul-Aug"}
        ax.set_title(f"({labels[i]}) {mlag:+d} mon ({month_name.get(mlag, '')}), n={nev[mlag]}",
                     fontsize=14, fontweight=fw, pad=5)

    # VON vs non-VON difference
    ax = axes[-1]
    setup_map(ax)
    if sst_diff is not None:
        cf = ax.contourf(sst_lons, sst_lats, sst_diff, levels=levels,
                         cmap=CMAP_SST, transform=PROJ, extend="both", zorder=2)
        ax.contour(sst_lons, sst_lats, sst_diff,
                   levels=[-0.3, -0.2, 0.2, 0.3], colors="#333",
                   linewidths=0.5, transform=PROJ, zorder=3)
    ax.set_title(f"({labels[-1]}) High-VON \u2212 Low-VON (JA)",
                 fontsize=14, fontweight="bold", pad=5)

    # Colorbar
    cax = fig.add_axes([0.25, 0.05, 0.50, 0.025])
    cb = fig.colorbar(cf, cax=cax, orientation="horizontal", extend="both")
    cb.set_label("SST anomaly (K)", fontsize=14)
    cb.ax.tick_params(labelsize=13)
    cb.outline.set_linewidth(0.45)

    for ext in ["png", "pdf"]:
        p = f"{QUALITY_OUT}/Fig_VON_SST_composite.{ext}"
        fig.savefig(p, dpi=450, bbox_inches="tight", pad_inches=0.04, facecolor="white")
        print(f"Saved: {p}")
    plt.close(fig)


if __name__ == "__main__":
    main()
