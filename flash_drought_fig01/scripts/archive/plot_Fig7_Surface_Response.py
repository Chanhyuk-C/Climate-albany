#!/usr/bin/env python3
"""Surface response composite: omega500, T850, SM around VON onset.
3 rows × 7 lags (-15d to +15d).
Style: Fig1 exact.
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
import matplotlib.colors as mcolors
from matplotlib.patches import Rectangle
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from fig_style_refined import *
import warnings; warnings.filterwarnings("ignore")

apply_style()
plt.rcParams.update({
    "font.size": 14, "axes.labelsize": 14, "axes.titlesize": 15,
    "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 14,
})

G = 9.80665
YEAR0, YEAR1 = 1982, 2024
BASE = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
DAILY_Z = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
SM_FILE = "/data1/backup/ChanhyukChoi/005.ERA5-land/pentad/ERA5-Land_swvl_pentad_19802025.nc"
OUTD = BASE + "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap"
QUALITY_OUT = OUTD + "/FINAL_QUALITY"
SAH_TH, WNP_TH = 12520, 5880
VON_W, VON_E = 115, 145

MAP_DOMAIN = [70, 155, 15, 55]
DAY_LAGS = [-15, -10, -5, 0, 5, 10, 15]

BOXES = {"SE China": ([105, 122], [22, 32], C_SE),
         "Korea": ([125, 130], [33, 38], C_KR),
         "Japan": ([130, 142], [30, 40], C_JP)}


def roll_lon(da):
    da = da.assign_coords(longitude=((da.longitude + 180) % 360) - 180).sortby("longitude")
    return da.sel(longitude=slice(65, 160))


def setup_map(ax):
    ax.set_extent(MAP_DOMAIN, crs=PROJ)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#F2F1ED", zorder=0)
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="white", zorder=0)
    ax.coastlines("50m", linewidth=0.55, color="#333333", zorder=4)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.28,
                   edgecolor="#777777", zorder=4)
    ax.set_xticks([80, 100, 120, 140], crs=PROJ)
    ax.set_yticks([20, 30, 40, 50], crs=PROJ)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(mticker.NullFormatter())
    ax.tick_params(labelsize=14, length=3, width=0.65, direction="out")


def main():
    years = np.arange(YEAR0, YEAR1 + 1)

    # ---- Find VON onset dates ----
    print("Finding VON onset dates...", flush=True)
    onset_dates = []
    for year in years:
        ds = xr.open_dataset(f"{DAILY_Z}/ERA5davg_{year}.nc")
        zdata = ds["z"].sel(level=[200, 500], latitude=slice(60, 10),
                            longitude=slice(65, 160),
                            time=slice(f"{year}-07-01", f"{year}-08-31")).load()
        ds.close()
        lats_d = zdata.latitude.values; lons_d = zdata.longitude.values
        td = pd.to_datetime(zdata.time.values)
        ps = pd.Timestamp(f"{year}-07-01")
        while ps <= pd.Timestamp(f"{year}-08-26"):
            pe = ps + pd.Timedelta(days=4)
            m = (td >= ps) & (td <= pe)
            if m.sum() == 0: ps += pd.Timedelta(days=5); continue
            p = zdata.isel(time=m).mean("time")
            z2 = (p.sel(level=200) / G).values; z5 = (p.sel(level=500) / G).values
            lm = (lons_d >= VON_W) & (lons_d <= VON_E)
            ov = (z2[:, lm] >= SAH_TH) & (z5[:, lm] >= WNP_TH)
            if ov.any():
                ra = ov.any(axis=1); ni = np.where(ra)[0]
                if len(ni) > 0 and lats_d[ni[0]] >= 33:
                    onset_dates.append(ps)
            ps += pd.Timedelta(days=5)
    print(f"  VON onset dates: {len(onset_dates)}")

    # ---- omega500 + T850: DOY climatology ----
    print("Building omega/T climatology...", flush=True)
    ds_test = xr.open_dataset(f"{DAILY_Z}/ERA5davg_{years[0]}.nc")
    tmp = ds_test["w"].sel(level=500, latitude=slice(60, 10), longitude=slice(65, 160))
    lats = tmp.latitude.values; lons = tmp.longitude.values
    ny, nx = len(lats), len(lons)
    ds_test.close()

    doy_sum_w = np.zeros((366, ny, nx))
    doy_sum_t = np.zeros((366, ny, nx))
    doy_cnt = np.zeros(366)
    for year in years:
        ds = xr.open_dataset(f"{DAILY_Z}/ERA5davg_{year}.nc")
        sel = dict(latitude=slice(60, 10), longitude=slice(65, 160),
                   time=slice(f"{year}-06-01", f"{year}-09-30"))
        w500 = ds["w"].sel(level=500, **sel).load()
        t850 = ds["t"].sel(level=850, **sel).load()
        ds.close()
        for ti in range(len(w500.time)):
            doy = pd.to_datetime(w500.time.values[ti]).timetuple().tm_yday - 1
            doy_sum_w[doy] += w500.values[ti]
            doy_sum_t[doy] += t850.values[ti]
            doy_cnt[doy] += 1
        print(f"  {year}", end=" ", flush=True)
    print()
    doy_clim_w = np.where(doy_cnt[:, None, None] > 0, doy_sum_w / doy_cnt[:, None, None], np.nan)
    doy_clim_t = np.where(doy_cnt[:, None, None] > 0, doy_sum_t / doy_cnt[:, None, None], np.nan)

    # ---- SM: pentad climatology ----
    print("Loading SM pentad data...", flush=True)
    sm_ds = xr.open_dataset(SM_FILE)
    sm_raw = (sm_ds.swvl1 + sm_ds.swvl2 + sm_ds.swvl3).sel(
        time=slice(f"{YEAR0}", f"{YEAR1}")).load()
    sm_ds.close()
    sm_times = pd.to_datetime(sm_raw.time.values)
    sm_lats = sm_raw.lat.values; sm_lons = sm_raw.lon.values

    # Regrid SM to match pressure level grid
    sm_regrid = sm_raw.interp(lat=lats, lon=lons, method="nearest")
    sm_regrid_times = pd.to_datetime(sm_regrid.time.values)

    # Pentad-index based climatology for SM
    sm_ja = sm_regrid.sel(time=sm_regrid.time.dt.month.isin([6, 7, 8, 9]))
    sm_ja_times = pd.to_datetime(sm_ja.time.values)
    # DOY-based pentad clim
    doy_sum_sm = np.zeros((366, ny, nx))
    doy_cnt_sm = np.zeros(366)
    for ti in range(len(sm_ja.time)):
        doy = sm_ja_times[ti].timetuple().tm_yday - 1
        doy_sum_sm[doy] += sm_ja.values[ti]
        doy_cnt_sm[doy] += 1
    doy_clim_sm = np.where(doy_cnt_sm[:, None, None] > 0,
                            doy_sum_sm / doy_cnt_sm[:, None, None], np.nan)

    # ---- Composite ----
    print("Compositing...", flush=True)
    comp_w, comp_t, comp_sm, nev = {}, {}, {}, {}

    for lag in DAY_LAGS:
        fields_w, fields_t, fields_sm = [], [], []
        for onset in onset_dates:
            target = onset + pd.Timedelta(days=lag)
            yr = target.year
            doy = target.timetuple().tm_yday - 1

            # omega + T
            try:
                ds = xr.open_dataset(f"{DAILY_Z}/ERA5davg_{yr}.nc")
                sel = dict(latitude=slice(60, 10), longitude=slice(65, 160),
                           time=str(target.date()))
                w = ds["w"].sel(level=500, **sel).load()
                t = ds["t"].sel(level=850, **sel).load()
                ds.close()
                if "time" in w.dims: w = w.isel(time=0)
                if "time" in t.dims: t = t.isel(time=0)
                fields_w.append(w.values - doy_clim_w[doy])
                fields_t.append(t.values - doy_clim_t[doy])
            except Exception:
                continue

            # SM: find nearest pentad
            tdiffs = np.abs(sm_regrid_times - target)
            nearest_idx = np.argmin(tdiffs)
            if tdiffs[nearest_idx] <= pd.Timedelta(days=3):
                sm_val = sm_regrid.values[nearest_idx]
                sm_doy = sm_regrid_times[nearest_idx].timetuple().tm_yday - 1
                if sm_doy < 366 and np.any(np.isfinite(doy_clim_sm[sm_doy])):
                    fields_sm.append(sm_val - doy_clim_sm[sm_doy])

        if fields_w:
            comp_w[lag] = np.nanmean(fields_w, axis=0)
            comp_t[lag] = np.nanmean(fields_t, axis=0)
            nev[lag] = len(fields_w)
        if fields_sm:
            comp_sm[lag] = np.nanmean(fields_sm, axis=0)
        print(f"  lag={lag:+3d}d: n_atm={len(fields_w)}, n_sm={len(fields_sm)}")

    # ---- PLOT: 3 rows (omega, T850, SM) × 7 lags ----
    print("Plotting...", flush=True)
    n_lags = len(DAY_LAGS)
    fig, axes = plt.subplots(3, n_lags, figsize=(34, 12),
                              subplot_kw={"projection": PROJ})
    fig.subplots_adjust(left=0.03, right=0.99, top=0.96, bottom=0.04,
                        wspace=0.03, hspace=0.25)

    CMAP_OMEGA = mcolors.LinearSegmentedColormap.from_list("omega",
        ["#08306b", "#2171b5", "#6baed6", "#c6dbef", "#ffffff",
         "#ffffff", "#fee0d2", "#fc9272", "#de2d26", "#67000d"])

    # BrBG for SM (brown=dry, green=wet)
    def make_brbg():
        brown = plt.cm.BrBG(np.linspace(0.02, 0.43, 56))
        white = np.ones((12, 4))
        green = plt.cm.BrBG(np.linspace(0.57, 0.98, 56))
        return mcolors.LinearSegmentedColormap.from_list("brbg_c", np.vstack([brown, white, green]))
    CMAP_SM = make_brbg()

    vmax_w = 0.015; levels_w = np.linspace(-vmax_w, vmax_w, 17)
    vmax_t = 1.5; levels_t = np.linspace(-vmax_t, vmax_t, 17)
    vmax_sm = 0.012; levels_sm = np.linspace(-vmax_sm, vmax_sm, 17)

    for ci, lag in enumerate(DAY_LAGS):
        fw = "bold" if lag == 0 else "normal"

        # Row 0: omega500
        ax = axes[0, ci]; setup_map(ax)
        if lag in comp_w:
            cf_w = ax.contourf(lons, lats, comp_w[lag], levels=levels_w,
                               cmap=CMAP_OMEGA, transform=PROJ, extend="both", zorder=2)
        for nm, (lb, lt, cl) in BOXES.items():
            ax.add_patch(Rectangle((lb[0], lt[0]), lb[1]-lb[0], lt[1]-lt[0],
                                    fill=False, lw=1.0, ec=cl, transform=PROJ, zorder=9))
        if ci == 0:
            ax.text(-0.08, 0.5, "\u03c9500\nanomaly", transform=ax.transAxes,
                    fontsize=15, fontweight="bold", va="center", rotation=90)
        ax.set_title(f"{lag:+d}d", fontsize=14, fontweight=fw, pad=4)

        # Row 1: T850
        ax = axes[1, ci]; setup_map(ax)
        if lag in comp_t:
            cf_t = ax.contourf(lons, lats, comp_t[lag], levels=levels_t,
                               cmap=CMAP_DIV, transform=PROJ, extend="both", zorder=2)
        for nm, (lb, lt, cl) in BOXES.items():
            ax.add_patch(Rectangle((lb[0], lt[0]), lb[1]-lb[0], lt[1]-lt[0],
                                    fill=False, lw=1.0, ec=cl, transform=PROJ, zorder=9))
        if ci == 0:
            ax.text(-0.08, 0.5, "T850\nanomaly", transform=ax.transAxes,
                    fontsize=15, fontweight="bold", va="center", rotation=90)

        # Row 2: SM
        ax = axes[2, ci]; setup_map(ax)
        if lag in comp_sm:
            cf_sm = ax.contourf(lons, lats, comp_sm[lag], levels=levels_sm,
                                cmap=CMAP_SM, transform=PROJ, extend="both", zorder=2)
        for nm, (lb, lt, cl) in BOXES.items():
            ax.add_patch(Rectangle((lb[0], lt[0]), lb[1]-lb[0], lt[1]-lt[0],
                                    fill=False, lw=1.0, ec=cl, transform=PROJ, zorder=9))
        if ci == 0:
            ax.text(-0.08, 0.5, "SM\nanomaly", transform=ax.transAxes,
                    fontsize=15, fontweight="bold", va="center", rotation=90)

    # Colorbars below each row
    for ri, (cf_obj, label, vmax_val) in enumerate([
        (cf_w, "\u03c9500 anomaly (Pa/s, + = subsidence)", vmax_w),
        (cf_t, "T850 anomaly (K)", vmax_t),
        (cf_sm, "SM anomaly (m\u00b3/m\u00b3)", vmax_sm),
    ]):
        r_bot = axes[ri, 3].get_position().y0
        cax = fig.add_axes([0.25, r_bot - 0.028, 0.50, 0.010])
        cb = fig.colorbar(cf_obj, cax=cax, orientation="horizontal", extend="both")
        cb.set_label(label, fontsize=13, labelpad=1)
        cb.ax.tick_params(labelsize=13); cb.outline.set_linewidth(0.45)

    for ext in ["png", "pdf"]:
        p = f"{QUALITY_OUT}/Fig7_Surface_Response.{ext}"
        fig.savefig(p, dpi=450, bbox_inches="tight", pad_inches=0.04, facecolor="white")
        print(f"Saved: {p}")
    plt.close(fig)


if __name__ == "__main__":
    main()
