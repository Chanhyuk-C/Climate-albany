#!/usr/bin/env python3
"""VOE mechanism analysis: Hovmöller + Z200/Z500 daily composite.
VOE-only events (high synergy at 30-40N, no VON).
Style: Fig1 (fig_style_refined.py) exact.
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import sys
sys.path.insert(0, "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
                "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap")

import numpy as np, pandas as pd, xarray as xr
from scipy import stats, ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Rectangle
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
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
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
OUTD = BASE + "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap"
QUALITY_OUT = OUTD + "/FINAL_QUALITY"
SAH_TH, WNP_TH = 12520, 5880
VON_W, VON_E = 115, 145

MAP_DOMAIN = [-60, 180, 5, 80]
DAY_LAGS = [-30, -25, -20, -15, -10, -5, 0]
HOV_LAGS = np.arange(-40, 11)
LAT_BANDS = [(50, 70), (30, 45), (10, 25)]

BOXES = {"SE China": ([105, 122], [22, 32], C_SE),
         "Korea": ([125, 130], [33, 38], C_KR),
         "Japan": ([130, 142], [30, 40], C_JP)}


def roll_lon(da):
    da = da.assign_coords(longitude=((da.longitude + 180) % 360) - 180).sortby("longitude")
    return da.sel(longitude=slice(-65, 180))


def setup_map(ax):
    ax.set_extent(MAP_DOMAIN, crs=PROJ)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#F2F1ED", zorder=0)
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="white", zorder=0)
    ax.coastlines("50m", linewidth=0.55, color="#333333", zorder=4)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.28,
                   edgecolor="#777777", zorder=4)
    ax.set_xticks([-40, 0, 40, 80, 120, 160], crs=PROJ)
    ax.set_yticks([20, 40, 60], crs=PROJ)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(mticker.NullFormatter())
    ax.tick_params(labelsize=14, length=3, width=0.65, direction="out")
    gl = ax.gridlines(draw_labels=False, linewidth=0.2, color="#BEBEBE", alpha=0.45)
    gl.xlocator = mticker.FixedLocator([-40, 0, 40, 80, 120, 160])
    gl.ylocator = mticker.FixedLocator([20, 40, 60])


def find_bnd(z_field, thresh, lats, lons, lat_s, lat_n, side,
             lon_w, lon_e):
    lat_mask = (lats <= lat_n) & (lats >= lat_s)
    lon_mask = (lons >= lon_w) & (lons <= lon_e)
    r = z_field[np.ix_(lat_mask, lon_mask)]
    ll = lons[lon_mask]
    mk = r >= thresh
    if not mk.any(): return np.nan
    bnds = []
    for ri in range(mk.shape[0]):
        row = mk[ri]
        if row.any():
            if side == "east": bnds.append(ll[np.where(row)[0][-1]])
            else: bnds.append(ll[np.where(row)[0][0]])
    return np.mean(bnds) if bnds else np.nan


def main():
    years = np.arange(YEAR0, YEAR1 + 1)

    # ---- Find VOE-only onset dates ----
    print("Finding VOE-only onset dates...", flush=True)
    all_onset_voe = []
    all_onset_von = []
    for year in years:
        ds = xr.open_dataset(f"{DAILY}/ERA5davg_{year}.nc")
        zdata = roll_lon(ds["z"].sel(level=[200, 500], latitude=slice(80, 5),
                                      time=slice(f"{year}-07-01", f"{year}-08-31")).load())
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
            # VON
            lm = (lons_d >= VON_W) & (lons_d <= VON_E)
            ov = (z2[:, lm] >= SAH_TH) & (z5[:, lm] >= WNP_TH)
            von_val = np.nan
            if ov.any():
                ra = ov.any(axis=1); ni = np.where(ra)[0]
                if len(ni) > 0: von_val = lats_d[ni[0]]
            # VOE
            sah_e = find_bnd(z2, SAH_TH, lats_d, lons_d, 30, 40,
                             "east", 40, 160)
            wnp_w = find_bnd(z5, WNP_TH, lats_d, lons_d, 30, 40,
                             "west", 90, 160)
            voe_val = sah_e - wnp_w if np.isfinite(sah_e) and np.isfinite(wnp_w) else np.nan

            all_onset_von.append((ps, von_val))
            all_onset_voe.append((ps, voe_val))
            ps += pd.Timedelta(days=5)

    # Compute VOE threshold (P67)
    voe_vals = np.array([v for _, v in all_onset_voe])
    voe_q67 = np.nanpercentile(voe_vals[np.isfinite(voe_vals)], 67)

    # VOE-only: high VOE, no VON
    voe_only_dates = []
    for i in range(len(all_onset_voe)):
        _, voe_v = all_onset_voe[i]
        _, von_v = all_onset_von[i]
        date = all_onset_voe[i][0]
        if np.isfinite(voe_v) and voe_v >= voe_q67 and (np.isnan(von_v) or von_v < 33):
            voe_only_dates.append(date)
    print(f"  VOE-only dates: {len(voe_only_dates)} (VOE>={voe_q67:.0f}, VON<33N)")

    # Also VON-only for comparison
    von_only_dates = []
    for i in range(len(all_onset_von)):
        _, von_v = all_onset_von[i]
        _, voe_v = all_onset_voe[i]
        date = all_onset_von[i][0]
        if np.isfinite(von_v) and von_v >= 33 and (np.isnan(voe_v) or voe_v < voe_q67):
            von_only_dates.append(date)
    print(f"  VON-only dates: {len(von_only_dates)}")

    # ---- Build DOY climatology ----
    print("Building daily climatology...", flush=True)
    ds_test = xr.open_dataset(f"{DAILY}/ERA5davg_{years[0]}.nc")
    tmp = roll_lon(ds_test["z"].sel(level=200, latitude=slice(80, 5)))
    lats = tmp.latitude.values; lons = tmp.longitude.values
    ny, nx = len(lats), len(lons)
    ds_test.close()

    doy_sum = {lev: np.zeros((366, ny, nx)) for lev in [200, 500]}
    doy_cnt = np.zeros(366)
    for year in years:
        ds = xr.open_dataset(f"{DAILY}/ERA5davg_{year}.nc")
        sel = dict(latitude=slice(80, 5), time=slice(f"{year}-05-20", f"{year}-09-30"))
        for lev in [200, 500]:
            zl = roll_lon((ds["z"].sel(level=lev, **sel) / G).load())
            for ti in range(len(zl.time)):
                doy = pd.to_datetime(zl.time.values[ti]).timetuple().tm_yday - 1
                doy_sum[lev][doy] += zl.values[ti]
                if lev == 200: doy_cnt[doy] += 1
        ds.close()
        print(f"  {year}", end=" ", flush=True)
    print()

    doy_clim = {}
    for lev in [200, 500]:
        doy_clim[lev] = np.where(doy_cnt[:, None, None] > 0,
                                  doy_sum[lev] / doy_cnt[:, None, None], np.nan)

    # ---- Part A: Hovmöller for VOE-only ----
    print("Computing Hovmöller (VOE-only)...", flush=True)
    hov = {}
    for lev in [200, 500]:
        for lat_lo, lat_hi in LAT_BANDS:
            key = (lev, lat_lo, lat_hi)
            lat_mask = (lats >= lat_lo) & (lats <= lat_hi)
            w = np.cos(np.deg2rad(lats[lat_mask])); w = w / w.sum()
            hov_data = np.full((len(HOV_LAGS), nx), np.nan)
            for li, lag in enumerate(HOV_LAGS):
                fields = []
                for onset in voe_only_dates:
                    target = onset + pd.Timedelta(days=int(lag))
                    yr = target.year
                    try:
                        ds = xr.open_dataset(f"{DAILY}/ERA5davg_{yr}.nc")
                        p = roll_lon(ds["z"].sel(level=lev, latitude=slice(80, 5),
                                                  time=str(target.date())).load())
                        ds.close()
                        if "time" in p.dims: p = p.isel(time=0)
                        raw = (p / G).values
                        doy = target.timetuple().tm_yday - 1
                        anom = raw - doy_clim[lev][doy]
                        fields.append(np.average(anom[lat_mask], axis=0, weights=w))
                    except Exception: continue
                if fields: hov_data[li] = np.nanmean(fields, axis=0)
            hov[key] = hov_data
            print(f"  Done: Z{lev}, {lat_lo}-{lat_hi}N")

    # ---- Part B: Z200/Z500 composite maps ----
    print("Computing daily composite maps (VOE-only)...", flush=True)
    comp_anom = {lev: {} for lev in [200, 500]}
    comp_raw = {lev: {} for lev in [200, 500]}
    nev = {}
    for lag in DAY_LAGS:
        fields = {lev: {"anom": [], "raw": []} for lev in [200, 500]}
        for onset in voe_only_dates:
            target = onset + pd.Timedelta(days=lag)
            yr = target.year
            try:
                ds = xr.open_dataset(f"{DAILY}/ERA5davg_{yr}.nc")
                p = roll_lon(ds["z"].sel(level=[200, 500], latitude=slice(80, 5),
                                          time=str(target.date())).load())
                ds.close()
                if "time" in p.dims: p = p.isel(time=0)
                doy = target.timetuple().tm_yday - 1
                for lev in [200, 500]:
                    raw = (p.sel(level=lev) / G).values
                    fields[lev]["raw"].append(raw)
                    fields[lev]["anom"].append(raw - doy_clim[lev][doy])
            except Exception: continue
        if fields[200]["anom"]:
            nev[lag] = len(fields[200]["anom"])
            for lev in [200, 500]:
                comp_anom[lev][lag] = np.nanmean(fields[lev]["anom"], axis=0)
                comp_raw[lev][lag] = np.nanmean(fields[lev]["raw"], axis=0)
            print(f"  lag={lag:+3d}d: n={nev[lag]}")

    # ==================================================================
    # PLOT 1: Hovmöller (2×3)
    # ==================================================================
    print("Plotting Hovmöller...", flush=True)
    fig, axes = plt.subplots(2, 3, figsize=(26, 12))
    fig.subplots_adjust(left=0.06, right=0.96, top=0.94, bottom=0.08,
                        hspace=0.30, wspace=0.28)
    hov_cfg = [
        (0, 0, 200, 50, 70, 30, "(a) Z200, 50\u201370\u00b0N"),
        (0, 1, 200, 30, 45, 30, "(b) Z200, 30\u201345\u00b0N"),
        (0, 2, 200, 10, 25, 20, "(c) Z200, 10\u201325\u00b0N"),
        (1, 0, 500, 50, 70, 25, "(d) Z500, 50\u201370\u00b0N"),
        (1, 1, 500, 30, 45, 25, "(e) Z500, 30\u201345\u00b0N"),
        (1, 2, 500, 10, 25, 15, "(f) Z500, 10\u201325\u00b0N"),
    ]
    for ri, ci, lev, lat_lo, lat_hi, vmax, title in hov_cfg:
        ax = axes[ri, ci]
        key = (lev, lat_lo, lat_hi)
        data_sm = ndimage.uniform_filter(np.nan_to_num(hov[key]), size=(2, 3))
        levels = np.linspace(-vmax, vmax, 17)
        cf = ax.contourf(lons, HOV_LAGS, data_sm, levels=levels, cmap=CMAP_DIV,
                         extend="both")
        ax.contour(lons, HOV_LAGS, data_sm,
                   levels=np.arange(-vmax, vmax+1, vmax//2), colors="#333", linewidths=0.5)
        ax.axhline(0, color="k", lw=2, ls="--")
        ax.axvspan(105, 122, alpha=0.06, color=C_SE, zorder=0)
        ax.text(113, HOV_LAGS[-1]-2, "SE Ch.", fontsize=10, ha="center",
                color=C_SE, fontweight="bold")
        ax.set_xlabel("Longitude (\u00b0E)")
        ax.set_ylabel("Lag (days)")
        ax.set_title(title, loc="left", fontweight="bold", pad=5)
        ax.set_xlim(-65, 180); ax.set_ylim(HOV_LAGS[0], HOV_LAGS[-1])
        ax.invert_yaxis()
        cb = plt.colorbar(cf, ax=ax, orientation="vertical", pad=0.02, shrink=0.9)
        cb.set_label("gpm", fontsize=12); cb.ax.tick_params(labelsize=11)

    for ext in ["png", "pdf"]:
        p = f"{QUALITY_OUT}/Fig_VOE_Hovmoller.{ext}"
        fig.savefig(p, dpi=450, bbox_inches="tight", pad_inches=0.04, facecolor="white"); print(f"Saved: {p}")
    plt.close(fig)

    # ==================================================================
    # PLOT 2: Z200/Z500 composite evolution (2×7)
    # ==================================================================
    print("Plotting composite maps...", flush=True)
    n_lags = len(DAY_LAGS)
    fig, axes = plt.subplots(2, n_lags, figsize=(38, 8),
                              subplot_kw={"projection": PROJ})
    fig.subplots_adjust(left=0.025, right=0.99, top=0.94, bottom=0.06,
                        wspace=0.03, hspace=0.22)

    level_cfg = [(200, 30, "Z200"), (500, 25, "Z500")]
    for ri, (lev, vmax, row_label) in enumerate(level_cfg):
        levels_fill = np.linspace(-vmax, vmax, 17)
        for ci, lag in enumerate(DAY_LAGS):
            ax = axes[ri, ci]
            setup_map(ax)
            if lag not in comp_anom[lev]: continue
            cf = ax.contourf(lons, lats, comp_anom[lev][lag], levels=levels_fill,
                             cmap=CMAP_DIV, transform=PROJ, extend="both", zorder=2)
            if lev == 200:
                ax.contour(lons, lats, comp_raw[200][lag], levels=[12520],
                           colors="#1A237E", linewidths=2.0, transform=PROJ, zorder=7)
            elif lev == 500:
                ax.contour(lons, lats, comp_raw[500][lag], levels=[5880],
                           colors="#8B1A1A", linewidths=2.0, transform=PROJ, zorder=7)
                ax.contour(lons, lats, comp_raw[200][lag], levels=[12520],
                           colors="#1A237E", linewidths=1.5, linestyles="--",
                           transform=PROJ, zorder=7)
            for nm, (lb, lt, cl) in BOXES.items():
                ax.add_patch(Rectangle((lb[0], lt[0]), lb[1]-lb[0], lt[1]-lt[0],
                                        fill=False, lw=0.8, ec=cl,
                                        transform=PROJ, zorder=9))
            fw = "bold" if lag == 0 else "normal"
            if ri == 0:
                ax.set_title(f"{lag:+d}d (n={nev[lag]})", fontsize=14,
                             fontweight=fw, pad=4)
            if ci == 0:
                ax.text(-0.06, 0.5, row_label, transform=ax.transAxes,
                        fontsize=15, fontweight="bold", va="center", rotation=90)

    # Colorbars below each row
    for ri, (lev, vmax, _) in enumerate(level_cfg):
        r_bot = axes[ri, 3].get_position().y0
        cax = fig.add_axes([0.25, r_bot - 0.035, 0.50, 0.012])
        levels_fill = np.linspace(-vmax, vmax, 17)
        sm = plt.cm.ScalarMappable(cmap=CMAP_DIV,
                                    norm=plt.Normalize(-vmax, vmax))
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal", extend="both")
        cb.set_ticks(np.linspace(-vmax, vmax, 5).astype(int))
        cb.set_label(f"Z{lev} pentad anomaly (gpm)", fontsize=14, labelpad=1)
        cb.ax.tick_params(labelsize=14); cb.outline.set_linewidth(0.45)

    for ext in ["png", "pdf"]:
        p = f"{QUALITY_OUT}/Fig_VOE_Z200Z500_composite_evolution.{ext}"
        fig.savefig(p, dpi=450, bbox_inches="tight", pad_inches=0.04, facecolor="white"); print(f"Saved: {p}")
    plt.close(fig)


if __name__ == "__main__":
    main()
