#!/usr/bin/env python3
"""Find drivers of VOE and VON: SST regression maps + ocean index correlations."""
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
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from fig_style_refined import *
import warnings; warnings.filterwarnings("ignore")

apply_style()
plt.rcParams.update({"font.size": 14, "axes.titlesize": 15,
                     "xtick.labelsize": 13, "ytick.labelsize": 13})

G = 9.80665; YEAR0 = 1982; YEAR1 = 2024
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
BASE = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
SST_DIR = "/data1/ERA5/single_level/monthly_1.0/sea_surface_temperature"
OUTD = BASE + "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap"
QUALITY_OUT = OUTD + "/FINAL_QUALITY"
SAH_TH = 12520; WNP_TH = 5880
years = np.arange(YEAR0, YEAR1 + 1)

def roll_lon(da):
    da = da.assign_coords(longitude=((da.longitude + 180) % 360) - 180).sortby("longitude")
    return da.sel(longitude=slice(-40, 180))

def roll_lon_full(da):
    da = da.assign_coords(longitude=((da.longitude + 180) % 360) - 180).sortby("longitude")
    return da

def detrend(yr, v):
    m = np.isfinite(v)
    if m.sum() < 3: return v
    sl, ic, *_ = stats.linregress(yr[m], v[m])
    return v - (sl * yr + ic)

def weighted_frac(mask, lats):
    w = np.cos(np.deg2rad(lats))
    return float(np.sum(mask * w[:, None]) / np.sum(w[:, None] * np.ones_like(mask))) * 100

def find_zonal_boundary(z, threshold, lats, lons, side, lon_lo, lon_hi):
    lm = (lats >= 30) & (lats <= 40)
    om = (lons >= lon_lo) & (lons <= lon_hi)
    mask = z[np.ix_(lm, om)] >= threshold
    ll = lons[om]; bounds = []
    for row in mask:
        ii = np.where(row)[0]
        if len(ii): bounds.append(ll[ii[-1] if side == "east" else ii[0]])
    return np.nanmean(bounds) if bounds else np.nan


def main():
    # ---- Compute VOE/VON ----
    print("Computing VOE/VON...", flush=True)
    voe_ann, von_ann, sah_ann, wnpw_ann = [], [], [], []
    for year in years:
        ds = xr.open_dataset(f"{DAILY}/ERA5davg_{year}.nc")
        data = roll_lon(ds["z"].sel(level=[200, 500], latitude=slice(60, 10),
                                     time=slice(f"{year}-07-01", f"{year}-08-31")).load())
        ds.close()
        ld = data.latitude.values; lo = data.longitude.values
        td = pd.to_datetime(data.time.values)
        yr_voe, yr_von, yr_sah, yr_wnpw = [], [], [], []
        ps = pd.Timestamp(f"{year}-07-01")
        while ps <= pd.Timestamp(f"{year}-08-26"):
            pe = ps + pd.Timedelta(days=4)
            m = (td >= ps) & (td <= pe)
            if m.sum() == 0: ps += pd.Timedelta(days=5); continue
            p = data.isel(time=m).mean("time")
            z2 = (p.sel(level=200) / G).values; z5 = (p.sel(level=500) / G).values
            overlap = (z2 >= SAH_TH) & (z5 >= WNP_TH)
            sah_e = find_zonal_boundary(z2, SAH_TH, ld, lo, "east", 40, 160)
            wnp_w = find_zonal_boundary(z5, WNP_TH, ld, lo, "west", 90, 160)
            yr_voe.append(sah_e - wnp_w
                          if np.isfinite(sah_e) and np.isfinite(wnp_w) else np.nan)
            yr_sah.append(sah_e); yr_wnpw.append(wnp_w)
            lm_von = (lo >= 115) & (lo <= 145)
            ov_von = overlap[:, lm_von]
            if ov_von.any():
                ra = ov_von.any(axis=1); ni = np.where(ra)[0]
                yr_von.append(ld[ni[0]] if len(ni) > 0 else np.nan)
            else:
                yr_von.append(np.nan)
            ps += pd.Timedelta(days=5)
        voe_ann.append(np.nanmean(yr_voe))
        sah_ann.append(np.nanmean(yr_sah)); wnpw_ann.append(np.nanmean(yr_wnpw))
        valid = [v for v in yr_von if np.isfinite(v)]
        von_ann.append(np.nanmean(yr_von) if valid else np.nan)
    voe_ann = np.array(voe_ann); von_ann = np.array(von_ann)
    sah_dt = detrend(years, np.array(sah_ann))
    wnpw_dt = detrend(years, np.array(wnpw_ann))
    voe_dt = detrend(years, voe_ann); von_dt = detrend(years, von_ann)

    # ---- Load JA SST ----
    print("Loading JA SST...", flush=True)
    sst_ann = []
    for yr in years:
        vals = []
        for mn in [7, 8]:
            f = f"{SST_DIR}/ERA5m_{yr}{mn:02d}.nc"
            try:
                ds = xr.open_dataset(f)
                sst = roll_lon_full(ds["sst"].load())
                if "time" in sst.dims: sst = sst.isel(time=0)
                vals.append(sst.values)
                ds.close()
            except Exception: pass
        sst_ann.append(np.nanmean(vals, axis=0) if vals else np.full_like(sst_ann[-1] if sst_ann else np.zeros((181, 360)), np.nan))
    sst_ann = np.array(sst_ann)
    sst_lats = sst.latitude.values; sst_lons = sst.longitude.values
    sst_clim = np.nanmean(sst_ann, axis=0)
    sst_anom = sst_ann - sst_clim
    # Detrend SST
    for j in range(len(sst_lats)):
        for i in range(len(sst_lons)):
            y = sst_anom[:, j, i]; m = np.isfinite(y)
            if m.sum() >= 3:
                sl, ic, *_ = stats.linregress(years[m], y[m])
                sst_anom[m, j, i] = y[m] - (sl * years[m] + ic)

    # ---- SST regression on VOE and VON ----
    print("Computing SST regression maps...", flush=True)
    sst_reg_voe = np.full((len(sst_lats), len(sst_lons)), np.nan)
    sst_reg_von = np.full_like(sst_reg_voe, np.nan)
    sst_p_voe = np.full_like(sst_reg_voe, np.nan)
    sst_p_von = np.full_like(sst_reg_voe, np.nan)

    m_voe = np.isfinite(voe_dt); m_von = np.isfinite(von_dt)
    for j in range(len(sst_lats)):
        for i in range(len(sst_lons)):
            y = sst_anom[:, j, i]
            m1 = m_voe & np.isfinite(y)
            if m1.sum() >= 10:
                sl, _, r, p, _ = stats.linregress(voe_dt[m1], y[m1])
                sst_reg_voe[j, i] = sl; sst_p_voe[j, i] = p
            m2 = m_von & np.isfinite(y)
            if m2.sum() >= 10:
                sl, _, r, p, _ = stats.linregress(von_dt[m2], y[m2])
                sst_reg_von[j, i] = sl; sst_p_von[j, i] = p

    # ---- Ocean index correlations ----
    print("Computing ocean index correlations...", flush=True)

    def box_mean(sst_a, lats, lons, lat_r, lon_r):
        lm = (lats >= lat_r[0]) & (lats <= lat_r[1])
        om = (lons >= lon_r[0]) & (lons <= lon_r[1])
        sub = sst_a[:, lm, :][:, :, om]
        w = np.cos(np.deg2rad(lats[lm]))
        result = []
        for t in range(len(sub)):
            valid = np.isfinite(sub[t])
            if valid.any():
                result.append(np.nansum(sub[t] * w[:, None]) / np.nansum(w[:, None] * valid))
            else:
                result.append(np.nan)
        return np.array(result)

    indices = {
        "Nino3.4": ((-5, 5), (-170, -120)),
        "Nino3": ((-5, 5), (-150, -90)),
        "IOD west": ((-10, 10), (50, 70)),
        "IOD east": ((-10, 0), (90, 110)),
        "N.Atlantic": ((40, 60), (-50, -10)),
        "Trop.Atlantic": ((0, 20), (-60, -20)),
        "Indian Ocean": ((-10, 20), (60, 100)),
        "W.Pacific": ((0, 20), (120, 160)),
        "NW.Pacific": ((20, 40), (120, 160)),
    }

    idx_vals = {}
    for name, (lat_r, lon_r) in indices.items():
        idx_vals[name] = detrend(years, box_mean(sst_anom, sst_lats, sst_lons, lat_r, lon_r))

    # DMI
    idx_vals["DMI"] = idx_vals["IOD west"] - idx_vals["IOD east"]

    print(f"\n{'Index':>18s} | {'vs VOE':>8s} {'p':>7s} | {'vs VON':>8s} {'p':>7s} | same?")
    print("-" * 65)
    for name in list(indices.keys()) + ["DMI"]:
        v = idx_vals[name]
        m1 = np.isfinite(voe_dt) & np.isfinite(v)
        m2 = np.isfinite(von_dt) & np.isfinite(v)
        r_voe, p_voe = stats.pearsonr(voe_dt[m1], v[m1]) if m1.sum() > 10 else (np.nan, np.nan)
        r_von, p_von = stats.pearsonr(von_dt[m2], v[m2]) if m2.sum() > 10 else (np.nan, np.nan)
        s1 = "***" if p_voe < 0.001 else "**" if p_voe < 0.01 else "*" if p_voe < 0.05 else "." if p_voe < 0.1 else ""
        s2 = "***" if p_von < 0.001 else "**" if p_von < 0.01 else "*" if p_von < 0.05 else "." if p_von < 0.1 else ""
        same = "SAME" if (p_voe < 0.1 and p_von < 0.1) else "VOE" if p_voe < 0.1 else "VON" if p_von < 0.1 else ""
        print(f"  {name:>16s} | {r_voe:>+.3f}{s1:>3s} {p_voe:>.4f} | {r_von:>+.3f}{s2:>3s} {p_von:>.4f} | {same}")

    print("\nSST links to VOE components (detrended):")
    for name in list(indices.keys()) + ["DMI"]:
        v = idx_vals[name]; m = np.isfinite(v) & np.isfinite(sah_dt)
        rs, ps = stats.pearsonr(sah_dt[m], v[m])
        rw, pw = stats.pearsonr(-wnpw_dt[m], v[m])
        if min(ps, pw) < 0.10:
            print(f"  {name:16s}: SAH-east r={rs:+.3f} p={ps:.4f}; "
                  f"WNPSH-westward r={rw:+.3f} p={pw:.4f}")

    # ---- PLOT: SST regression maps ----
    print("\nPlotting...", flush=True)
    CMAP_SST = mcolors.LinearSegmentedColormap.from_list("sst",
        ["#08306b", "#2171b5", "#6baed6", "#c6dbef", "#ffffff",
         "#ffffff", "#fee0d2", "#fc9272", "#de2d26", "#67000d"])

    fig, axes = plt.subplots(1, 2, figsize=(22, 7),
                              subplot_kw={"projection": ccrs.PlateCarree()})
    fig.subplots_adjust(left=0.04, right=0.96, top=0.90, bottom=0.12, wspace=0.08)

    vmax = 0.15
    levels = np.linspace(-vmax, vmax, 17)

    for ci, (title, reg, p_map, idx_name) in enumerate([
        ("(a) SST regressed on VOE", sst_reg_voe, sst_p_voe, "VOE"),
        ("(b) SST regressed on VON", sst_reg_von, sst_p_von, "VON"),
    ]):
        ax = axes[ci]
        ax.set_extent([-80, 180, -30, 70], crs=PROJ)
        ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#E8E6E0", zorder=4)
        ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.5, zorder=5)
        ax.set_xticks([-60, -30, 0, 30, 60, 90, 120, 150, 180], crs=PROJ)
        ax.set_yticks([-20, 0, 20, 40, 60], crs=PROJ)
        ax.xaxis.set_major_formatter(LongitudeFormatter())
        ax.yaxis.set_major_formatter(LatitudeFormatter())
        ax.tick_params(labelsize=13, length=3, width=0.7)

        cf = ax.contourf(sst_lons, sst_lats, reg, levels=levels,
                         cmap=CMAP_SST, transform=PROJ, extend="both", zorder=2)
        # Hatching for p<0.05
        sig = (p_map < 0.05).astype(float)
        ax.contourf(sst_lons, sst_lats, sig, levels=[0.5, 1.5],
                    colors="none", hatches=["...."], transform=PROJ, zorder=3)
        ax.set_title(title, loc="left", fontweight="bold", pad=5)

    cax = fig.add_axes([0.25, 0.05, 0.50, 0.025])
    cb = fig.colorbar(cf, cax=cax, orientation="horizontal", extend="both")
    cb.set_label("SST regression (K per 1 SD index)", fontsize=14)
    cb.ax.tick_params(labelsize=13)

    for ext in ["png", "pdf"]:
        p = f"{QUALITY_OUT}/Fig6_VOE_VON_Drivers.{ext}"
        fig.savefig(p, dpi=450, bbox_inches="tight", pad_inches=0.04, facecolor="white")
        print(f"Saved: {p}")
    plt.close(fig)


if __name__ == "__main__":
    main()
