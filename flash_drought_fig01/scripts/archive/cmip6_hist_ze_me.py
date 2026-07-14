#!/usr/bin/env python3
"""CMIP6 Historical: SAH (Z200) ZE/ME and WNPSH (Z500) ZE/ME from 26 models.
Uses mylee regridded daily zg (360x181, 8 plev).
Computes JA climatology for each model, then SAH/WNPSH boundaries.
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np, xarray as xr, pandas as pd
from glob import glob
import warnings; warnings.filterwarnings("ignore")

GPH_DIR = "/data1/backup/mylee/CMIP6_GPH/CMIP6_down_scripts/04.2.output/historical/day/zg"
SAH_TH = 12520  # Z200 gpm
WNP_TH = 5880   # Z500 gpm
# Reference period matching our ERA5 analysis
Y0, Y1 = 1982, 2014

def find_bnd(z2d, thresh, lats, lons, lat_s, lat_n, side, lon_w, lon_e):
    lat_m = (lats >= lat_s) & (lats <= lat_n)
    lon_m = (lons >= lon_w) & (lons <= lon_e)
    sub = z2d[np.ix_(lat_m, lon_m)]; ll = lons[lon_m]
    mk = sub >= thresh
    if not mk.any(): return np.nan
    bnds = []
    for ri in range(mk.shape[0]):
        row = mk[ri]
        if row.any():
            bnds.append(ll[np.where(row)[0][-1]] if side == "east" else ll[np.where(row)[0][0]])
    return np.mean(bnds) if bnds else np.nan

def find_north(z2d, thresh, lats, lons, lon_w, lon_e):
    lon_m = (lons >= lon_w) & (lons <= lon_e)
    mk = z2d[:, lon_m] >= thresh
    if not mk.any(): return np.nan
    idx = np.where(mk.any(axis=1))[0]
    return np.max(lats[idx]) if len(idx) > 0 else np.nan

files = sorted(glob(f"{GPH_DIR}/zg_day_*_historical_*.nc"))
print(f"Found {len(files)} models")

# plev: 200hPa = 20000 Pa. But mylee data has plev ~20000.00000001
# We need to check and select closest to 20000 and 50000

results = []
for fi, f in enumerate(files):
    model = os.path.basename(f).split("_")[2]
    print(f"\n[{fi+1}/{len(files)}] {model}...", flush=True)

    ds = xr.open_dataset(f)
    lats = ds.lat.values; lons = ds.lon.values
    plev = ds.plev.values

    # Find closest plev to 20000 Pa and 50000 Pa
    i200 = np.argmin(np.abs(plev - 20000))
    i500 = np.argmin(np.abs(plev - 50000))
    print(f"  plev[{i200}]={plev[i200]:.0f} (Z200), plev[{i500}]={plev[i500]:.0f} (Z500)")

    # Select JA period within Y0-Y1
    times = ds.time.values
    try:
        t_year = pd.to_datetime(times).year
        t_month = pd.to_datetime(times).month
    except Exception:
        t_year = np.array([tt.year for tt in times])
        t_month = np.array([tt.month for tt in times])
    mask = (t_year >= Y0) & (t_year <= Y1) & (t_month >= 7) & (t_month <= 8)
    if mask.sum() == 0:
        print(f"  No JA data in {Y0}-{Y1}, skipping")
        ds.close(); continue

    print(f"  Loading JA Z200+Z500 ({mask.sum()} days)...", flush=True)
    zg_ja = ds.zg.isel(time=mask, plev=[i200, i500]).load()
    ds.close()

    z200_clim = zg_ja.isel(plev=0).mean("time").values
    z500_clim = zg_ja.isel(plev=1).mean("time").values

    # Compute boundaries from climatology
    sah_east = find_bnd(z200_clim, SAH_TH, lats, lons, 30, 40, "east", 40, 160)
    wnp_west = find_bnd(z500_clim, WNP_TH, lats, lons, 30, 40, "west", 90, 160)
    wnp_north = find_north(z500_clim, WNP_TH, lats, lons, 115, 145)
    sah_north = find_north(z200_clim, SAH_TH, lats, lons, 115, 145)

    # Also compute annual time series for trend
    years = np.arange(Y0, Y1 + 1)
    sah_e_ts, wnp_w_ts, wnp_n_ts, sah_n_ts = [], [], [], []
    t_ja_year = t_year[mask]
    for yr in years:
        yr_idx = t_ja_year == yr
        if yr_idx.sum() == 0:
            sah_e_ts.append(np.nan); wnp_w_ts.append(np.nan)
            wnp_n_ts.append(np.nan); sah_n_ts.append(np.nan)
            continue
        z200_yr = zg_ja.isel(plev=0).isel(time=yr_idx).mean("time").values
        z500_yr = zg_ja.isel(plev=1).isel(time=yr_idx).mean("time").values
        sah_e_ts.append(find_bnd(z200_yr, SAH_TH, lats, lons, 30, 40, "east", 40, 160))
        wnp_w_ts.append(find_bnd(z500_yr, WNP_TH, lats, lons, 30, 40, "west", 90, 160))
        wnp_n_ts.append(find_north(z500_yr, WNP_TH, lats, lons, 115, 145))
        sah_n_ts.append(find_north(z200_yr, SAH_TH, lats, lons, 115, 145))

    from scipy import stats
    sah_e_arr = np.array(sah_e_ts)
    m = np.isfinite(sah_e_arr)
    sah_e_trend = stats.linregress(years[m], sah_e_arr[m]).slope * 10 if m.sum() > 5 else np.nan

    wnp_n_arr = np.array(wnp_n_ts)
    m2 = np.isfinite(wnp_n_arr)
    wnp_n_trend = stats.linregress(years[m2], wnp_n_arr[m2]).slope * 10 if m2.sum() > 5 else np.nan

    results.append({
        "model": model,
        "sah_east": sah_east, "wnp_west": wnp_west,
        "wnp_north": wnp_north, "sah_north": sah_north,
        "sah_e_trend": sah_e_trend, "wnp_n_trend": wnp_n_trend,
    })
    print(f"  SAH_e={sah_east:.1f}E, WNP_w={wnp_west:.1f}E, "
          f"WNP_n={wnp_north:.1f}N, SAH_n={sah_north:.1f}N, "
          f"SAH_e_trend={sah_e_trend:+.2f}/dec, WNP_n_trend={wnp_n_trend:+.2f}/dec")

# ERA5 reference values (from our analysis)
ERA5 = {"sah_east": 108.0, "wnp_west": 132.7, "wnp_north": 40.2, "sah_north": 34.1}

print("\n" + "=" * 80)
print("CMIP6 HISTORICAL: SAH/WNPSH BOUNDARY SUMMARY (JA 1982-2014 clim)")
print("=" * 80)
print(f"{'Model':<22s} {'SAH_east':>10s} {'WNP_west':>10s} {'WNP_north':>10s} {'SAH_north':>10s} {'SAH_e_tr':>10s} {'WNP_n_tr':>10s}")
print(f"{'':22s} {'(degE)':>10s} {'(degE)':>10s} {'(degN)':>10s} {'(degN)':>10s} {'(deg/dec)':>10s} {'(deg/dec)':>10s}")
print("-" * 80)
for r in sorted(results, key=lambda x: x["model"]):
    print(f"{r['model']:<22s} {r['sah_east']:>10.1f} {r['wnp_west']:>10.1f} "
          f"{r['wnp_north']:>10.1f} {r['sah_north']:>10.1f} "
          f"{r['sah_e_trend']:>+10.2f} {r['wnp_n_trend']:>+10.2f}")
print("-" * 80)

# Multi-model mean
vals = {k: np.array([r[k] for r in results]) for k in ["sah_east","wnp_west","wnp_north","sah_north","sah_e_trend","wnp_n_trend"]}
for k in vals:
    vals[k] = vals[k][np.isfinite(vals[k])]
print(f"{'MMM (n=' + str(len(results)) + ')':<22s} "
      f"{np.mean(vals['sah_east']):>10.1f} {np.mean(vals['wnp_west']):>10.1f} "
      f"{np.mean(vals['wnp_north']):>10.1f} {np.mean(vals['sah_north']):>10.1f} "
      f"{np.mean(vals['sah_e_trend']):>+10.2f} {np.mean(vals['wnp_n_trend']):>+10.2f}")
print(f"{'ERA5 obs':<22s} {ERA5['sah_east']:>10.1f} {ERA5['wnp_west']:>10.1f} "
      f"{ERA5['wnp_north']:>10.1f} {ERA5['sah_north']:>10.1f} "
      f"{'  +7.36':>10s} {'  +0.88':>10s}")

# Agreement on positive trends
n_sah_pos = sum(1 for r in results if np.isfinite(r["sah_e_trend"]) and r["sah_e_trend"] > 0)
n_wnp_pos = sum(1 for r in results if np.isfinite(r["wnp_n_trend"]) and r["wnp_n_trend"] > 0)
n_valid = sum(1 for r in results if np.isfinite(r["sah_e_trend"]))
print(f"\nSAH eastward trend >0: {n_sah_pos}/{n_valid} models")
print(f"WNPSH northward trend >0: {n_wnp_pos}/{n_valid} models")

print("\nDone.")
