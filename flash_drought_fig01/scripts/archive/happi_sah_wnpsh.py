#!/usr/bin/env python3
"""HAPPI analysis: SAH/WNPSH boundary changes under 1.5/2.0C warming.
Part 1: ECHAM6 zg500 — WNPSH west/north boundary (All-Hist vs Plus15 vs Plus20)
Part 2: CAM4 zg — Z250 (SAH proxy) + Z500 (WNPSH) relative change (Plus15 vs Plus20)
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np, xarray as xr, pandas as pd
from scipy import stats
from glob import glob
import warnings; warnings.filterwarnings("ignore")

HAPPI = "/data2/minseok7kim/HAPPI"
DONE = f"{HAPPI}/mskim/03.1.done"
WNP_TH = 5880  # Z500 threshold for WNPSH

def roll_lon(ds, var):
    """Convert 0-360 lon to -180..180 and sort."""
    da = ds[var]
    lon_name = "lon"
    da = da.assign_coords({lon_name: ((da[lon_name] + 180) % 360) - 180}).sortby(lon_name)
    return da

def find_bnd(z500_2d, thresh, lats, lons, lat_s, lat_n, side, lon_w, lon_e):
    lat_mask = (lats >= lat_s) & (lats <= lat_n)
    lon_mask = (lons >= lon_w) & (lons <= lon_e)
    sub = z500_2d[np.ix_(lat_mask, lon_mask)]
    ll = lons[lon_mask]
    mk = sub >= thresh
    if not mk.any(): return np.nan
    bnds = []
    for ri in range(mk.shape[0]):
        row = mk[ri]
        if row.any():
            if side == "east":
                bnds.append(ll[np.where(row)[0][-1]])
            else:
                bnds.append(ll[np.where(row)[0][0]])
    return np.mean(bnds) if bnds else np.nan

def find_north(z500_2d, thresh, lats, lons, lon_w, lon_e):
    lon_mask = (lons >= lon_w) & (lons <= lon_e)
    sub = z500_2d[:, lon_mask]
    mk = sub >= thresh
    if not mk.any(): return np.nan
    row_any = mk.any(axis=1)
    idx = np.where(row_any)[0]
    if len(idx) == 0: return np.nan
    return np.max(lats[idx])


# ================================================================
# PART 1: ECHAM6-3-LR (zg500, All-Hist + Plus15 + Plus20)
# ================================================================
print("=" * 70)
print("PART 1: ECHAM6-3-LR — WNPSH changes (Z500 only)")
print("=" * 70)

echam_base = f"{DONE}/zg500/ECHAM6-3-LR"
echam_scens = {
    "All-Hist":     sorted(glob(f"{echam_base}/All-Hist/zg500_*_run*.nc")),
    "Plus15":       sorted(glob(f"{echam_base}/Plus15-Future/zg500_*_run*.nc")),
    "Plus20":       sorted(glob(f"{echam_base}/Plus20-Future/zg500_*_run*.nc")),
}
for s, files in echam_scens.items():
    print(f"  {s}: {len(files)} files")

echam_results = {}
for scen, files in echam_scens.items():
    west_list, north_list, north_kor_list = [], [], []
    for fi, f in enumerate(files):
        ds = xr.open_dataset(f)
        da = roll_lon(ds, "zg500")
        lats = da.lat.values; lons = da.lon.values
        # JA mean across all years in the file
        t = pd.to_datetime(da.time.values)
        ja = (t.month >= 7) & (t.month <= 8)
        if ja.sum() == 0:
            ds.close(); continue
        ja_mean = da.isel(time=ja).mean("time").values

        west_list.append(find_bnd(ja_mean, WNP_TH, lats, lons, 30, 40, "west", 90, 160))
        north_list.append(find_north(ja_mean, WNP_TH, lats, lons, 100, 160))
        north_kor_list.append(find_north(ja_mean, WNP_TH, lats, lons, 115, 145))
        ds.close()
        if (fi + 1) % 20 == 0:
            print(f"    {scen}: {fi+1}/{len(files)}", flush=True)

    echam_results[scen] = {
        "west": np.array(west_list),
        "north": np.array(north_list),
        "north_kor": np.array(north_kor_list),
    }
    w = echam_results[scen]["west"]
    n = echam_results[scen]["north"]
    nk = echam_results[scen]["north_kor"]
    print(f"  {scen} (n={len(w)}): WNPSH west={np.nanmean(w):.1f}E, "
          f"north={np.nanmean(n):.1f}N, north(115-145E)={np.nanmean(nk):.1f}N")

# Statistical tests
print("\n--- ECHAM6 WNPSH boundary shifts ---")
for metric, label in [("west", "WNPSH west (30-40N)"),
                       ("north", "WNPSH north (100-160E)"),
                       ("north_kor", "WNPSH north (115-145E)")]:
    hist = echam_results["All-Hist"][metric]
    p15 = echam_results["Plus15"][metric]
    p20 = echam_results["Plus20"][metric]
    hist = hist[np.isfinite(hist)]
    p15 = p15[np.isfinite(p15)]
    p20 = p20[np.isfinite(p20)]

    t1, pv1 = stats.ttest_ind(hist, p15, equal_var=False)
    t2, pv2 = stats.ttest_ind(hist, p20, equal_var=False)
    t3, pv3 = stats.ttest_ind(p15, p20, equal_var=False)

    print(f"\n  {label}:")
    print(f"    All-Hist:  {np.mean(hist):7.2f} +/- {np.std(hist, ddof=1):.2f} (n={len(hist)})")
    print(f"    Plus1.5:   {np.mean(p15):7.2f} +/- {np.std(p15, ddof=1):.2f} (n={len(p15)})")
    print(f"    Plus2.0:   {np.mean(p20):7.2f} +/- {np.std(p20, ddof=1):.2f} (n={len(p20)})")
    d15 = np.mean(p15) - np.mean(hist)
    d20 = np.mean(p20) - np.mean(hist)
    sig1 = "***" if pv1 < 0.001 else "**" if pv1 < 0.01 else "*" if pv1 < 0.05 else "n.s."
    sig2 = "***" if pv2 < 0.001 else "**" if pv2 < 0.01 else "*" if pv2 < 0.05 else "n.s."
    sig3 = "***" if pv3 < 0.001 else "**" if pv3 < 0.01 else "*" if pv3 < 0.05 else "n.s."
    print(f"    1.5-Hist:  {d15:+.2f} (p={pv1:.4f}) {sig1}")
    print(f"    2.0-Hist:  {d20:+.2f} (p={pv2:.4f}) {sig2}")
    print(f"    2.0-1.5:   {np.mean(p20)-np.mean(p15):+.2f} (p={pv3:.4f}) {sig3}")


# ================================================================
# PART 2: CAM4-2degree (multi-level zg, Plus15 vs Plus20 only)
# ================================================================
print("\n" + "=" * 70)
print("PART 2: CAM4-2degree — SAH (Z250) + WNPSH (Z500) relative change")
print("=" * 70)

cam_base = f"{DONE}/zg/CAM4-2degree"
cam_files = {
    "Plus15": sorted(glob(f"{cam_base}/Plus15-Future/zg_*_ens*_*.nc")),
    "Plus20": sorted(glob(f"{cam_base}/Plus20-Future/zg_*_ens*_*.nc")),
}
for s, files in cam_files.items():
    print(f"  {s}: {len(files)} files")

# SAH threshold at 250hPa — we need to determine empirically
# First check a single file to understand the range
ds_test = xr.open_dataset(cam_files["Plus15"][0])
da_test = roll_lon(ds_test, "zg")
plev = da_test.plev.values
print(f"  Pressure levels (Pa): {plev}")
# Z250 = plev=25000, Z500 = plev=50000
z250_test = da_test.sel(plev=25000).isel(time=slice(180, 240)).mean("time").values
z500_test = da_test.sel(plev=50000).isel(time=slice(180, 240)).mean("time").values
lats_c = da_test.lat.values; lons_c = da_test.lon.values
ds_test.close()

# Find empirical SAH threshold at 250hPa
# In ERA5: Z200 SAH threshold = 12520 gpm
# At 250hPa, geopotential is lower. Check range over the SAH region (20-40N, 40-120E)
lat_m = (lats_c >= 20) & (lats_c <= 40)
lon_m = (lons_c >= 40) & (lons_c <= 120)
z250_sah = z250_test[np.ix_(lat_m, lon_m)]
print(f"  Z250 over SAH region (20-40N, 40-120E): "
      f"mean={np.nanmean(z250_sah):.0f}, max={np.nanmax(z250_sah):.0f}, "
      f"P90={np.nanpercentile(z250_sah, 90):.0f}")
# Use the max as reference to set a reasonable threshold
# We'll define SAH at 250hPa as the contour enclosing the high-pressure system
SAH_TH_250 = round(np.nanpercentile(z250_sah, 75) / 10) * 10  # round to nearest 10
print(f"  Using SAH threshold at 250hPa: {SAH_TH_250} gpm (P75 of SAH region)")

cam_results = {}
for scen, files in cam_files.items():
    sah_east_list, wnp_west_list, wnp_north_list = [], [], []
    sah_north_list = []
    for fi, f in enumerate(files):
        try:
            ds = xr.open_dataset(f)
            da = roll_lon(ds, "zg")
            lats = da.lat.values; lons = da.lon.values
            t = pd.to_datetime(da.time.values)
            ja = (t.month >= 7) & (t.month <= 8)
            if ja.sum() == 0:
                ds.close(); continue
            z250_ja = da.sel(plev=25000).isel(time=ja).mean("time").values
            z500_ja = da.sel(plev=50000).isel(time=ja).mean("time").values

            sah_east_list.append(find_bnd(z250_ja, SAH_TH_250, lats, lons, 30, 40, "east", 40, 160))
            wnp_west_list.append(find_bnd(z500_ja, WNP_TH, lats, lons, 30, 40, "west", 90, 160))
            wnp_north_list.append(find_north(z500_ja, WNP_TH, lats, lons, 115, 145))

            # SAH northernmost in 115-145E at 250hPa
            lon_mask = (lons >= 115) & (lons <= 145)
            sah_mask = z250_ja[:, lon_mask] >= SAH_TH_250
            if sah_mask.any():
                row_any = sah_mask.any(axis=1)
                idx = np.where(row_any)[0]
                sah_north_list.append(np.max(lats[idx]) if len(idx) > 0 else np.nan)
            else:
                sah_north_list.append(np.nan)

            ds.close()
        except Exception as e:
            print(f"    Error {f}: {e}")
            continue
        if (fi + 1) % 20 == 0:
            print(f"    {scen}: {fi+1}/{len(files)}", flush=True)

    cam_results[scen] = {
        "sah_east": np.array(sah_east_list),
        "wnp_west": np.array(wnp_west_list),
        "wnp_north": np.array(wnp_north_list),
        "sah_north": np.array(sah_north_list),
    }
    se = cam_results[scen]["sah_east"]
    ww = cam_results[scen]["wnp_west"]
    wn = cam_results[scen]["wnp_north"]
    sn = cam_results[scen]["sah_north"]
    print(f"  {scen} (n={len(se)}): SAH east={np.nanmean(se):.1f}E, "
          f"WNPSH west={np.nanmean(ww):.1f}E, "
          f"WNPSH north={np.nanmean(wn):.1f}N, "
          f"SAH north={np.nanmean(sn):.1f}N")

print("\n--- CAM4 Plus2.0 vs Plus1.5 shifts ---")
for metric, label in [("sah_east", "SAH east (Z250, 30-40N)"),
                       ("wnp_west", "WNPSH west (Z500, 30-40N)"),
                       ("wnp_north", "WNPSH north (Z500, 115-145E)"),
                       ("sah_north", "SAH north (Z250, 115-145E)")]:
    p15 = cam_results["Plus15"][metric]
    p20 = cam_results["Plus20"][metric]
    p15 = p15[np.isfinite(p15)]
    p20 = p20[np.isfinite(p20)]
    t_val, pv = stats.ttest_ind(p15, p20, equal_var=False)
    sig = "***" if pv < 0.001 else "**" if pv < 0.01 else "*" if pv < 0.05 else "n.s."
    delta = np.mean(p20) - np.mean(p15)
    print(f"  {label}:")
    print(f"    Plus1.5: {np.mean(p15):7.2f} +/- {np.std(p15, ddof=1):.2f} (n={len(p15)})")
    print(f"    Plus2.0: {np.mean(p20):7.2f} +/- {np.std(p20, ddof=1):.2f} (n={len(p20)})")
    print(f"    Delta:   {delta:+.2f} (p={pv:.4f}) {sig}")

print("\nDone.")
