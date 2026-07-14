#!/usr/bin/env python3
"""CMIP6 MMLEA: SAH/WNPSH boundary changes — Historical vs SSP scenarios.
CanESM5 Large Ensemble (monthly zg, 19 plev).
Compares hist (1982-2014) vs SSP end-century (2070-2100).
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np, xarray as xr, pandas as pd
from scipy import stats
from glob import glob
import warnings; warnings.filterwarnings("ignore")

MMLEA = "/data2/minseok7kim/CMIP6_MMLEA"
SAH_TH = 12520
WNP_TH = 5880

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

def process_file(f, y0, y1):
    """Process one zg file: return JA-mean boundaries for period y0-y1."""
    ds = xr.open_dataset(f)
    lats = ds.lat.values; lons = ds.lon.values
    if lons.max() > 180:
        lons = ((lons + 180) % 360) - 180
        sort_idx = np.argsort(lons); lons = lons[sort_idx]
        needs_roll = True
    else:
        needs_roll = False; sort_idx = None

    times = ds.time.values
    try:
        t_year = pd.to_datetime(times).year
        t_month = pd.to_datetime(times).month
    except Exception:
        t_year = np.array([tt.year for tt in times])
        t_month = np.array([tt.month for tt in times])
    mask = (t_year >= y0) & (t_year <= y1) & (t_month >= 7) & (t_month <= 8)
    if mask.sum() == 0:
        ds.close(); return None

    z200 = ds.zg.sel(plev=20000).isel(time=mask).mean("time").values
    z500 = ds.zg.sel(plev=50000).isel(time=mask).mean("time").values
    ds.close()

    if needs_roll:
        z200 = z200[:, sort_idx]; z500 = z500[:, sort_idx]

    return {
        "sah_east": find_bnd(z200, SAH_TH, lats, lons, 30, 40, "east", 40, 160),
        "wnp_west": find_bnd(z500, WNP_TH, lats, lons, 30, 40, "west", 90, 160),
        "wnp_north": find_north(z500, WNP_TH, lats, lons, 115, 145),
        "sah_north": find_north(z200, SAH_TH, lats, lons, 115, 145),
    }

# ================================================================
# CanESM5
# ================================================================
print("=" * 70)
print("CanESM5 Large Ensemble")
print("=" * 70)

can_base = f"{MMLEA}/CanESM5/monthly"

# Use raw_nc directly (sorted_link_nc symlinks may be broken)
hist_files = sorted(glob(f"{can_base}/01.3.raw_nc/zg_*historical*.nc"))
if not hist_files:
    hist_files = sorted(glob(f"{can_base}/02.2.sorted_link_nc/historical/Amon/zg/CanESM5/zg_*.nc"))
print(f"Historical: {len(hist_files)} files")

ssp_configs = {}
for scen in ["ssp126", "ssp245", "ssp370", "ssp585"]:
    f_raw = sorted(glob(f"{can_base}/01.3.raw_nc/zg_*{scen}*.nc"))
    if not f_raw:
        f_raw = sorted(glob(f"{can_base}/02.2.sorted_link_nc/{scen}/Amon/zg/CanESM5/zg_*.nc"))
    ssp_configs[scen] = f_raw
    print(f"{scen}: {len(f_raw)} files")

results = {}

# Historical (1982-2014)
print("\nProcessing Historical (1982-2014)...", flush=True)
hist_res = []
for fi, f in enumerate(hist_files):
    r = process_file(f, 1982, 2014)
    if r: hist_res.append(r)
    if (fi+1) % 10 == 0: print(f"  hist: {fi+1}/{len(hist_files)}", flush=True)
results["hist"] = hist_res
print(f"  hist: {len(hist_res)} ensembles processed")

# SSP (2070-2100)
for scen, files in ssp_configs.items():
    print(f"\nProcessing {scen} (2070-2100)...", flush=True)
    ssp_res = []
    for fi, f in enumerate(files):
        r = process_file(f, 2070, 2100)
        if r: ssp_res.append(r)
        if (fi+1) % 10 == 0: print(f"  {scen}: {fi+1}/{len(files)}", flush=True)
    results[scen] = ssp_res
    print(f"  {scen}: {len(ssp_res)} ensembles processed")

# ================================================================
# Summary
# ================================================================
print("\n" + "=" * 70)
print("CanESM5: Historical vs SSP end-century (2070-2100)")
print("=" * 70)

for metric, label, unit in [
    ("sah_east", "SAH east (Z200, 30-40N)", "E"),
    ("wnp_west", "WNPSH west (Z500, 30-40N)", "E"),
    ("wnp_north", "WNPSH north (Z500, 115-145E)", "N"),
    ("sah_north", "SAH north (Z200, 115-145E)", "N"),
]:
    print(f"\n--- {label} ---")
    print(f"  {'Scenario':<12s} {'Mean':>8s} {'Std':>8s} {'n':>4s} {'Delta':>8s} {'p':>8s} {'sig':>5s}")

    hist_vals = np.array([r[metric] for r in results["hist"]])
    hist_vals = hist_vals[np.isfinite(hist_vals)]
    print(f"  {'Historical':<12s} {np.mean(hist_vals):>7.1f}{unit} {np.std(hist_vals,ddof=1):>7.1f} {len(hist_vals):>4d}")

    for scen in ["ssp126", "ssp245", "ssp370", "ssp585"]:
        if scen not in results or not results[scen]: continue
        ssp_vals = np.array([r[metric] for r in results[scen]])
        ssp_vals = ssp_vals[np.isfinite(ssp_vals)]
        if len(ssp_vals) < 2: continue
        t_val, pv = stats.ttest_ind(hist_vals, ssp_vals, equal_var=False)
        sig = "***" if pv < 0.001 else "**" if pv < 0.01 else "*" if pv < 0.05 else ""
        delta = np.mean(ssp_vals) - np.mean(hist_vals)
        print(f"  {scen:<12s} {np.mean(ssp_vals):>7.1f}{unit} {np.std(ssp_vals,ddof=1):>7.1f} "
              f"{len(ssp_vals):>4d} {delta:>+7.1f} {pv:>8.4f} {sig:>5s}")

print("\nDone.")
