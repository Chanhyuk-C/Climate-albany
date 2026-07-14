#!/usr/bin/env python3
"""HAPPI multi-model: SAH/WNPSH boundary changes under 1.5/2.0C warming.
Models: ECHAM6 (Z500), NorESM (Z500), MIROC5 (Z250+Z500), CAM4 (Z250+Z500), CanAM4 (Z250+Z500)
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np, xarray as xr, re
from scipy import stats
from glob import glob
from collections import defaultdict
import warnings; warnings.filterwarnings("ignore")

DONE = "/data2/minseok7kim/HAPPI/mskim/03.1.done"
EXTRACT = "/tmp/happi_extract"
WNP_TH = 5880

def get_months(da):
    times = da.time.values
    try:
        import pandas as pd
        return pd.to_datetime(times).month
    except Exception:
        return np.array([t.month for t in times])

def roll_lon(ds, var):
    da = ds[var]
    da = da.assign_coords(lon=((da.lon + 180) % 360) - 180).sortby("lon")
    return da

def try_roll(ds, var):
    da = ds[var]
    lon_name = [c for c in da.dims if "lon" in c.lower()][0]
    lat_name = [c for c in da.dims if "lat" in c.lower()][0]
    if da[lon_name].values.max() > 180:
        da = da.assign_coords({lon_name: ((da[lon_name] + 180) % 360) - 180}).sortby(lon_name)
    return da, lat_name, lon_name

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

def compute_sah_th(files, plev_val=25000):
    """Compute SAH threshold at given plev from first 3 files."""
    z_samples = []
    for f in files[:3]:
        ds = xr.open_dataset(f)
        da, lat_n, lon_n = try_roll(ds, "zg")
        months = get_months(da)
        ja = (months >= 7) & (months <= 8)
        if ja.sum() == 0: ds.close(); continue
        z_samples.append(da.sel(plev=plev_val).isel(time=ja).mean("time").values)
        lats = da[lat_n].values; lons = da[lon_n].values
        ds.close()
    if not z_samples:
        return None, None, None
    z_clim = np.mean(z_samples, axis=0)
    lat_m = (lats >= 20) & (lats <= 40)
    lon_m = (lons >= 40) & (lons <= 120)
    th = round(np.nanpercentile(z_clim[np.ix_(lat_m, lon_m)], 80) / 10) * 10
    return th, lats, lons

def process_files_z500only(files, label):
    """Process files with Z500 only (ECHAM6, NorESM)."""
    wnp_west, wnp_north = [], []
    for fi, f in enumerate(files):
        ds = xr.open_dataset(f)
        vname = "zg500" if "zg500" in ds else "zg"
        da, lat_n, lon_n = try_roll(ds, vname)
        lats = da[lat_n].values; lons = da[lon_n].values
        months = get_months(da)
        ja = (months >= 7) & (months <= 8)
        if ja.sum() == 0: ds.close(); continue
        if "plev" in da.dims:
            z500 = da.sel(plev=50000).isel(time=ja).mean("time").values
        else:
            z500 = da.isel(time=ja).mean("time").values
        wnp_west.append(find_bnd(z500, WNP_TH, lats, lons, 30, 40, "west", 90, 160))
        wnp_north.append(find_north(z500, WNP_TH, lats, lons, 115, 145))
        ds.close()
        if (fi + 1) % 20 == 0: print(f"    {label}: {fi+1}/{len(files)}", flush=True)
    return {"wnp_west": np.array(wnp_west), "wnp_north": np.array(wnp_north)}

def process_files_multilev(files, sah_th, label):
    """Process files with Z250+Z500 (CAM4, MIROC5, CanAM4)."""
    sah_east, wnp_west, wnp_north, sah_north = [], [], [], []
    for fi, f in enumerate(files):
        try:
            ds = xr.open_dataset(f)
            da, lat_n, lon_n = try_roll(ds, "zg")
            lats = da[lat_n].values; lons = da[lon_n].values
            months = get_months(da)
            ja = (months >= 7) & (months <= 8)
            if ja.sum() == 0: ds.close(); continue
            z250 = da.sel(plev=25000).isel(time=ja).mean("time").values
            z500 = da.sel(plev=50000).isel(time=ja).mean("time").values
            sah_east.append(find_bnd(z250, sah_th, lats, lons, 30, 40, "east", 40, 160))
            wnp_west.append(find_bnd(z500, WNP_TH, lats, lons, 30, 40, "west", 90, 160))
            wnp_north.append(find_north(z500, WNP_TH, lats, lons, 115, 145))
            lon_m = (lons >= 115) & (lons <= 145)
            sah_m = z250[:, lon_m] >= sah_th
            if sah_m.any():
                idx = np.where(sah_m.any(axis=1))[0]
                sah_north.append(np.max(lats[idx]) if len(idx) > 0 else np.nan)
            else:
                sah_north.append(np.nan)
            ds.close()
        except Exception as e:
            continue
        if (fi + 1) % 20 == 0: print(f"    {label}: {fi+1}/{len(files)}", flush=True)
    return {"sah_east": np.array(sah_east), "wnp_west": np.array(wnp_west),
            "wnp_north": np.array(wnp_north), "sah_north": np.array(sah_north)}

def process_miroc5_runs(base_dir, sah_th, label):
    """MIROC5: yearly files need grouping by run, then JA mean per run."""
    files = sorted(glob(f"{base_dir}/*.nc"))
    if not files: return {"sah_east": np.array([]), "wnp_west": np.array([]),
                          "wnp_north": np.array([]), "sah_north": np.array([])}
    # Group by run
    runs = defaultdict(list)
    for f in files:
        m = re.search(r'run(\d+)_', f)
        if m: runs[m.group(1)].append(f)

    sah_east, wnp_west, wnp_north, sah_north = [], [], [], []
    for ri, (run_id, run_files) in enumerate(sorted(runs.items())):
        try:
            # Open all yearly files for this run, take JA mean
            z250_ja_all, z500_ja_all = [], []
            for f in sorted(run_files):
                ds = xr.open_dataset(f)
                da, lat_n, lon_n = try_roll(ds, "zg")
                lats = da[lat_n].values; lons = da[lon_n].values
                months = get_months(da)
                ja = (months >= 7) & (months <= 8)
                if ja.sum() > 0:
                    z250_ja_all.append(da.sel(plev=25000).isel(time=ja).mean("time").values)
                    z500_ja_all.append(da.sel(plev=50000).isel(time=ja).mean("time").values)
                ds.close()
            if not z250_ja_all: continue
            z250_mean = np.mean(z250_ja_all, axis=0)
            z500_mean = np.mean(z500_ja_all, axis=0)

            sah_east.append(find_bnd(z250_mean, sah_th, lats, lons, 30, 40, "east", 40, 160))
            wnp_west.append(find_bnd(z500_mean, WNP_TH, lats, lons, 30, 40, "west", 90, 160))
            wnp_north.append(find_north(z500_mean, WNP_TH, lats, lons, 115, 145))
            lon_m = (lons >= 115) & (lons <= 145)
            sah_m = z250_mean[:, lon_m] >= sah_th
            if sah_m.any():
                idx = np.where(sah_m.any(axis=1))[0]
                sah_north.append(np.max(lats[idx]) if len(idx) > 0 else np.nan)
            else:
                sah_north.append(np.nan)
        except Exception as e:
            print(f"    MIROC5 run{run_id} error: {e}")
            continue
    print(f"    {label}: {len(sah_east)} runs processed", flush=True)
    return {"sah_east": np.array(sah_east), "wnp_west": np.array(wnp_west),
            "wnp_north": np.array(wnp_north), "sah_north": np.array(sah_north)}


# ================================================================
# Process all models
# ================================================================
all_results = {}

# --- ECHAM6 (Z500 only, has baseline) ---
print("=" * 70)
print("1. ECHAM6-3-LR (Z500 only)")
print("=" * 70)
echam_base = f"{DONE}/zg500/ECHAM6-3-LR"
for scen, sdir in [("Hist", "All-Hist"), ("P15", "Plus15-Future"), ("P20", "Plus20-Future")]:
    files = sorted(glob(f"{echam_base}/{sdir}/zg500_*_run*.nc"))
    print(f"  {scen}: {len(files)} files")
    all_results[("ECHAM6", scen)] = process_files_z500only(files, f"ECHAM6-{scen}")

# --- NorESM (Z500 only, no baseline) ---
print("=" * 70)
print("2. NorESM1-HAPPI (Z500 only)")
print("=" * 70)
nor_base = f"{DONE}/zg/NorESM1-HAPPI"
for scen, sdir in [("P15", "Plus15-Future"), ("P20", "Plus20-Future")]:
    files = sorted(glob(f"{nor_base}/{sdir}/zg_*_run*.nc"))
    print(f"  {scen}: {len(files)} files")
    all_results[("NorESM", scen)] = process_files_z500only(files, f"NorESM-{scen}")

# --- MIROC5 (Z250+Z500, from extracted tars) ---
print("=" * 70)
print("3. MIROC5 (Z250+Z500, extracted from tar)")
print("=" * 70)
# Compute SAH threshold from MIROC5 Plus15 data
miroc_p15_files = sorted(glob(f"{EXTRACT}/MIROC5/Plus15/*.nc"))
miroc_sah_th, _, _ = compute_sah_th(miroc_p15_files, 25000)
print(f"  MIROC5 SAH threshold at 250hPa: {miroc_sah_th} gpm")
for scen, sdir in [("P15", "Plus15"), ("P20", "Plus20")]:
    print(f"  {scen}:")
    all_results[("MIROC5", scen)] = process_miroc5_runs(
        f"{EXTRACT}/MIROC5/{sdir}", miroc_sah_th, f"MIROC5-{scen}")

# --- CAM4 (Z250+Z500, already computed but redo for consistency) ---
print("=" * 70)
print("4. CAM4-2degree (Z250+Z500)")
print("=" * 70)
cam_base_done = f"{DONE}/zg/CAM4-2degree"
cam_p15 = sorted(glob(f"{cam_base_done}/Plus15-Future/zg_*_ens*_*.nc"))
cam_sah_th, _, _ = compute_sah_th(cam_p15, 25000)
print(f"  CAM4 SAH threshold at 250hPa: {cam_sah_th} gpm")
for scen, sdir in [("P15", "Plus15-Future"), ("P20", "Plus20-Future")]:
    files = sorted(glob(f"{cam_base_done}/{sdir}/zg_*_ens*_*.nc"))
    print(f"  {scen}: {len(files)} files")
    all_results[("CAM4", scen)] = process_files_multilev(files, cam_sah_th, f"CAM4-{scen}")

# --- CanAM4 (Z250+Z500, from extracted tars — very few) ---
print("=" * 70)
print("5. CanAM4 (Z250+Z500, extracted)")
print("=" * 70)
can_p15 = sorted(glob(f"{EXTRACT}/CanAM4/Plus15/*.nc"))
if can_p15:
    can_sah_th, _, _ = compute_sah_th(can_p15, 25000)
    print(f"  CanAM4 SAH threshold at 250hPa: {can_sah_th} gpm")
    for scen, sdir in [("P15", "Plus15"), ("P20", "Plus20")]:
        files = sorted(glob(f"{EXTRACT}/CanAM4/{sdir}/*.nc"))
        print(f"  {scen}: {len(files)} files")
        if files:
            all_results[("CanAM4", scen)] = process_files_multilev(files, can_sah_th, f"CanAM4-{scen}")
else:
    print("  No CanAM4 data available")


# ================================================================
# SUMMARY TABLE
# ================================================================
print("\n" + "=" * 70)
print("MULTI-MODEL SUMMARY: Plus1.5 vs Plus2.0 boundary shifts")
print("=" * 70)

models_with_z250 = []
models_with_z500 = []

for metric, label, unit in [
    ("wnp_west", "WNPSH west (Z500, 30-40N)", "E"),
    ("wnp_north", "WNPSH north (Z500, 115-145E)", "N"),
    ("sah_east", "SAH east (Z250, 30-40N)", "E"),
    ("sah_north", "SAH north (Z250, 115-145E)", "N"),
]:
    print(f"\n--- {label} ---")
    print(f"  {'Model':<12s} {'Plus1.5':>12s} {'Plus2.0':>12s} {'Delta':>10s} {'p':>8s} {'sig':>5s} {'n15':>4s} {'n20':>4s}")
    deltas = []
    for model in ["ECHAM6", "NorESM", "MIROC5", "CAM4", "CanAM4"]:
        k15 = (model, "P15"); k20 = (model, "P20")
        if k15 not in all_results or k20 not in all_results: continue
        r15 = all_results[k15]; r20 = all_results[k20]
        if metric not in r15 or metric not in r20: continue
        p15 = r15[metric]; p20 = r20[metric]
        p15 = p15[np.isfinite(p15)]; p20 = p20[np.isfinite(p20)]
        if len(p15) < 2 or len(p20) < 2: continue
        t_val, pv = stats.ttest_ind(p15, p20, equal_var=False)
        sig = "***" if pv < 0.001 else "**" if pv < 0.01 else "*" if pv < 0.05 else ""
        delta = np.mean(p20) - np.mean(p15)
        deltas.append(delta)
        print(f"  {model:<12s} {np.mean(p15):>10.1f}{unit:>2s} {np.mean(p20):>10.1f}{unit:>2s} "
              f"{delta:>+8.1f}  {pv:>8.4f} {sig:>5s} {len(p15):>4d} {len(p20):>4d}")
    if deltas:
        print(f"  {'MMM':<12s} {'':>12s} {'':>12s} {np.mean(deltas):>+8.1f}  (multi-model mean)")
        agree = sum(1 for d in deltas if np.sign(d) == np.sign(np.mean(deltas)))
        print(f"  {'Agreement':<12s} {agree}/{len(deltas)} models agree on sign")

# ECHAM6 baseline comparison
print("\n--- ECHAM6 baseline (All-Hist) comparison ---")
for metric, label in [("wnp_west", "WNPSH west"), ("wnp_north", "WNPSH north (115-145E)")]:
    hist = all_results.get(("ECHAM6", "Hist"), {}).get(metric)
    p15 = all_results.get(("ECHAM6", "P15"), {}).get(metric)
    p20 = all_results.get(("ECHAM6", "P20"), {}).get(metric)
    if hist is None: continue
    hist = hist[np.isfinite(hist)]; p15 = p15[np.isfinite(p15)]; p20 = p20[np.isfinite(p20)]
    if len(hist) < 2: continue
    _, pv1 = stats.ttest_ind(hist, p15, equal_var=False)
    _, pv2 = stats.ttest_ind(hist, p20, equal_var=False)
    sig1 = "***" if pv1 < 0.001 else "**" if pv1 < 0.01 else "*" if pv1 < 0.05 else ""
    sig2 = "***" if pv2 < 0.001 else "**" if pv2 < 0.01 else "*" if pv2 < 0.05 else ""
    print(f"  {label}: Hist={np.mean(hist):.1f}, P15={np.mean(p15):.1f} ({np.mean(p15)-np.mean(hist):+.1f}{sig1}), "
          f"P20={np.mean(p20):.1f} ({np.mean(p20)-np.mean(hist):+.1f}{sig2})")

print("\nDone.")
