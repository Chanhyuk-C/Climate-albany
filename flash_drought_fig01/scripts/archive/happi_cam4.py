#!/usr/bin/env python3
"""HAPPI CAM4-2degree: SAH (Z250) + WNPSH (Z500) under Plus15 vs Plus20."""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np, xarray as xr
from scipy import stats
from glob import glob
import warnings; warnings.filterwarnings("ignore")

DONE = "/data2/minseok7kim/HAPPI/mskim/03.1.done"
WNP_TH = 5880

def roll_lon(ds, var):
    da = ds[var]
    da = da.assign_coords(lon=((da.lon + 180) % 360) - 180).sortby("lon")
    return da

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
    sub = z2d[:, lon_m]
    mk = sub >= thresh
    if not mk.any(): return np.nan
    row_any = mk.any(axis=1)
    idx = np.where(row_any)[0]
    return np.max(lats[idx]) if len(idx) > 0 else np.nan

cam_base = f"{DONE}/zg/CAM4-2degree"
cam_files = {
    "Plus15": sorted(glob(f"{cam_base}/Plus15-Future/zg_*_ens*_*.nc")),
    "Plus20": sorted(glob(f"{cam_base}/Plus20-Future/zg_*_ens*_*.nc")),
}
for s, files in cam_files.items():
    print(f"{s}: {len(files)} files")

# Determine SAH threshold at 250hPa from 5-ens climatology
print("Computing SAH threshold from 5-ens climatology...", flush=True)
z250_samples = []
for f in cam_files["Plus15"][:5]:
    ds = xr.open_dataset(f)
    da = roll_lon(ds, "zg")
    times = da.time.values
    months = np.array([t.month for t in times])
    ja = (months >= 7) & (months <= 8)
    z250_samples.append(da.sel(plev=25000).isel(time=ja).mean("time").values)
    lats = da.lat.values; lons = da.lon.values
    ds.close()
z250_clim = np.mean(z250_samples, axis=0)

lat_m = (lats >= 20) & (lats <= 40)
lon_m = (lons >= 40) & (lons <= 120)
z250_sah = z250_clim[np.ix_(lat_m, lon_m)]
print(f"Z250 SAH region: mean={np.nanmean(z250_sah):.0f}, max={np.nanmax(z250_sah):.0f}, "
      f"P80={np.nanpercentile(z250_sah, 80):.0f}")
SAH_TH = round(np.nanpercentile(z250_sah, 80) / 10) * 10
print(f"SAH threshold at 250hPa: {SAH_TH} gpm")

# Process all ensembles
results = {}
for scen, files in cam_files.items():
    sah_east, wnp_west, wnp_north, sah_north = [], [], [], []
    for fi, f in enumerate(files):
        try:
            ds = xr.open_dataset(f)
            da = roll_lon(ds, "zg")
            times = da.time.values
            months = np.array([t.month for t in times])
            ja = (months >= 7) & (months <= 8)
            if ja.sum() == 0:
                ds.close(); continue
            z250_ja = da.sel(plev=25000).isel(time=ja).mean("time").values
            z500_ja = da.sel(plev=50000).isel(time=ja).mean("time").values

            sah_east.append(find_bnd(z250_ja, SAH_TH, lats, lons, 30, 40, "east", 40, 160))
            wnp_west.append(find_bnd(z500_ja, WNP_TH, lats, lons, 30, 40, "west", 90, 160))
            wnp_north.append(find_north(z500_ja, WNP_TH, lats, lons, 115, 145))

            lon_mask = (lons >= 115) & (lons <= 145)
            sah_m = z250_ja[:, lon_mask] >= SAH_TH
            if sah_m.any():
                idx = np.where(sah_m.any(axis=1))[0]
                sah_north.append(np.max(lats[idx]) if len(idx) > 0 else np.nan)
            else:
                sah_north.append(np.nan)
            ds.close()
        except Exception as e:
            print(f"  Error: {e}")
            continue
        if (fi + 1) % 20 == 0:
            print(f"  {scen}: {fi+1}/{len(files)}", flush=True)

    results[scen] = {
        "sah_east": np.array(sah_east),
        "wnp_west": np.array(wnp_west),
        "wnp_north": np.array(wnp_north),
        "sah_north": np.array(sah_north),
    }
    print(f"{scen} (n={len(sah_east)}): SAH_e={np.nanmean(sah_east):.1f}E, "
          f"WNP_w={np.nanmean(wnp_west):.1f}E, WNP_n={np.nanmean(wnp_north):.1f}N, "
          f"SAH_n={np.nanmean(sah_north):.1f}N")

print("\n" + "=" * 70)
print("CAM4-2degree: Plus2.0 vs Plus1.5 boundary shifts")
print("=" * 70)
for metric, label, unit in [
    ("sah_east", "SAH east (Z250, 30-40N)", "E"),
    ("wnp_west", "WNPSH west (Z500, 30-40N)", "E"),
    ("wnp_north", "WNPSH north (Z500, 115-145E)", "N"),
    ("sah_north", "SAH north (Z250, 115-145E)", "N"),
]:
    p15 = results["Plus15"][metric]; p15 = p15[np.isfinite(p15)]
    p20 = results["Plus20"][metric]; p20 = p20[np.isfinite(p20)]
    t_val, pv = stats.ttest_ind(p15, p20, equal_var=False)
    sig = "***" if pv < 0.001 else "**" if pv < 0.01 else "*" if pv < 0.05 else "n.s."
    delta = np.mean(p20) - np.mean(p15)
    print(f"\n{label}:")
    print(f"  Plus1.5: {np.mean(p15):7.2f} +/- {np.std(p15,ddof=1):.2f} deg{unit} (n={len(p15)})")
    print(f"  Plus2.0: {np.mean(p20):7.2f} +/- {np.std(p20,ddof=1):.2f} deg{unit} (n={len(p20)})")
    print(f"  Delta:   {delta:+.2f} deg (p={pv:.4f}) {sig}")

print("\nDone.")
