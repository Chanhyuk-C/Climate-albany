#!/usr/bin/env python3
"""
Fig_CHI_Compound_Intensity.py
─────────────────────────────────────────────────────────────────────────────
Compound HFD Intensity (CHI) Analysis for East Asia — JA 1982–2025

Defines:
  CHI = 0.5 × SM_deficit_z + 0.5 × VPD_z
  where both components are computed ONLY during active HFD events.

Scientific basis:
  - Mo & Lettenmaier (2015, J. Hydrometeorol.): heat-wave-driven flash drought
  - Otkin et al. (2018, BAMS): ESR-based flash drought intensity
  - Christian et al. (2019, GRL): global flash drought distribution & intensity
  - Zscheischler et al. (2020, Nat. Rev. Earth Environ.): compound events
  - Pendergrass et al. (2020, NCC): rapid intensification challenge
  - Fischer & Knutti (2015, NCC): compound hot-dry events increase
  - Sherwood & Fu (2014, Science): VPD amplification under warming

6-panel figure:
  (a) Map: CHI Sen slope/decade  (b) CHI regional time series
  (c) SM-deficit vs VPD trend decomposition  (d) CHI ~ ZE (S. China)
  (e) CHI ~ EAJI (Korea-Japan)   (f) Unprecedented event ranking

Outputs → FINAL_QUALITY/
  Fig_CHI_compound_intensity.png / .pdf
  chi_compound_intensity_regional_metrics.csv
─────────────────────────────────────────────────────────────────────────────
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import sys
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats
from scipy.stats import kendalltau, theilslopes
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter

# ============================================================
# PATHS
# ============================================================
BASE  = Path("/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought")
QUAL  = BASE / "004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY"
STDIR = QUAL / "scripts"

HFD_FILE = BASE / "003.Heatwave_Prcp/000.data/02.For_Satellite/ERA5-land_RZ_pentad_Flash_drought_19802025.nc"
SM_FILE  = Path("/data1/backup/ChanhyukChoi/005.ERA5-land/pentad/ERA5-Land_swvl_pentad_19802025.nc")
VPD_FILE = Path("/data1/backup/ChanhyukChoi/001.SPS_personal/00.OBS/Daily_Soilmoisture/06.NoahMP/Make_pentad_for_DL/ERA5_INPUT_pentad_19802025.nc")
ZE_CSV   = BASE / "004.Teleconnection/figure01/EastAsia/true_vertical_overlap/candidate_indices_5880.csv"
U_DIR    = Path("/data1/ERA5/pressure_level/monthly_1.0/u_component_of_wind/dataset")

# ============================================================
# CONSTANTS
# ============================================================
YEAR0, YEAR1   = 1982, 2025
YEARS          = np.arange(YEAR0, YEAR1 + 1)
BASE_Y0, BASE_Y1 = 1982, 2020

# East Asia domain
LAT0, LAT1, LON0, LON1 = 15.0, 65.0, 65.0, 150.0
MAP_EXT = [LON0, LON1, LAT0, LAT1]

REGIONS = {
    "Mongolia":    {"lat": (38, 50), "lon": (80, 115)},
    "S. China":    {"lat": (20, 35), "lon": (95, 122)},
    "Korea-Japan": {"lat": (30, 40), "lon": (125, 142)},
}
RCOLS = {"Mongolia": "#555555", "S. China": "#C83E4D", "Korea-Japan": "#2F6FB0"}

# ============================================================
# STYLE (match existing figures)
# ============================================================
plt.rcParams.update({
    "font.family":       "sans-serif",
    "font.size":         11,
    "axes.labelsize":    11,
    "axes.titlesize":    12,
    "xtick.labelsize":   10,
    "ytick.labelsize":   10,
    "legend.fontsize":   10,
    "axes.spines.top":   False,
    "axes.spines.right": False,
})

# ============================================================
# UTILITY FUNCTIONS
# ============================================================
def fdr_bh(pvals, alpha=0.05):
    flat = pvals.ravel()
    n = flat.size
    order = np.argsort(flat)
    adj = flat[order] * n / (np.arange(n) + 1)
    adj_min = np.minimum.accumulate(adj[::-1])[::-1]
    rej = np.zeros(n, dtype=bool)
    rej[order] = adj_min <= alpha
    return rej.reshape(pvals.shape)


def grid_sen_mk(arr, years, min_valid=20):
    """Per-pixel Sen slope (/decade) and MK p-value. arr: (years, lat, lon)."""
    ny, nlat, nlon = arr.shape
    slopes = np.full((nlat, nlon), np.nan)
    pvals  = np.full((nlat, nlon), np.nan)
    flat   = arr.reshape(ny, -1)
    for j in range(flat.shape[1]):
        x = flat[:, j]
        good = np.isfinite(x)
        if good.sum() < min_valid:
            continue
        slopes.flat[j] = theilslopes(x[good], years[good]).slope * 10.0
        _, pvals.flat[j] = kendalltau(years[good], x[good])
    return slopes, pvals


def block_bootstrap_sen(x, years, nboot=2000, block=5, seed=42):
    rng  = np.random.default_rng(seed)
    good = np.isfinite(x)
    xg, yg = x[good], years[good]
    n    = len(xg)
    if n < 3:
        return np.nan, np.nan, [np.nan, np.nan]
    obs  = theilslopes(xg, yg).slope * 10.0
    fity = np.poly1d(np.polyfit(yg, xg, 1))(yg)
    resid = xg - fity
    nb    = int(np.ceil(n / block))
    cis   = np.empty(nboot)
    nuls  = np.empty(nboot)
    for i in range(nboot):
        starts = rng.integers(0, max(1, n - block + 1), size=nb)
        idx    = np.concatenate([np.arange(s, min(s + block, n)) for s in starts])[:n]
        rs     = resid[idx]
        cis[i] = theilslopes(fity + rs, yg).slope * 10.0
        nuls[i]= theilslopes(np.nanmean(xg) + rs, yg).slope * 10.0
    p  = (np.sum(np.abs(nuls) >= abs(obs)) + 1) / (nboot + 1)
    ci = np.percentile(cis, [2.5, 97.5])
    return obs, p, ci


def area_wt_mean(arr3d, lats, lons, lat_range, lon_range, land):
    """Cosine-lat weighted mean over region. arr3d: (years, lat, lon)."""
    mask_lat = (lats >= lat_range[0]) & (lats <= lat_range[1])
    mask_lon = (lons >= lon_range[0]) & (lons <= lon_range[1])
    sub  = arr3d[:, mask_lat, :][:, :, mask_lon]
    lsub = land[mask_lat, :][:, mask_lon]
    wlat = np.cos(np.deg2rad(lats[mask_lat]))
    wt   = (wlat[:, None] * lsub).astype(np.float32)
    out  = np.full(arr3d.shape[0], np.nan)
    for i in range(arr3d.shape[0]):
        s = sub[i]
        m = np.isfinite(s)
        w = wt * m
        ws = w.sum()
        if ws > 0:
            out[i] = (s[m] * w[m]).sum() / ws
    return out


# ============================================================
# STEP 1 — LOAD DATA (EA domain, JA only)
# ============================================================
print("Loading data...", flush=True)

# HFD binary (1982–2025)
with xr.open_dataset(HFD_FILE) as ds:
    hfd_all = ds["HFD"].sel(
        lat=slice(LAT0, LAT1), lon=slice(LON0, LON1),
        time=slice(f"{YEAR0}-01-01", f"{YEAR1}-12-31")
    )
    hfd_ja  = hfd_all.isel(time=hfd_all.time.dt.month.isin([7, 8]))
    hfd_np  = hfd_ja.values.astype(np.float32)   # (T_ja, lat, lon)
    times_ja = pd.DatetimeIndex(hfd_ja.time.values)
    lats     = hfd_ja.lat.values.astype(np.float32)
    lons     = hfd_ja.lon.values.astype(np.float32)

nlat, nlon = len(lats), len(lons)
print(f"  HFD shape (JA): {hfd_np.shape}, lat {lats[0]:.2f}–{lats[-1]:.2f}", flush=True)

# SM root-zone (1982–2025)
print("  Loading SM...", flush=True)
with xr.open_dataset(SM_FILE) as ds:
    # SM file lat direction: check ascending
    sm_ds = ds[["swvl1", "swvl2", "swvl3"]].sel(
        lat=slice(LAT0, LAT1), lon=slice(LON0, LON1),
        time=slice(f"{YEAR0}-01-01", f"{YEAR1}-12-31")
    )
    sm_ds_ja = sm_ds.isel(time=sm_ds.time.dt.month.isin([7, 8]))
    sm_np    = (0.07 * sm_ds_ja["swvl1"].values +
                0.21 * sm_ds_ja["swvl2"].values +
                0.72 * sm_ds_ja["swvl3"].values).astype(np.float32)
    times_sm = pd.DatetimeIndex(sm_ds_ja.time.values)

# Align SM times to HFD times (inner join on dates)
print("  Aligning SM → HFD times...", flush=True)
ja_dates = np.array([t.date() for t in times_ja])
sm_dates = np.array([t.date() for t in times_sm])
common   = np.intersect1d(ja_dates, sm_dates)
hfd_idx  = np.array([np.where(ja_dates == d)[0][0] for d in common])
sm_idx   = np.array([np.where(sm_dates == d)[0][0] for d in common])
hfd_np   = hfd_np[hfd_idx]
sm_np    = sm_np[sm_idx]
times_ja = times_ja[hfd_idx]
print(f"  Common time steps: {len(times_ja)}", flush=True)

# VPD (1980–2025)
print("  Loading VPD...", flush=True)
with xr.open_dataset(VPD_FILE) as ds:
    vpd_ds = ds[["VPD", "Tair"]].sel(
        lat=slice(LAT0, LAT1), lon=slice(LON0, LON1),
        time=slice(f"{YEAR0}-01-01", f"{YEAR1}-12-31")
    )
    vpd_ds_ja = vpd_ds.isel(time=vpd_ds.time.dt.month.isin([7, 8]))
    vpd_np  = vpd_ds_ja["VPD"].values.astype(np.float32)    # hPa
    tair_np = vpd_ds_ja["Tair"].values.astype(np.float32)   # K
    times_vpd = pd.DatetimeIndex(vpd_ds_ja.time.values)

# Align VPD to HFD times using nearest-neighbor (handles leap-year 1-day offset)
vpd_times_ns = pd.DatetimeIndex(times_vpd).astype(np.int64)
hfd_times_ns = pd.DatetimeIndex(times_ja).astype(np.int64)
vpd_idx_nn   = np.searchsorted(vpd_times_ns, hfd_times_ns, side="left")
vpd_idx_nn   = np.clip(vpd_idx_nn, 0, len(vpd_times_ns)-1)
# Also check idx-1 for better nearest
vpd_idx_m1   = np.clip(vpd_idx_nn - 1, 0, len(vpd_times_ns)-1)
diff_nn = np.abs(vpd_times_ns[vpd_idx_nn] - hfd_times_ns)
diff_m1 = np.abs(vpd_times_ns[vpd_idx_m1] - hfd_times_ns)
vpd_idx_best = np.where(diff_m1 < diff_nn, vpd_idx_m1, vpd_idx_nn)
tol_ns = np.int64(3 * 86400 * 1_000_000_000)
n_bad  = (np.minimum(diff_nn, diff_m1) > tol_ns).sum()
if n_bad > 0:
    print(f"  WARNING: {n_bad} VPD times > 3-day tolerance", flush=True)
vpd_np  = vpd_np[vpd_idx_best]
tair_np = tair_np[vpd_idx_best]
print(f"  VPD nearest-neighbor matched: {len(times_ja)} steps (max offset: {np.minimum(diff_nn,diff_m1).max()//1_000_000_000:.0f}s)", flush=True)

# ============================================================
# STEP 2 — CLIMATOLOGIES (1982–2020)
# ============================================================
print("Computing climatologies...", flush=True)

pent_of_yr  = times_ja.dayofyear // 5  # proxy pentad-of-year index (0–72)
years_ja    = times_ja.year
base_mask   = (years_ja >= BASE_Y0) & (years_ja <= BASE_Y1)

n_pent = pent_of_yr.max() + 1
sm_P40  = np.full((n_pent, nlat, nlon), np.nan, dtype=np.float32)
sm_std  = np.full((n_pent, nlat, nlon), np.nan, dtype=np.float32)
vpd_mu  = np.full((n_pent, nlat, nlon), np.nan, dtype=np.float32)
vpd_std = np.full((n_pent, nlat, nlon), np.nan, dtype=np.float32)
tair_mu = np.full((n_pent, nlat, nlon), np.nan, dtype=np.float32)
tair_std= np.full((n_pent, nlat, nlon), np.nan, dtype=np.float32)

for p in np.unique(pent_of_yr):
    idx_b = base_mask & (pent_of_yr == p)
    if idx_b.sum() == 0:
        continue
    sm_P40[p]   = np.nanpercentile(sm_np[idx_b],  40, axis=0)
    sm_std[p]   = np.nanstd(sm_np[idx_b],  ddof=1, axis=0)
    sm_std[p]   = np.where(sm_std[p] < 1e-6, np.nan, sm_std[p])
    vpd_mu[p]   = np.nanmean(vpd_np[idx_b],  axis=0)
    vpd_std[p]  = np.nanstd(vpd_np[idx_b],   ddof=1, axis=0)
    vpd_std[p]  = np.where(vpd_std[p] < 1e-6, np.nan, vpd_std[p])
    tair_mu[p]  = np.nanmean(tair_np[idx_b], axis=0)
    tair_std[p] = np.nanstd(tair_np[idx_b],  ddof=1, axis=0)

print("  Climatologies done.", flush=True)

# ============================================================
# STEP 3 — CHI COMPUTATION
# ============================================================
print("Computing CHI...", flush=True)

T   = len(times_ja)
sm_deficit_z = np.full((T, nlat, nlon), np.nan, dtype=np.float32)
vpd_z        = np.full((T, nlat, nlon), np.nan, dtype=np.float32)
tair_z       = np.full((T, nlat, nlon), np.nan, dtype=np.float32)

for t in range(T):
    p = pent_of_yr[t]
    sm_d  = (sm_P40[p] - sm_np[t]) / sm_std[p]   # positive = drier
    sm_d  = np.where(sm_np[t] < sm_P40[p], sm_d, 0.0)  # 0 if SM >= P40 (not in deficit)
    vz    = (vpd_np[t] - vpd_mu[p]) / vpd_std[p]
    tz    = (tair_np[t] - tair_mu[p]) / tair_std[p]
    sm_deficit_z[t] = sm_d
    vpd_z[t]        = vz
    tair_z[t]       = tz

# CHI = compound intensity, only where HFD=1
event_mask = hfd_np > 0.5
chi_all    = 0.5 * sm_deficit_z + 0.5 * vpd_z
chi_events = np.where(event_mask, chi_all, np.nan)

# SM-only severity (for comparison)
sev_events = np.where(event_mask, sm_deficit_z, np.nan)

# VPD-only component (for decomposition)
vpd_events = np.where(event_mask, vpd_z, np.nan)

print("  CHI computed.", flush=True)

# Land mask: any grid where SM is finite during base period
land_mask = np.any(np.isfinite(sm_P40), axis=0)

# ============================================================
# STEP 4 — ANNUAL JA AGGREGATION
# ============================================================
print("Annual aggregation...", flush=True)

n_years   = len(YEARS)
chi_ann   = np.full((n_years, nlat, nlon), np.nan, dtype=np.float32)
sev_ann   = np.full((n_years, nlat, nlon), np.nan, dtype=np.float32)
vpd_ann_e = np.full((n_years, nlat, nlon), np.nan, dtype=np.float32)  # VPD during events
vpd_ann_a = np.full((n_years, nlat, nlon), np.nan, dtype=np.float32)  # VPD all JA (for background trend)
tair_ann  = np.full((n_years, nlat, nlon), np.nan, dtype=np.float32)  # Tair all JA

for i, yr in enumerate(YEARS):
    mask_yr = years_ja == yr
    # During events
    c  = chi_events[mask_yr]
    valid = np.isfinite(c).sum(axis=0)
    chi_ann[i]   = np.where(valid > 0, np.nanmean(c, axis=0), np.nan)

    s  = sev_events[mask_yr]
    sev_ann[i]   = np.where(valid > 0, np.nanmean(s, axis=0), np.nan)

    v  = vpd_events[mask_yr]
    vpd_ann_e[i] = np.where(valid > 0, np.nanmean(v, axis=0), np.nan)

    # All JA (background VPD and T trend)
    vpd_ann_a[i] = np.nanmean(vpd_z[mask_yr], axis=0)
    tair_ann[i]  = np.nanmean(tair_z[mask_yr], axis=0)

print("  Annual aggregation done.", flush=True)

# ============================================================
# STEP 5 — TREND MAPS
# ============================================================
print("Computing trend maps...", flush=True)

chi_slopes, chi_pvals   = grid_sen_mk(chi_ann,   YEARS)
sev_slopes, sev_pvals   = grid_sen_mk(sev_ann,   YEARS)
vpd_slopes, vpd_pvals   = grid_sen_mk(vpd_ann_a, YEARS)
tair_slopes, tair_pvals = grid_sen_mk(tair_ann,  YEARS)

chi_sig  = fdr_bh(np.where(np.isfinite(chi_pvals),  chi_pvals,  1.0))
sev_sig  = fdr_bh(np.where(np.isfinite(sev_pvals),  sev_pvals,  1.0))
vpd_sig  = fdr_bh(np.where(np.isfinite(vpd_pvals),  vpd_pvals,  1.0))
tair_sig = fdr_bh(np.where(np.isfinite(tair_pvals), tair_pvals, 1.0))

print("  Trend maps done.", flush=True)
# Save spatial arrays to cache for quick re-plotting
CACHE_FILE = QUAL / "chi_spatial_cache.npz"
np.savez_compressed(
    CACHE_FILE,
    chi_slopes=chi_slopes, chi_sig=chi_sig,
    sev_slopes=sev_slopes, sev_sig=sev_sig,
    vpd_slopes=vpd_slopes, vpd_sig=vpd_sig,
    tair_slopes=tair_slopes, tair_sig=tair_sig,
    lats=lats, lons=lons
)
print(f"  Cache saved: {CACHE_FILE}", flush=True)


# ============================================================
# STEP 6 — REGIONAL TIME SERIES + TRENDS
# ============================================================
print("Regional time series...", flush=True)

reg_results = []
reg_chi  = {}
reg_sev  = {}
reg_vpd  = {}

for rname, rbounds in REGIONS.items():
    chi_ts = area_wt_mean(chi_ann, lats, lons, rbounds["lat"], rbounds["lon"], land_mask)
    sev_ts = area_wt_mean(sev_ann, lats, lons, rbounds["lat"], rbounds["lon"], land_mask)
    vpd_ts = area_wt_mean(vpd_ann_e, lats, lons, rbounds["lat"], rbounds["lon"], land_mask)
    reg_chi[rname] = chi_ts
    reg_sev[rname] = sev_ts
    reg_vpd[rname] = vpd_ts

    for metric, ts in [("CHI", chi_ts), ("SM_severity", sev_ts), ("VPD", vpd_ts)]:
        good = np.isfinite(ts)
        if good.sum() < 10:
            continue
        obs, p, ci = block_bootstrap_sen(ts, YEARS)
        reg_results.append({
            "region": rname, "metric": metric,
            "sen_per_decade": obs, "ci_low": ci[0], "ci_high": ci[1],
            "bootstrap_p": p
        })
        print(f"  {rname} {metric}: Sen={obs:.3f}/dec, p={p:.4f}", flush=True)

reg_df = pd.DataFrame(reg_results)
reg_df.to_csv(QUAL / "chi_compound_intensity_regional_metrics.csv", index=False)

# ============================================================
# STEP 7 — ZE INDEX (from candidate_indices_5880.csv)
# ============================================================
print("Computing ZE and EAJI...", flush=True)

ze_df = pd.read_csv(ZE_CSV, parse_dates=["date"])
ze_df = ze_df[ze_df["date"].dt.month.isin([7, 8])]
ze_df["year"] = ze_df["date"].dt.year
# ZE = sah_east_edge - wnpsh_west_edge (positive = overlap, negative = gap)
ze_df["ZE"] = ze_df["sah_east_edge"] - ze_df["wnpsh_west_edge"]
ze_ann_vals = ze_df.groupby("year")["ZE"].mean()
ze_ann_vals = ze_ann_vals.reindex(YEARS)

# ============================================================
# STEP 8 — EAJI (from monthly U200)
# ============================================================
eaji_ann = np.full(len(YEARS), np.nan)

for i, yr in enumerate(YEARS):
    u_list = []
    for mo in [7, 8]:
        fpath = U_DIR / f"ERA5m_{yr:04d}{mo:02d}.nc"
        if not fpath.exists():
            continue
        with xr.open_dataset(fpath) as ds:
            u200 = ds["u"].sel(level=200).squeeze()
            # EA domain for jet: 90-150°E, lat 30-55°N
            u_ea = u200.sel(
                latitude=slice(55, 30),  # descending
                longitude=slice(90, 150)
            )
            latu = u_ea.latitude.values
            # EAJI = U(40-50N) - U(30-40N)
            n_box = (latu >= 40) & (latu <= 50)
            s_box = (latu >= 30) & (latu <= 40)
            un = u_ea.values[n_box].mean()
            us = u_ea.values[s_box].mean()
            u_list.append(un - us)
    if u_list:
        eaji_ann[i] = np.mean(u_list)

eaji_series = pd.Series(eaji_ann, index=YEARS)
print(f"  EAJI computed (non-NaN: {np.sum(~np.isnan(eaji_ann))})", flush=True)

# ============================================================
# STEP 9 — DRIVER CORRELATIONS (CHI ~ ZE / EAJI)
# ============================================================
print("Driver correlations...", flush=True)

driver_results = []
for rname in REGIONS:
    chi_ts = reg_chi[rname]
    # ZE → CHI (S.China focus)
    ze_v   = ze_ann_vals.values.astype(float)
    good   = np.isfinite(chi_ts) & np.isfinite(ze_v)
    if good.sum() > 15:
        r_ze, p_ze = stats.pearsonr(ze_v[good], chi_ts[good])
        driver_results.append({"region": rname, "driver": "ZE", "r": r_ze, "p": p_ze, "n": good.sum()})
        print(f"  {rname} CHI ~ ZE: r={r_ze:.3f}, p={p_ze:.4f}", flush=True)
    # EAJI → CHI
    ea_v   = eaji_ann.copy()
    good2  = np.isfinite(chi_ts) & np.isfinite(ea_v)
    if good2.sum() > 15:
        r_ea, p_ea = stats.pearsonr(ea_v[good2], chi_ts[good2])
        driver_results.append({"region": rname, "driver": "EAJI", "r": r_ea, "p": p_ea, "n": good2.sum()})
        print(f"  {rname} CHI ~ EAJI: r={r_ea:.3f}, p={p_ea:.4f}", flush=True)

driver_df = pd.DataFrame(driver_results)

# ============================================================
# STEP 10 — VPD TREND DECOMPOSITION (Q4 mechanism)
# ============================================================
# Clausius-Clapeyron: d(es)/dT ≈ es * 17.67*243.5 / (T+243.5)^2
# ΔVPD_CC = d(es)/dT × ΔT  (temperature-driven VPD increase)
# ΔVPD_HUM = ΔVPD_actual - ΔVPD_CC  (humidity change contribution)
print("VPD decomposition...", flush=True)

decomp_results = {}
for rname, rbounds in REGIONS.items():
    tair_ts = area_wt_mean(tair_ann,  lats, lons, rbounds["lat"], rbounds["lon"], land_mask)
    vpd_ts_a= area_wt_mean(vpd_ann_a, lats, lons, rbounds["lat"], rbounds["lon"], land_mask)

    good = np.isfinite(tair_ts) & np.isfinite(vpd_ts_a)
    if good.sum() < 20:
        continue
    # Sen slopes (z-score units per decade)
    tair_sen = theilslopes(tair_ts[good], YEARS[good]).slope * 10.0
    vpd_sen  = theilslopes(vpd_ts_a[good], YEARS[good]).slope * 10.0

    decomp_results[rname] = {
        "T2m_sen":     tair_sen,
        "VPD_sen":     vpd_sen,
    }
    print(f"  {rname}: ΔT2m={tair_sen:.3f} σ/dec, ΔVPD={vpd_sen:.3f} σ/dec", flush=True)

# ============================================================
# STEP 11 — UNPRECEDENTED EVENTS (CHI anomaly ranking)
# ============================================================
print("Identifying unprecedented events...", flush=True)

# EA-wide CHI time series (all regions combined)
ea_chi = area_wt_mean(
    chi_ann, lats, lons,
    (LAT0, LAT1), (LON0, LON1), land_mask
)
ea_good = np.isfinite(ea_chi)
if ea_good.sum() > 10:
    ea_clim  = np.nanmean(ea_chi)
    ea_sigma = np.nanstd(ea_chi, ddof=1)
    ea_anom  = (ea_chi - ea_clim) / ea_sigma
else:
    ea_anom = np.full(len(YEARS), np.nan)

# Per-region rankings
unprecedent_df = pd.DataFrame({"year": YEARS, "EA_CHI": ea_chi, "EA_CHI_z": ea_anom})
for rname in REGIONS:
    unprecedent_df[f"{rname}_CHI"] = reg_chi[rname]
unprecedent_df = unprecedent_df.sort_values("EA_CHI_z", ascending=False)
unprecedent_df.to_csv(QUAL / "chi_unprecedented_events.csv", index=False)
print("  Top-5 EA CHI years:", unprecedent_df["year"].head(5).tolist(), flush=True)

# ============================================================
# STEP 12 — PLOT
# ============================================================
print("Plotting...", flush=True)

PROJ = ccrs.PlateCarree()
fig  = plt.figure(figsize=(18, 11))
gs   = gridspec.GridSpec(2, 3, figure=fig,
                          hspace=0.38, wspace=0.28,
                          left=0.06, right=0.97,
                          top=0.94, bottom=0.07)

ax_map  = fig.add_subplot(gs[0, 0], projection=PROJ)   # (a) CHI trend map
ax_sev  = fig.add_subplot(gs[0, 1], projection=PROJ)   # (b) SM severity trend
ax_vpd  = fig.add_subplot(gs[0, 2], projection=PROJ)   # (c) VPD trend (background)
ax_ts   = fig.add_subplot(gs[1, 0])                     # (d) regional CHI timeseries
ax_drv  = fig.add_subplot(gs[1, 1])                     # (e) driver scatter
ax_rank = fig.add_subplot(gs[1, 2])                     # (f) unprecedented ranking

LETTERS = list("abcdef")
MAP_AXES = [ax_map, ax_sev, ax_vpd]
ALL_AXES = MAP_AXES + [ax_ts, ax_drv, ax_rank]
for ax, ltr in zip(ALL_AXES, LETTERS):
    ax.text(-0.04 if ax in MAP_AXES else -0.10, 1.04,
            f"({ltr})", transform=ax.transAxes,
            fontweight="bold", fontsize=13, va="bottom")

# ---- colormap for trend maps ---
div_kw = dict(cmap="RdBu_r", extend="both")
seq_kw = dict(cmap="YlOrRd", extend="max")

CLIM = 0.15   # CHI and SM: ±0.15 σ/decade
VCLIM = 0.20  # VPD z-score/decade

def draw_map_panel(ax, data, sig, title, clim, cmap="RdBu_r", label="σ/decade"):
    ax.set_extent(MAP_EXT, crs=PROJ)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
    ax.add_feature(cfeature.BORDERS, linewidth=0.3, linestyle=":")
    ax.add_feature(cfeature.LAND, facecolor="lightgray", alpha=0.2, zorder=0)

    d  = np.ma.masked_invalid(data)
    im = ax.pcolormesh(lons, lats, d,
                       cmap=cmap, vmin=-clim, vmax=clim,
                       transform=PROJ, shading="auto", zorder=1)
    # Stipple significant pixels
    sig_lat, sig_lon = np.where(sig & np.isfinite(data))
    if len(sig_lat) > 0:
        ax.scatter(lons[sig_lon[::3]], lats[sig_lat[::3]],
                   s=0.5, c="k", alpha=0.4, transform=PROJ, zorder=2)

    for rname, rb in REGIONS.items():
        lat_range = rb["lat"]
        lon_range = rb["lon"]
        from matplotlib.patches import Rectangle
        rect = Rectangle((lon_range[0], lat_range[0]),
                          lon_range[1] - lon_range[0],
                          lat_range[1] - lat_range[0],
                          linewidth=1.2, edgecolor=RCOLS[rname],
                          facecolor="none", transform=PROJ, zorder=3)
        ax.add_patch(rect)

    cb = plt.colorbar(im, ax=ax, orientation="horizontal",
                      pad=0.04, shrink=0.85, aspect=25)
    cb.set_label(label, fontsize=9)
    cb.ax.tick_params(labelsize=8)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=4)
    ax.set_xticks(range(70, 160, 20), crs=PROJ)
    ax.set_yticks(range(20, 70, 20), crs=PROJ)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(labelsize=8)

# (a) CHI trend
draw_map_panel(ax_map, chi_slopes, chi_sig,
               "(a) CHI trend (JA, 1982–2025)\n[SM-deficit + VPD compound]",
               CLIM, cmap="RdBu_r")

# (b) SM-only severity trend
draw_map_panel(ax_sev, sev_slopes, sev_sig,
               "(b) SM-deficit severity trend\n[existing metric]",
               CLIM, cmap="RdBu_r")

# (c) VPD background trend (JA all)
draw_map_panel(ax_vpd, vpd_slopes, vpd_sig,
               "(c) VPD anomaly trend\n[atmospheric demand, all JA]",
               VCLIM, cmap="RdBu_r", label="σ/decade (red=VPD↑)")

# (d) Regional CHI time series
for rname in REGIONS:
    ts   = reg_chi[rname]
    good = np.isfinite(ts)
    slope, p_val, ci = block_bootstrap_sen(ts, YEARS)
    p_str = f"p={p_val:.3f}" if p_val >= 0.001 else "p<0.001"
    label_str = f"{rname}\n({slope:+.3f} σ/dec, {p_str})"
    ax_ts.plot(YEARS[good], ts[good], lw=1.8, color=RCOLS[rname], label=label_str)
    ax_ts.fill_between(YEARS[good], ts[good], alpha=0.12, color=RCOLS[rname])
    # Trend line
    if good.sum() > 10:
        fit = np.poly1d(np.polyfit(YEARS[good], ts[good], 1))
        ax_ts.plot(YEARS, fit(YEARS), "--", lw=1.0, color=RCOLS[rname], alpha=0.7)

ax_ts.axhline(0, color="gray", lw=0.6, linestyle="-")
# Add 5-year running mean
from pandas import Series
for rname in REGIONS:
    ts = reg_chi[rname]
    ts_s = pd.Series(ts, index=YEARS)
    rm = ts_s.rolling(5, center=True, min_periods=3).mean()
    ax_ts.plot(YEARS, rm.values, lw=2.5, color=RCOLS[rname], alpha=0.85, zorder=5)
ax_ts.set_xlabel("Year", fontsize=10)
ax_ts.set_ylabel("CHI (σ)", fontsize=10)
ax_ts.set_title("(d) Regional compound HFD intensity (CHI)", fontsize=11, fontweight="bold")
ax_ts.legend(fontsize=8, loc="upper left", framealpha=0.8)
ax_ts.set_xlim(YEAR0, YEAR1)
ax_ts.grid(alpha=0.25)

# (e) Driver scatter: ZE → S.China CHI  AND  EAJI → Korea-Japan CHI
ze_v  = ze_ann_vals.reindex(YEARS).values.astype(float)
ea_v  = eaji_ann.copy()
sc_chi= reg_chi["S. China"]
kj_chi= reg_chi["Korea-Japan"]

# ZE vs S.China CHI
good_ze = np.isfinite(ze_v) & np.isfinite(sc_chi)
if good_ze.sum() > 10:
    ax_drv.scatter(ze_v[good_ze], sc_chi[good_ze],
                   s=40, c=RCOLS["S. China"], alpha=0.7, label="S. China ~ ZE",
                   edgecolors="none", zorder=3)
    m, b, r, p, _ = stats.linregress(ze_v[good_ze], sc_chi[good_ze])
    xr_ = np.array([np.nanmin(ze_v[good_ze]), np.nanmax(ze_v[good_ze])])
    ax_drv.plot(xr_, m*xr_+b, lw=1.5, color=RCOLS["S. China"], alpha=0.8,
                label=f"r={r:.2f} (p={p:.3f})")

# EAJI vs KJ CHI (second x-axis conceptually; use right axis for clarity)
ax_drv2 = ax_drv.twiny()
good_ea = np.isfinite(ea_v) & np.isfinite(kj_chi)
if good_ea.sum() > 10:
    ax_drv2.scatter(ea_v[good_ea], kj_chi[good_ea],
                    s=40, c=RCOLS["Korea-Japan"], alpha=0.7,
                    marker="D", label="K-Japan ~ EAJI",
                    edgecolors="none", zorder=3)
    m2, b2, r2, p2, _ = stats.linregress(ea_v[good_ea], kj_chi[good_ea])
    xr2 = np.array([np.nanmin(ea_v[good_ea]), np.nanmax(ea_v[good_ea])])
    ax_drv2.plot(xr2, m2*xr2+b2, lw=1.5, color=RCOLS["Korea-Japan"], linestyle="--",
                 label=f"r={r2:.2f} (p={p2:.3f})", alpha=0.8)

ax_drv.set_xlabel("ZE index (°lon)", fontsize=10, color=RCOLS["S. China"])
ax_drv2.set_xlabel("EAJI (m/s)", fontsize=10, color=RCOLS["Korea-Japan"])
ax_drv.set_ylabel("CHI (σ)", fontsize=10)
ax_drv.set_title("(e) CHI drivers: ZE (S.China) & EAJI (K-Japan)", fontsize=11, fontweight="bold")
# Combine legends
lines1, labels1 = ax_drv.get_legend_handles_labels()
lines2, labels2 = ax_drv2.get_legend_handles_labels()
ax_drv.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper left")
ax_drv.axhline(0, color="gray", lw=0.5, alpha=0.6)
ax_drv.axvline(0, color=RCOLS["S. China"], lw=0.5, alpha=0.4)
ax_drv2.axvline(0, color=RCOLS["Korea-Japan"], lw=0.5, alpha=0.4)
ax_drv.grid(alpha=0.2)

# (f) Unprecedented event ranking (top-15 EA-mean CHI anomaly)
top_df = unprecedent_df.head(15).reset_index(drop=True)
top_df = top_df.sort_values("EA_CHI_z", ascending=True)
colors_rank = ["#d73027" if z > 1.5 else "#fc8d59" if z > 0.5 else "#91bfdb"
               for z in top_df["EA_CHI_z"]]
bars = ax_rank.barh(range(len(top_df)), top_df["EA_CHI_z"].values,
                    color=colors_rank, edgecolor="white", height=0.7)
ax_rank.set_yticks(range(len(top_df)))
ax_rank.set_yticklabels(top_df["year"].astype(int).astype(str), fontsize=9)
ax_rank.axvline(1.5, color="r", lw=1.0, ls="--", alpha=0.8, label=">1.5σ (unprecedented)")
ax_rank.axvline(0,   color="gray", lw=0.6)
ax_rank.set_xlabel("CHI anomaly (σ)", fontsize=10)
ax_rank.set_title("(f) Unprecedented intensity events\n(Top-15, EA-mean CHI)", fontsize=11, fontweight="bold")
ax_rank.legend(fontsize=8, loc="lower right")
ax_rank.grid(axis="x", alpha=0.25)

# ============================================================
# SAVE
# ============================================================
out_png = QUAL / "Fig_CHI_compound_intensity.png"
out_pdf = QUAL / "Fig_CHI_compound_intensity.pdf"

# Remove old versions if exist
for f in [out_png, out_pdf]:
    if f.exists():
        f.unlink()

fig.savefig(out_png, dpi=200, bbox_inches="tight")
fig.savefig(out_pdf, bbox_inches="tight")
plt.close(fig)

print(f"\nSaved: {out_png}", flush=True)
print(f"Saved: {out_pdf}", flush=True)
print("\nRegional CHI trend summary:")
print(reg_df.to_string(index=False))
print("\nDriver correlation summary:")
print(driver_df.to_string(index=False))
print("\nTop-10 unprecedented events:")
print(unprecedent_df[["year", "EA_CHI", "EA_CHI_z"]].head(10).to_string(index=False))
print("\nDone.", flush=True)
