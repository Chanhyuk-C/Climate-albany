#!/usr/bin/env python3
"""Sensitivity tests for reviewer defense.
A. Threshold sensitivity (SAH=12480/12520/12560, WNPSH=5860/5880/5900)
B. ENSO/IOD independence (partial correlation controlling Nino3.4/DMI)
D. 33°N split sensitivity (30/31/32/33/34/35°N)
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
import numpy as np, pandas as pd, xarray as xr
from scipy import stats
from numpy.linalg import lstsq
from itertools import product

G = 9.80665; YEAR0 = 1982; YEAR1 = 2024
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
BASE = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
HFD_FILE = BASE + "/003.Heatwave_Prcp/000.data/02.For_Satellite/ERA5-land_RZ_pentad_Flash_drought_19802025.nc"
SST_DIR = "/data1/ERA5/single_level/monthly_1.0/sea_surface_temperature"
OUTD = BASE + "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap"
TABLE_OUT = OUTD + "/FINAL_QUALITY/tables"
os.makedirs(TABLE_OUT, exist_ok=True)
years = np.arange(YEAR0, YEAR1 + 1); nt = len(years)

HFD_R = {"SE China": {"lat": slice(22, 32), "lon": slice(105, 122)},
         "Korea": {"lat": slice(33, 38), "lon": slice(125, 130)},
         "Japan": {"lat": slice(30, 40), "lon": slice(130, 142)}}

def roll_lon(da):
    da = da.assign_coords(longitude=((da.longitude + 180) % 360) - 180).sortby("longitude")
    return da.sel(longitude=slice(-40, 180))

def roll_lon_sst(da):
    da = da.assign_coords(longitude=((da.longitude + 180) % 360) - 180).sortby("longitude")
    return da

def detrend(yr, v):
    m = np.isfinite(v)
    if m.sum() < 3: return v
    sl, ic, *_ = stats.linregress(yr[m], v[m])
    return v - (sl * yr + ic)

def partial_r(y, x, z):
    m = np.isfinite(y) & np.isfinite(x) & np.isfinite(z)
    if m.sum() < 10: return np.nan, np.nan
    X = np.column_stack([np.ones(m.sum()), z[m]])
    ry = y[m] - X @ lstsq(X, y[m], rcond=None)[0]
    rx = x[m] - X @ lstsq(X, x[m], rcond=None)[0]
    return stats.pearsonr(ry, rx)

def weighted_frac(mask, lats):
    w = np.cos(np.deg2rad(lats))
    return float(np.sum(mask * w[:, None]) / np.sum(w[:, None] * np.ones_like(mask))) * 100

def compute_event_durations(act):
    d = np.diff(np.concatenate(([0], act.astype(int), [0])))
    return np.where(d == -1)[0] - np.where(d == 1)[0]

# ---- Preload pentad Z200/Z500 fields ----
print("Loading pentad fields...", flush=True)
all_z2, all_z5, all_years_p = [], [], []
for year in years:
    ds = xr.open_dataset(f"{DAILY}/ERA5davg_{year}.nc")
    data = roll_lon(ds["z"].sel(level=[200, 500], latitude=slice(60, 10),
                                 time=slice(f"{year}-07-01", f"{year}-08-31")).load())
    ds.close()
    ld = data.latitude.values; lo = data.longitude.values
    td = pd.to_datetime(data.time.values)
    ps = pd.Timestamp(f"{year}-07-01")
    while ps <= pd.Timestamp(f"{year}-08-26"):
        pe = ps + pd.Timedelta(days=4)
        m = (td >= ps) & (td <= pe)
        if m.sum() == 0: ps += pd.Timedelta(days=5); continue
        p = data.isel(time=m).mean("time")
        all_z2.append((p.sel(level=200) / G).values)
        all_z5.append((p.sel(level=500) / G).values)
        all_years_p.append(year)
        ps += pd.Timedelta(days=5)
all_z2 = np.array(all_z2); all_z5 = np.array(all_z5)
all_years_p = np.array(all_years_p)
print(f"  {len(all_z2)} pentads loaded")

# ---- HFD ----
print("Loading HFD...", flush=True)
ds = xr.open_dataset(HFD_FILE)
hfd = ds["HFD"].sel(time=slice(f"{YEAR0}", f"{YEAR1}")).load(); ds.close()
times = pd.to_datetime(hfd.time.values); ja = (times.month >= 7) & (times.month <= 8)
hfd_ja = hfd.isel(time=ja); ja_t = times[ja]
hfd_long = {}
for rn, bx in HFD_R.items():
    h = hfd_ja.sel(lat=bx["lat"], lon=bx["lon"])
    hny, hnx = len(h.lat), len(h.lon); ll = []
    for yr in years:
        arr = h.isel(time=ja_t.year == yr).values; act = arr > 0.5; nl = 0
        for j in range(hny):
            for i in range(hnx):
                durs = compute_event_durations(act[:, j, i])
                if len(durs) > 0: nl += np.sum(durs >= 4)
        ll.append(nl / (hny * hnx))
    hfd_long[rn] = np.array(ll)

# ==================================================================
# A. THRESHOLD SENSITIVITY
# ==================================================================
print(f"\n{'='*90}")
print("A. THRESHOLD SENSITIVITY")
print(f"{'='*90}")

SAH_VALS = [12480, 12500, 12520, 12540]
WNP_VALS = [5860, 5880, 5900]
LAT_SPLIT = 33  # fixed for this test

print(f"\n{'SAH':>6s} {'WNP':>5s} | {'VOE-SE':>7s} {'VON-KR':>7s} {'VON-JP':>7s} | {'VOE-VON':>8s}")
print("-" * 55)

threshold_rows = []
for sah_th, wnp_th in product(SAH_VALS, WNP_VALS):
    voe_ann, von_ann = [], []
    for yr in years:
        mask = all_years_p == yr
        z2_yr = all_z2[mask]; z5_yr = all_z5[mask]
        yr_voe, yr_von = [], []
        for i in range(len(z2_yr)):
            overlap = (z2_yr[i] >= sah_th) & (z5_yr[i] >= wnp_th)
            # VOE
            lm_s = (ld >= 15) & (ld <= LAT_SPLIT); lm_lon = (lo >= 105) & (lo <= 145)
            ov_s = overlap[np.ix_(lm_s, lm_lon)]
            yr_voe.append(weighted_frac(ov_s, ld[lm_s]))
            # VON
            lm_von = (lo >= 115) & (lo <= 145)
            ov_von = overlap[:, lm_von]
            if ov_von.any():
                ra = ov_von.any(axis=1); ni = np.where(ra)[0]
                yr_von.append(ld[ni[0]] if len(ni) > 0 else np.nan)
            else:
                yr_von.append(np.nan)
        voe_ann.append(np.nanmean(yr_voe))
        valid = [v for v in yr_von if np.isfinite(v)]
        von_ann.append(np.nanmean(yr_von) if valid else np.nan)
    voe_ann = np.array(voe_ann); von_ann = np.array(von_ann)
    voe_dt = detrend(years, voe_ann); von_dt = detrend(years, von_ann)

    r_se, p_se = stats.pearsonr(voe_dt[np.isfinite(voe_dt)],
                                 detrend(years, hfd_long["SE China"])[np.isfinite(voe_dt)])
    m_von = np.isfinite(von_dt)
    r_kr, p_kr = stats.pearsonr(von_dt[m_von], detrend(years, hfd_long["Korea"])[m_von])
    r_jp, p_jp = stats.pearsonr(von_dt[m_von], detrend(years, hfd_long["Japan"])[m_von])
    m_vv = np.isfinite(voe_dt) & np.isfinite(von_dt)
    r_vv, _ = stats.pearsonr(voe_dt[m_vv], von_dt[m_vv])
    threshold_rows.append({
        "SAH_threshold_gpm": sah_th, "WNPSH_threshold_gpm": wnp_th,
        "VOE_SE_China_r": r_se, "VOE_SE_China_p": p_se,
        "VON_Korea_r": r_kr, "VON_Korea_p": p_kr,
        "VON_Japan_r": r_jp, "VON_Japan_p": p_jp,
        "VOE_VON_r": r_vv,
        "is_default": sah_th == 12520 and wnp_th == 5880,
    })

    def star(p): return "***" if p<0.001 else "**" if p<0.01 else "*" if p<0.05 else ""
    mark = " <-- default" if sah_th == 12520 and wnp_th == 5880 else ""
    print(f"  {sah_th:>5d} {wnp_th:>5d} | {r_se:>+.2f}{star(p_se):>3s} {r_kr:>+.2f}{star(p_kr):>3s} "
          f"{r_jp:>+.2f}{star(p_jp):>3s} | {r_vv:>+.3f}{mark}")

pd.DataFrame(threshold_rows).to_csv(
    f"{TABLE_OUT}/Table_T2_threshold_sensitivity_12_combinations.csv", index=False)

# ==================================================================
# B. ENSO/IOD INDEPENDENCE
# ==================================================================
print(f"\n{'='*90}")
print("B. ENSO/IOD INDEPENDENCE")
print(f"{'='*90}")

# Compute Nino3.4 and DMI from SST
print("Loading SST for ENSO/IOD...", flush=True)
nino34, dmi = [], []
for yr in years:
    sst_ja = []
    for mn in [7, 8]:
        f = f"{SST_DIR}/ERA5m_{yr}{mn:02d}.nc"
        try:
            ds = xr.open_dataset(f)
            sst = roll_lon_sst(ds["sst"].load())
            if "time" in sst.dims: sst = sst.isel(time=0)
            sst_ja.append(sst.values)
            sst_lats = sst.latitude.values; sst_lons = sst.longitude.values
            ds.close()
        except Exception:
            pass
    if len(sst_ja) == 0:
        nino34.append(np.nan); dmi.append(np.nan); continue
    sst_mean = np.nanmean(sst_ja, axis=0)
    # Nino3.4: 5S-5N, 170W-120W = 190-240E → -170 to -120
    lm_n = (sst_lats >= -5) & (sst_lats <= 5)
    om_n = (sst_lons >= -170) & (sst_lons <= -120)
    nino34.append(np.nanmean(sst_mean[np.ix_(lm_n, om_n)]))
    # DMI: west IOD (50-70E,10S-10N) - east IOD (90-110E,10S-0)
    lm_w = (sst_lats >= -10) & (sst_lats <= 10); om_w = (sst_lons >= 50) & (sst_lons <= 70)
    lm_e = (sst_lats >= -10) & (sst_lats <= 0); om_e = (sst_lons >= 90) & (sst_lons <= 110)
    dmi.append(np.nanmean(sst_mean[np.ix_(lm_w, om_w)]) - np.nanmean(sst_mean[np.ix_(lm_e, om_e)]))

nino34 = np.array(nino34); dmi = np.array(dmi)
# Anomaly
nino34_dt = detrend(years, nino34); dmi_dt = detrend(years, dmi)

# Default VOE/VON (SAH=12520, WNPSH=5880, 33N split)
voe_def, von_def = [], []
for yr in years:
    mask = all_years_p == yr
    z2_yr = all_z2[mask]; z5_yr = all_z5[mask]
    yr_voe, yr_von = [], []
    for i in range(len(z2_yr)):
        overlap = (z2_yr[i] >= 12520) & (z5_yr[i] >= 5880)
        lm_s = (ld >= 15) & (ld <= 33); lm_lon = (lo >= 105) & (lo <= 145)
        yr_voe.append(weighted_frac(overlap[np.ix_(lm_s, lm_lon)], ld[lm_s]))
        lm_von = (lo >= 115) & (lo <= 145)
        ov_von = overlap[:, lm_von]
        if ov_von.any():
            ra = ov_von.any(axis=1); ni = np.where(ra)[0]
            yr_von.append(ld[ni[0]] if len(ni) > 0 else np.nan)
        else:
            yr_von.append(np.nan)
    voe_def.append(np.nanmean(yr_voe))
    valid = [v for v in yr_von if np.isfinite(v)]
    von_def.append(np.nanmean(yr_von) if valid else np.nan)
voe_def = np.array(voe_def); von_def = np.array(von_def)
voe_dt = detrend(years, voe_def); von_dt = detrend(years, von_def)

print(f"\n{'':>20s} {'raw r':>8s} {'|Nino3.4':>9s} {'|DMI':>9s} {'|both':>9s}")
print("-" * 58)
partial_rows = []
for rn in HFD_R:
    h_dt = detrend(years, hfd_long[rn])
    # VOE → rn
    idx = voe_dt if rn == "SE China" else von_dt
    idx_name = "VOE" if rn == "SE China" else "VON"
    m = np.isfinite(idx) & np.isfinite(h_dt) & np.isfinite(nino34_dt) & np.isfinite(dmi_dt)
    r_raw, p_raw = stats.pearsonr(idx[m], h_dt[m])
    r_nino, p_nino = partial_r(h_dt, idx, nino34_dt)
    r_dmi, p_dmi = partial_r(h_dt, idx, dmi_dt)
    # Both
    X_both = np.column_stack([np.ones(m.sum()), nino34_dt[m], dmi_dt[m]])
    res_h = h_dt[m] - X_both @ lstsq(X_both, h_dt[m], rcond=None)[0]
    res_i = idx[m] - X_both @ lstsq(X_both, idx[m], rcond=None)[0]
    r_both, p_both = stats.pearsonr(res_h, res_i)
    partial_rows.append({
        "index": idx_name, "HFD_region": rn,
        "raw_r": r_raw, "raw_p": p_raw,
        "partial_Nino34_r": r_nino, "partial_Nino34_p": p_nino,
        "partial_DMI_r": r_dmi, "partial_DMI_p": p_dmi,
        "partial_both_r": r_both, "partial_both_p": p_both,
        "n": int(m.sum()),
    })

    def s(p): return "***" if p<0.001 else "**" if p<0.01 else "*" if p<0.05 else ""
    print(f"  {idx_name}→{rn:>9s} {r_raw:>+.3f}{s(p_raw):>3s} {r_nino:>+.3f}{s(p_nino):>3s} "
          f"{r_dmi:>+.3f}{s(p_dmi):>3s} {r_both:>+.3f}{s(p_both):>3s}")

pd.DataFrame(partial_rows).to_csv(
    f"{TABLE_OUT}/Table_T3_ENSO_IOD_partial_correlations.csv", index=False)

# Also check: are VOE/VON themselves correlated with ENSO/IOD?
def paired_corr(a, b):
    valid = np.isfinite(a) & np.isfinite(b)
    return stats.pearsonr(a[valid], b[valid])

print(f"\n  VOE vs Nino3.4: r={paired_corr(voe_dt, nino34_dt)[0]:+.3f}")
print(f"  VON vs Nino3.4: r={paired_corr(von_dt, nino34_dt)[0]:+.3f}")
print(f"  VOE vs DMI:     r={paired_corr(voe_dt, dmi_dt)[0]:+.3f}")
print(f"  VON vs DMI:     r={paired_corr(von_dt, dmi_dt)[0]:+.3f}")

ocean_rows = []
for index_name, index_values in [("VOE", voe_dt), ("VON", von_dt)]:
    for ocean_name, ocean_values in [("Nino3.4", nino34_dt), ("DMI", dmi_dt)]:
        valid = np.isfinite(index_values) & np.isfinite(ocean_values)
        r_ocean, p_ocean = stats.pearsonr(index_values[valid], ocean_values[valid])
        ocean_rows.append({"index": index_name, "ocean_index": ocean_name,
                           "r": r_ocean, "p": p_ocean, "n": int(valid.sum())})
pd.DataFrame(ocean_rows).to_csv(
    f"{TABLE_OUT}/Table_T5_VOE_VON_ocean_index_correlations.csv", index=False)

# ==================================================================
# D. 33°N SPLIT SENSITIVITY
# ==================================================================
print(f"\n{'='*90}")
print("D. 33N SPLIT SENSITIVITY")
print(f"{'='*90}")

LAT_SPLITS = [30, 31, 32, 33, 34, 35]
print(f"\n{'split':>6s} | {'VOE-SE':>7s} {'VON-KR':>7s} {'VON-JP':>7s} | {'VOE-VON':>8s} {'VOE-PC3':>8s}")
print("-" * 60)

split_rows = []
for lat_split in LAT_SPLITS:
    voe_s, von_s = [], []
    for yr in years:
        mask = all_years_p == yr
        z2_yr = all_z2[mask]; z5_yr = all_z5[mask]
        yr_voe, yr_von = [], []
        for i in range(len(z2_yr)):
            overlap = (z2_yr[i] >= 12520) & (z5_yr[i] >= 5880)
            lm_s = (ld >= 15) & (ld <= lat_split); lm_lon = (lo >= 105) & (lo <= 145)
            yr_voe.append(weighted_frac(overlap[np.ix_(lm_s, lm_lon)], ld[lm_s]))
            lm_von = (lo >= 115) & (lo <= 145)
            ov_von = overlap[:, lm_von]
            if ov_von.any():
                ra = ov_von.any(axis=1); ni = np.where(ra)[0]
                yr_von.append(ld[ni[0]] if len(ni) > 0 else np.nan)
            else:
                yr_von.append(np.nan)
        voe_s.append(np.nanmean(yr_voe))
        valid = [v for v in yr_von if np.isfinite(v)]
        von_s.append(np.nanmean(yr_von) if valid else np.nan)
    voe_s = np.array(voe_s); von_s = np.array(von_s)
    voe_sd = detrend(years, voe_s); von_sd = detrend(years, von_s)

    r_se, p_se = stats.pearsonr(voe_sd[np.isfinite(voe_sd)],
                                 detrend(years, hfd_long["SE China"])[np.isfinite(voe_sd)])
    m_v = np.isfinite(von_sd)
    r_kr, p_kr = stats.pearsonr(von_sd[m_v], detrend(years, hfd_long["Korea"])[m_v])
    r_jp, p_jp = stats.pearsonr(von_sd[m_v], detrend(years, hfd_long["Japan"])[m_v])
    m_vv = np.isfinite(voe_sd) & np.isfinite(von_sd)
    r_vv, _ = stats.pearsonr(voe_sd[m_vv], von_sd[m_vv])
    split_rows.append({
        "latitude_split_degN": lat_split,
        "VOE_SE_China_r": r_se, "VOE_SE_China_p": p_se,
        "VON_Korea_r": r_kr, "VON_Korea_p": p_kr,
        "VON_Japan_r": r_jp, "VON_Japan_p": p_jp,
        "VOE_VON_r": r_vv, "is_default": lat_split == 33,
    })

    mark = " <--" if lat_split == 33 else ""
    print(f"  {lat_split:>3d}N  | {r_se:>+.2f}{star(p_se):>3s} {r_kr:>+.2f}{star(p_kr):>3s} "
          f"{r_jp:>+.2f}{star(p_jp):>3s} | {r_vv:>+.3f}{mark}")

pd.DataFrame(split_rows).to_csv(
    f"{TABLE_OUT}/Table_T4_latitude_split_sensitivity.csv", index=False)
print(f"\nSaved publication tables to {TABLE_OUT}")
