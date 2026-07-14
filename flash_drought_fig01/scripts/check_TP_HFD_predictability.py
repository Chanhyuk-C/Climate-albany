"""
TP East AMJ GPH500 → JA HFD predictability analysis
Regions: SE China, China North, Korea, Japan

Methods (following prior studies):
  1. Pearson r: grid-point correlation + detrended regional correlation
  2. LOYO cross-validation skill (r_LOO, ACC)
  3. Hit Rate (above-normal tercile classification)
  4. Comparison: TP AMJ (ZE driver) vs Phil Sea SST MAM (EAJI driver)

References:
  - Christian et al. (2023, GRL): flash drought predictability
  - Kim & Wang (2007): seasonal prediction skill methodology
  - Goddard et al. (2010): skill scores in seasonal forecasts
"""
import os
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'

import numpy as np
import xarray as xr
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

BASE    = '/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought'
GPH_DIR = '/data1/ERA5/pressure_level/monthly_1.0/geopotential/dataset'
SST_DIR = '/data1/ERA5/single_level/monthly_1.0/sea_surface_temperature'
HFD_FILE = f'{BASE}/002.Percentile/004.Qing_relax/HFD_ERA5-land_RootSM_19822023.nc'

# Analysis period: overlap of HFD (1982-2023) and TP predictor
YEARS_ALL  = np.arange(1979, 2024)   # TP GPH500
YEARS_HFD  = np.arange(1982, 2024)   # HFD available
N_COMP     = 10

# JA pentad numbers (1-indexed from Jan1):
# Jul = pentads 37-42, Aug = pentads 43-48
JA_PENTADS = np.arange(37, 49)  # pentad 37-48 = JA (roughly)

# Regions: [lat_s, lat_n, lon_w, lon_e]
REGIONS = {
    'SE China':  (20, 35, 105, 125),
    'N China':   (35, 45, 100, 125),
    'Korea':     (33, 39, 124, 132),
    'Japan':     (30, 45, 128, 145),
}

# ── helpers ───────────────────────────────────────────────────────────────────
def detrend_1d(yr, v):
    sl, ic = np.polyfit(yr, v, 1)
    return v - (sl * yr + ic)

def lwm_box(data3d, lat1d, lon1d, lat_s, lat_n, lon_w, lon_e):
    lm  = (lat1d >= lat_s) & (lat1d <= lat_n)
    om  = (lon1d >= lon_w) & (lon1d <= lon_e)
    sub = data3d[:, lm, :][:, :, om]
    w   = np.cos(np.deg2rad(lat1d[lm]))
    nt  = sub.shape[0]
    out = np.full(nt, np.nan)
    for t in range(nt):
        s  = sub[t]
        wt = np.broadcast_to(w[:, None], s.shape).copy().astype(float)
        wt[np.isnan(s)] = 0.0
        tw = wt.sum()
        if tw > 0:
            out[t] = np.nansum(s * wt) / tw
    return out

def loyo_skill(predictor, target):
    """Leave-One-Year-Out correlation skill."""
    n     = len(predictor)
    pred_loo = np.full(n, np.nan)
    for i in range(n):
        mask  = np.ones(n, bool); mask[i] = False
        x_tr  = predictor[mask]; y_tr = target[mask]
        if np.std(x_tr) == 0:
            continue
        sl, ic = np.polyfit(x_tr, y_tr, 1)
        pred_loo[i] = sl * predictor[i] + ic
    ok = np.isfinite(pred_loo) & np.isfinite(target)
    if ok.sum() < 3:
        return np.nan, np.nan
    r, p = stats.pearsonr(pred_loo[ok], target[ok])
    return r, p

def hit_rate_above_normal(predictor, target):
    """
    Tercile-based hit rate for above-normal category.
    Returns fraction of years where top-tercile predictor → top-tercile target.
    """
    t33, t66 = np.percentile(predictor, [33.3, 66.7])
    # above normal predictor years
    hi_pred = predictor >= t66
    # above normal target years
    t33t, t66t = np.percentile(target, [33.3, 66.7])
    hi_tgt  = target >= t66t
    if hi_pred.sum() == 0:
        return np.nan
    return hi_tgt[hi_pred].mean()

def star(p):
    return '***' if p < .001 else '**' if p < .01 else '*' if p < .05 else 'n.s.'

# ── 1. Load JA HFD annual frequency maps ────────────────────────────────────
print('Loading HFD data (JA annual frequency) …')
ds_hfd = xr.open_dataset(HFD_FILE)
# pentad coordinate: select JA months (pentads 37-48)
# The 'pentad' variable in dataset is 1-indexed pentad within year
pent = ds_hfd['pentad'].values
ja_mask = np.isin(pent, JA_PENTADS)

freq_all = ds_hfd['frequency'].values.astype(float)  # (time, lat, lon)
lat_h    = ds_hfd['lat'].values
lon_h    = ds_hfd['lon'].values
time_h   = ds_hfd['time'].values
ds_hfd.close()

# Annual JA HFD frequency per grid point: fraction of JA pentads with HFD
years_raw = np.array([int(str(t)[:4]) for t in time_h])
hfd_annual = {}   # year → 2D array (lat, lon)
for yr in YEARS_HFD:
    yr_ja = (years_raw == yr) & ja_mask
    if yr_ja.sum() > 0:
        hfd_annual[yr] = np.nanmean(freq_all[yr_ja], axis=0)   # fraction

hfd_map = np.array([hfd_annual[yr] for yr in YEARS_HFD])  # (nyear, nlat, nlon)
print(f'  HFD map shape: {hfd_map.shape}, years: {YEARS_HFD[0]}-{YEARS_HFD[-1]}')

# Subset to east Asia (10-60N, 60-160E) matching HFD lat/lon grid
lat_ea = lat_h[(lat_h >= 10) & (lat_h <= 60)]
lon_ea = lon_h[(lon_h >= 60) & (lon_h <= 160)]
la_idx = np.where((lat_h >= 10) & (lat_h <= 60))[0]
lo_idx = np.where((lon_h >= 60) & (lon_h <= 160))[0]
hfd_ea = hfd_map[:, la_idx[:, None], lo_idx]   # (nyear, nlat_ea, nlon_ea)

# ── 2. Load AMJ GPH500 → TP predictor ────────────────────────────────────────
print('Loading AMJ GPH500 for TP predictor …')
gph500_AMJ = []
lat_g = lon_g = None
for yr in YEARS_ALL:
    sl = []
    for mo in [4, 5, 6]:
        ds = xr.open_dataset(f'{GPH_DIR}/ERA5m_{yr}{mo:02d}.nc')
        z  = ds['z'].squeeze()
        if lat_g is None:
            lat_g = z.latitude.values; lon_g = z.longitude.values
        lv = 'level' if 'level' in z.dims else 'pressure_level'
        sl.append(z.sel({lv: 500}).values / 9.80665)
        ds.close()
    gph500_AMJ.append(np.mean(sl, axis=0))
gph500_AMJ = np.array(gph500_AMJ)

tp_raw_all = lwm_box(gph500_AMJ, lat_g, lon_g, 28, 38, 90, 105)
tp_dt_all  = detrend_1d(YEARS_ALL, tp_raw_all)

# Subset TP to HFD period (1982-2023)
tp_mask = np.isin(YEARS_ALL, YEARS_HFD)
tp_raw  = tp_raw_all[tp_mask]
tp_dt   = tp_dt_all[tp_mask]

print(f'  TP predictor: n={len(tp_dt)}, mean={tp_dt.mean():.2f}, std={tp_dt.std():.2f}')

# ── 3. Load Phil Sea SST (MAM, 5-20N, 120-150E) ───────────────────────────────
print('Loading Phil Sea SST (MAM) …')
phil_raw = []
for yr in YEARS_HFD:
    sl_sst = []
    for mo in [3, 4, 5]:
        try:
            ds = xr.open_dataset(f'{SST_DIR}/ERA5m_{yr}{mo:02d}.nc')
            sst = ds['sst'].squeeze()
            la_s = sst.latitude.values; lo_s = sst.longitude.values
            lm = (la_s >= 5) & (la_s <= 20)
            om = (lo_s >= 120) & (lo_s <= 150)
            sub = sst.values[lm, :][:, om]
            w   = np.cos(np.deg2rad(la_s[lm]))
            sl_sst.append(np.nansum(sub * w[:, None]) / np.nansum(~np.isnan(sub) * w[:, None]))
            ds.close()
        except Exception:
            sl_sst.append(np.nan)
    phil_raw.append(np.nanmean(sl_sst))

phil_raw = np.array(phil_raw)
phil_dt  = detrend_1d(YEARS_HFD, phil_raw)

# ── 4. Detrend HFD map ────────────────────────────────────────────────────────
print('Detrending HFD maps …')
hfd_dt = np.empty_like(hfd_ea)
for i in range(hfd_ea.shape[1]):
    for j in range(hfd_ea.shape[2]):
        v = hfd_ea[:, i, j]
        if np.isfinite(v).sum() > 5:
            hfd_dt[:, i, j] = detrend_1d(YEARS_HFD, v)
        else:
            hfd_dt[:, i, j] = np.nan

# ── 5. Grid-point correlation: TP AMJ → JA HFD ───────────────────────────────
print('Computing grid-point correlations (TP AMJ → JA HFD) …')
nlat_ea, nlon_ea = len(lat_ea), len(lon_ea)
r_tp   = np.full((nlat_ea, nlon_ea), np.nan)
p_tp   = np.full((nlat_ea, nlon_ea), np.nan)
r_phil = np.full((nlat_ea, nlon_ea), np.nan)
p_phil = np.full((nlat_ea, nlon_ea), np.nan)

for i in range(nlat_ea):
    for j in range(nlon_ea):
        v = hfd_dt[:, i, j]
        ok = np.isfinite(v) & np.isfinite(tp_dt)
        if ok.sum() >= 10:
            r_tp[i, j],   p_tp[i, j]   = stats.pearsonr(tp_dt[ok],   v[ok])
        ok2 = np.isfinite(v) & np.isfinite(phil_dt)
        if ok2.sum() >= 10:
            r_phil[i, j], p_phil[i, j] = stats.pearsonr(phil_dt[ok2], v[ok2])

# ── 6. Regional correlation + LOYO skill + Hit Rate ──────────────────────────
print('\n=== Regional Predictability Analysis ===')
print(f'Period: {YEARS_HFD[0]}-{YEARS_HFD[-1]}, N={len(YEARS_HFD)} years\n')

results = {}
for rname, (la_s, la_n, lo_w, lo_e) in REGIONS.items():
    # Regional HFD mean (detrended, lat-weighted)
    la_m = (lat_ea >= la_s) & (lat_ea <= la_n)
    lo_m = (lon_ea >= lo_w) & (lon_ea <= lo_e)
    sub  = hfd_dt[:, la_m, :][:, :, lo_m]
    w    = np.cos(np.deg2rad(lat_ea[la_m]))
    hfd_reg = np.full(len(YEARS_HFD), np.nan)
    for t in range(len(YEARS_HFD)):
        s  = sub[t]
        wt = np.broadcast_to(w[:, None], s.shape).copy().astype(float)
        wt[np.isnan(s)] = 0.0
        tw = wt.sum()
        if tw > 0:
            hfd_reg[t] = np.nansum(s * wt) / tw

    ok = np.isfinite(hfd_reg) & np.isfinite(tp_dt)

    # TP predictor
    r_raw, p_raw   = stats.pearsonr(tp_dt[ok], hfd_reg[ok])
    r_loo, p_loo   = loyo_skill(tp_dt[ok], hfd_reg[ok])
    hr              = hit_rate_above_normal(tp_dt[ok], hfd_reg[ok])

    # Phil SST predictor
    ok2 = np.isfinite(hfd_reg) & np.isfinite(phil_dt)
    r_p, p_p       = stats.pearsonr(phil_dt[ok2], hfd_reg[ok2])
    r_ploo, _      = loyo_skill(phil_dt[ok2], hfd_reg[ok2])
    hr_p            = hit_rate_above_normal(phil_dt[ok2], hfd_reg[ok2])

    results[rname] = dict(
        hfd_reg=hfd_reg,
        r_tp=r_raw, p_tp=p_raw, r_loo_tp=r_loo, hr_tp=hr,
        r_phil=r_p, p_phil=p_p, r_loo_phil=r_ploo, hr_phil=hr_p,
    )

# ── 7. Print summary table ────────────────────────────────────────────────────
print(f"{'Region':<12} {'── TP AMJ Predictor ─────────────────':<40} {'── Phil SST MAM Predictor ──────────'}")
print(f"{'':12} {'r':>6} {'sig':>5} {'r_LOO':>7} {'HitRate':>8}  │  {'r':>6} {'sig':>5} {'r_LOO':>7} {'HitRate':>8}")
print('-' * 95)
for rname, res in results.items():
    print(f"{rname:<12} "
          f"{res['r_tp']:>+6.3f} {star(res['p_tp']):>5} {res['r_loo_tp']:>+7.3f} {res['hr_tp']:>8.1%}  │  "
          f"{res['r_phil']:>+6.3f} {star(res['p_phil']):>5} {res['r_loo_phil']:>+7.3f} {res['hr_phil']:>8.1%}")

print()
print('Notes:')
print('  r     = Pearson correlation (detrended)')
print('  r_LOO = Leave-One-Year-Out cross-validated correlation skill')
print('  HitRate = Fraction of top-tercile predictor years that also show top-tercile HFD')
print('  TP AMJ   = TP East GPH500 (28-38N, 90-105E), April-May-June')
print('  Phil SST = Phil Sea SST (5-20N, 120-150E), March-April-May')

# ── 8. Also test multiple lead times for TP predictor ────────────────────────
print('\n=== TP East GPH500 Lead Time Dependence → SE China HFD ===')
season_windows = {
    'DJF': [12, 1, 2],
    'MAM': [3, 4, 5],
    'AMJ': [4, 5, 6],
    'MJJ': [5, 6, 7],
    'JJA': [6, 7, 8],
    'JA' : [7, 8],
}
hfd_sec = results['SE China']['hfd_reg']

print(f"{'Season':<8} {'r':>7} {'sig':>5} {'r_LOO':>7}")
print('-' * 35)
for sname, months in season_windows.items():
    tp_s = []
    for yr in YEARS_HFD:
        sl = []
        for mo in months:
            actual_yr = yr - 1 if (sname == 'DJF' and mo == 12) else yr
            try:
                ds = xr.open_dataset(f'{GPH_DIR}/ERA5m_{actual_yr}{mo:02d}.nc')
                z  = ds['z'].squeeze()
                lv = 'level' if 'level' in z.dims else 'pressure_level'
                sl.append(lwm_box(z.sel({lv: 500}).values[np.newaxis] / 9.80665,
                                  lat_g, lon_g, 28, 38, 90, 105)[0])
                ds.close()
            except Exception:
                sl.append(np.nan)
        tp_s.append(np.nanmean(sl))
    tp_s  = np.array(tp_s)
    tp_dt_s = detrend_1d(YEARS_HFD, tp_s)
    ok = np.isfinite(tp_dt_s) & np.isfinite(hfd_sec)
    if ok.sum() >= 10:
        r, p       = stats.pearsonr(tp_dt_s[ok], hfd_sec[ok])
        r_loo, _   = loyo_skill(tp_dt_s[ok], hfd_sec[ok])
        print(f'{sname:<8} {r:>+7.3f} {star(p):>5} {r_loo:>+7.3f}')
    else:
        print(f'{sname:<8}   N/A')

print('\nDone.')
