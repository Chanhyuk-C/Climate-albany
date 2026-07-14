"""
Mediated predictability analysis (two-stage):
  Stage 1:  AMJ TP GPH500    → ZE (JA)          [3-month lead]
  Stage 1b: MAM Phil SST     → EAJI (JA)         [3-4 month lead]
  Stage 2:  ZE (JA)          → SE China HFD      [concurrent diagnostic]
  Stage 2b: EAJI (JA)        → Korea+Japan HFD   [concurrent diagnostic]

Combines both stages to quantify:
  "Top-tercile TP AMJ → ZE +X°lon → SE China HFD +Y% above normal"
  "Top-tercile Phil SST MAM → EAJI +Xσ → Korea+Japan HFD +Y% above normal"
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
UWD_DIR = '/data1/ERA5/pressure_level/monthly_1.0/u_component_of_wind/dataset'
SST_DIR = '/data1/ERA5/single_level/monthly_1.0/sea_surface_temperature'
HFD_FILE = f'{BASE}/002.Percentile/004.Qing_relax/HFD_ERA5-land_RootSM_19822023.nc'

YEARS_ALL = np.arange(1979, 2024)  # TP, EAJI predictors
YEARS_HFD = np.arange(1982, 2024)  # HFD available
N_COMP    = 10

# JA pentads in year (37–48)
JA_PENTADS = np.arange(37, 49)

REGIONS = {
    'SE China':    (20, 35, 105, 125),
    'Korea+Japan': (30, 45, 124, 145),
    'Korea':       (33, 39, 124, 132),
    'Japan':       (30, 45, 128, 145),
}

# ── helpers ───────────────────────────────────────────────────────────────────
def detrend_1d(yr, v):
    sl, ic = np.polyfit(yr, v, 1)
    return v - (sl * yr + ic)

def lwm_box_1d(data2d, lat1d, lon1d, lat_s, lat_n, lon_w, lon_e):
    """Lat-weighted area mean for a single (lat, lon) field."""
    lm  = (lat1d >= lat_s) & (lat1d <= lat_n)
    om  = (lon1d >= lon_w) & (lon1d <= lon_e)
    sub = data2d[lm, :][:, om].astype(float)
    w   = np.cos(np.deg2rad(lat1d[lm]))
    wt  = np.broadcast_to(w[:, None], sub.shape).copy()
    wt[np.isnan(sub)] = 0.0
    tw  = wt.sum()
    return np.nansum(sub * wt) / tw if tw > 0 else np.nan

def lwm_box(data3d, lat1d, lon1d, lat_s, lat_n, lon_w, lon_e):
    return np.array([lwm_box_1d(data3d[t], lat1d, lon1d,
                                lat_s, lat_n, lon_w, lon_e)
                     for t in range(data3d.shape[0])])

def loyo_skill(x, y):
    """Leave-One-Year-Out cross-validated correlation."""
    n, pred = len(x), np.full(len(x), np.nan)
    for i in range(n):
        m = np.ones(n, bool); m[i] = False
        sl, ic = np.polyfit(x[m], y[m], 1)
        pred[i] = sl * x[i] + ic
    ok = np.isfinite(pred) & np.isfinite(y)
    return stats.pearsonr(pred[ok], y[ok]) if ok.sum() >= 3 else (np.nan, np.nan)

def tercile_composite(predictor, target, label_pred='predictor', label_tgt='target'):
    """
    Returns mean of target for top/mid/bottom tercile of predictor,
    and the anomaly (top - bottom) relative to the overall mean.
    """
    t33, t66 = np.percentile(predictor, [33.3, 66.7])
    hi = predictor >= t66
    lo = predictor <= t33
    return {
        'hi_mean': target[hi].mean(),
        'lo_mean': target[lo].mean(),
        'all_mean': target.mean(),
        'hi_anom': target[hi].mean() - target.mean(),
        'lo_anom': target[lo].mean() - target.mean(),
        'hi_n': hi.sum(), 'lo_n': lo.sum(),
    }

def star(p):
    return '***' if p < .001 else '**' if p < .01 else '*' if p < .05 else 'n.s.'

# ── 1. Load JA HFD annual frequency per region ───────────────────────────────
print('Loading HFD data …')
ds_hfd   = xr.open_dataset(HFD_FILE)
pent     = ds_hfd['pentad'].values
ja_mask  = np.isin(pent, JA_PENTADS)
freq_all = ds_hfd['frequency'].values.astype(float)
lat_h    = ds_hfd['lat'].values
lon_h    = ds_hfd['lon'].values
time_h   = ds_hfd['time'].values
ds_hfd.close()

years_raw = np.array([int(str(t)[:4]) for t in time_h])

# Compute annual JA HFD frequency per region
hfd_reg = {r: [] for r in REGIONS}
for yr in YEARS_HFD:
    yr_ja = (years_raw == yr) & ja_mask
    if yr_ja.sum() == 0:
        for r in REGIONS:
            hfd_reg[r].append(np.nan)
        continue
    fr_yr = np.nanmean(freq_all[yr_ja], axis=0)  # fraction of JA pentads active (lat,lon)
    for rname, (la_s, la_n, lo_w, lo_e) in REGIONS.items():
        hfd_reg[rname].append(lwm_box_1d(fr_yr, lat_h, lon_h, la_s, la_n, lo_w, lo_e))

hfd_reg   = {r: np.array(v) for r, v in hfd_reg.items()}
hfd_dt    = {r: detrend_1d(YEARS_HFD, v) for r, v in hfd_reg.items()}

# Convert to % (× 100) for readability
for r in REGIONS:
    hfd_reg[r] *= 100
    hfd_dt[r]  *= 100

print('  HFD mean (%) per region:')
for r in REGIONS:
    print(f'    {r:<15}: {hfd_reg[r].mean():.1f}% ± {hfd_reg[r].std():.1f}%')

# ── 2. Load all predictors (1979-2023) ────────────────────────────────────────
print('\nLoading GPH500 (AMJ) and U200 (JA) for TP + EAJI …')
gph500_AMJ = []
u200_JA    = []
gph200_JA  = []
gph500_JA  = []
lat_g = lon_g = None

for yr in YEARS_ALL:
    # AMJ GPH500
    sl_amj = []
    for mo in [4, 5, 6]:
        ds = xr.open_dataset(f'{GPH_DIR}/ERA5m_{yr}{mo:02d}.nc')
        z  = ds['z'].squeeze()
        if lat_g is None:
            lat_g = z.latitude.values; lon_g = z.longitude.values
        lv = 'level' if 'level' in z.dims else 'pressure_level'
        sl_amj.append(z.sel({lv: 500}).values / 9.80665)
        ds.close()
    gph500_AMJ.append(np.mean(sl_amj, axis=0))

    # JA U200, GPH200, GPH500
    sl_u, sl_z200, sl_z500 = [], [], []
    for mo in [7, 8]:
        dsu = xr.open_dataset(f'{UWD_DIR}/ERA5m_{yr}{mo:02d}.nc')
        dsg = xr.open_dataset(f'{GPH_DIR}/ERA5m_{yr}{mo:02d}.nc')
        u   = dsu['u'].squeeze()
        z   = dsg['z'].squeeze()
        lv  = 'level' if 'level' in u.dims else 'pressure_level'
        sl_u.append(u.sel({lv: 200}).values)
        sl_z200.append(z.sel({lv: 200}).values / 9.80665)
        sl_z500.append(z.sel({lv: 500}).values / 9.80665)
        dsu.close(); dsg.close()
    u200_JA.append(np.mean(sl_u, axis=0))
    gph200_JA.append(np.mean(sl_z200, axis=0))
    gph500_JA.append(np.mean(sl_z500, axis=0))

gph500_AMJ = np.array(gph500_AMJ)
u200_JA    = np.array(u200_JA)
gph200_JA  = np.array(gph200_JA)
gph500_JA  = np.array(gph500_JA)

# ── 3. Compute ZE ─────────────────────────────────────────────────────────────
print('Computing ZE …')
def compute_ze(z200_3d, z500_3d, lat1d, lon1d):
    lat_m    = (lat1d >= 25) & (lat1d <= 35)
    lon_e100 = lon1d >= 100
    w        = np.cos(np.deg2rad(lat1d[lat_m]))
    nyear    = z200_3d.shape[0]
    ze       = np.full(nyear, np.nan)
    for i in range(nyear):
        sah_e, wnp_w = [], []
        for li, li_idx in enumerate(np.where(lat_m)[0]):
            row = z200_3d[i, li_idx, :]
            v   = np.where(row >= 12480)[0]
            sah_e.append((lon1d[v[-1]] if len(v) else lon1d[0], w[li]))
            row2 = z500_3d[i, li_idx, :].copy(); row2[~lon_e100] = 0
            v2   = np.where(row2 >= 5880)[0]
            wnp_w.append((lon1d[v2[0]] if len(v2) else lon1d[-1], w[li]))
        ze[i] = (np.average([a for a, _ in sah_e], weights=[b for _, b in sah_e]) -
                 np.average([a for a, _ in wnp_w], weights=[b for _, b in wnp_w]))
    return ze

ze_raw = compute_ze(gph200_JA, gph500_JA, lat_g, lon_g)  # (nyear,) 1979-2023
ze_dt  = detrend_1d(YEARS_ALL, ze_raw)

# ── 4. Compute EAJI ──────────────────────────────────────────────────────────
print('Computing EAJI …')
def compute_eaji(u200_3d, lat1d, lon1d):
    lat_n = (lat1d >= 40) & (lat1d <= 50)
    lat_s = (lat1d >= 30) & (lat1d <= 40)
    lon_m = (lon1d >= 120) & (lon1d <= 150)
    wn = np.cos(np.deg2rad(lat1d[lat_n]))
    ws = np.cos(np.deg2rad(lat1d[lat_s]))
    ny = u200_3d.shape[0]
    eaji = np.full(ny, np.nan)
    for i in range(ny):
        un = u200_3d[i][lat_n, :][:, lon_m]
        us = u200_3d[i][lat_s, :][:, lon_m]
        eaji[i] = (np.average(un.mean(axis=1), weights=wn) -
                   np.average(us.mean(axis=1), weights=ws))
    return eaji

eaji_raw = compute_eaji(u200_JA, lat_g, lon_g)
eaji_dt  = detrend_1d(YEARS_ALL, eaji_raw)

# ── 5. TP AMJ predictor ───────────────────────────────────────────────────────
tp_raw = lwm_box(gph500_AMJ, lat_g, lon_g, 28, 38, 90, 105)
tp_dt  = detrend_1d(YEARS_ALL, tp_raw)

# ── 6. Phil SST MAM predictor ────────────────────────────────────────────────
print('Loading Phil Sea SST (MAM) …')
phil_raw = []
for yr in YEARS_ALL:
    sl_sst = []
    for mo in [3, 4, 5]:
        try:
            ds  = xr.open_dataset(f'{SST_DIR}/ERA5m_{yr}{mo:02d}.nc')
            sst = ds['sst'].squeeze()
            sl_sst.append(lwm_box_1d(sst.values,
                                      sst.latitude.values, sst.longitude.values,
                                      5, 20, 120, 150))
            ds.close()
        except Exception:
            sl_sst.append(np.nan)
    phil_raw.append(np.nanmean(sl_sst))
phil_raw = np.array(phil_raw)
phil_dt  = detrend_1d(YEARS_ALL, phil_raw)

# ── 7. Subset all to HFD period (1982-2023) ───────────────────────────────────
mask = np.isin(YEARS_ALL, YEARS_HFD)
ze_dt_h    = ze_dt[mask]
ze_raw_h   = ze_raw[mask]
eaji_dt_h  = eaji_dt[mask]
eaji_raw_h = eaji_raw[mask]
tp_dt_h    = tp_dt[mask]
phil_dt_h  = phil_dt[mask]

# ── 8. Stage 1: Spring predictors → Circulation indices ───────────────────────
print('\n' + '='*70)
print('STAGE 1: Spring Predictors → Summer Circulation Indices')
print('='*70)

r1_tp_ze,  p1_tp_ze   = stats.pearsonr(tp_dt_h,   ze_dt_h)
r1_ps_eaji, p1_ps_eaji = stats.pearsonr(phil_dt_h, eaji_dt_h)

# Regression slopes
sl_tp_ze,  ic_tp_ze  = np.polyfit(tp_dt_h,   ze_dt_h,   1)
sl_ps_eaji, ic_ps_eaji = np.polyfit(phil_dt_h, eaji_dt_h, 1)

print(f'\n  TP AMJ GPH500 → ZE(JA):')
print(f'    r = {r1_tp_ze:+.3f}{star(p1_tp_ze)}, slope = {sl_tp_ze:.3f} °lon/m')
print(f'    per 1σ TP ({tp_dt_h.std():.1f}m) → ZE {sl_tp_ze*tp_dt_h.std():+.2f}°lon')

print(f'\n  Phil SST MAM → EAJI(JA):')
print(f'    r = {r1_ps_eaji:+.3f}{star(p1_ps_eaji)}, slope = {sl_ps_eaji:.3f} m/s per K')
print(f'    per 1σ Phil SST ({phil_dt_h.std():.3f}K) → EAJI {sl_ps_eaji*phil_dt_h.std():+.2f} m/s')

# ── 9. Stage 2: Circulation → HFD ────────────────────────────────────────────
print('\n' + '='*70)
print('STAGE 2: Circulation Indices → Regional HFD')
print('='*70)

for rname in ['SE China', 'Korea+Japan', 'Korea', 'Japan']:
    hfd  = hfd_dt[rname]
    ok_z = np.isfinite(ze_dt_h) & np.isfinite(hfd)
    ok_e = np.isfinite(eaji_dt_h) & np.isfinite(hfd)

    r_ze,   p_ze   = stats.pearsonr(ze_dt_h[ok_z],   hfd[ok_z])
    r_eaji, p_eaji = stats.pearsonr(eaji_dt_h[ok_e], hfd[ok_e])
    sl_ze   = np.polyfit(ze_dt_h[ok_z],   hfd[ok_z],   1)[0]
    sl_eaji = np.polyfit(eaji_dt_h[ok_e], hfd[ok_e],   1)[0]

    print(f'\n  {rname}:')
    print(f'    ZE  → HFD:  r={r_ze:+.3f}{star(p_ze)},  slope={sl_ze:.3f} %/°lon')
    print(f'    EAJI → HFD: r={r_eaji:+.3f}{star(p_eaji)}, slope={sl_eaji:.3f} %/(m/s)')

# ── 10. Combined (two-stage) predictability ───────────────────────────────────
print('\n' + '='*70)
print('COMBINED: Spring Predictor → Circulation → HFD (Two-Stage)')
print('='*70)

# Two-stage prediction:
#   ZE_hat  = sl_tp_ze * TP_AMJ + ic_tp_ze
#   HFD_hat = sl_ze * ZE_hat + ic_hfd
# This propagates TP predictor through ZE to HFD

hfd_sec = hfd_dt['SE China']
hfd_kj  = hfd_dt['Korea+Japan']
hfd_k   = hfd_dt['Korea']
hfd_j   = hfd_dt['Japan']

ok_s = (np.isfinite(tp_dt_h) & np.isfinite(ze_dt_h) &
        np.isfinite(hfd_sec) & np.isfinite(hfd_kj))

# Stage 2 regressions on full overlap
sl_ze_sec,   ic_ze_sec   = np.polyfit(ze_dt_h[ok_s],   hfd_sec[ok_s],  1)
sl_ze_kj,    ic_ze_kj    = np.polyfit(ze_dt_h[ok_s],   hfd_kj[ok_s],   1)
sl_eaji_kj,  ic_eaji_kj  = np.polyfit(eaji_dt_h[ok_s], hfd_kj[ok_s],   1)
sl_eaji_k,   ic_eaji_k   = np.polyfit(eaji_dt_h[ok_s], hfd_k[ok_s],    1)
sl_eaji_j,   ic_eaji_j   = np.polyfit(eaji_dt_h[ok_s], hfd_j[ok_s],    1)

# Stage 1: ZE_hat from TP
ze_hat_from_tp = sl_tp_ze * tp_dt_h[ok_s] + ic_tp_ze

# Stage 2: HFD predicted via ZE_hat
hfd_sec_hat = sl_ze_sec * ze_hat_from_tp + ic_ze_sec

# Evaluate mediated prediction
r_med_sec, p_med_sec = stats.pearsonr(hfd_sec_hat, hfd_sec[ok_s])
r_loo_med_sec, _     = loyo_skill(ze_hat_from_tp, hfd_sec[ok_s])

print(f'\n  TP AMJ → ZE → SE China HFD (two-stage):')
print(f'    Mediated r = {r_med_sec:+.3f}{star(p_med_sec)}')
print(f'    LOYO skill = {r_loo_med_sec:+.3f}')

# Stage 1: EAJI_hat from Phil SST
eaji_hat_from_phil = sl_ps_eaji * phil_dt_h[ok_s] + ic_ps_eaji

# Stage 2: Korea+Japan HFD predicted via EAJI_hat
hfd_kj_hat  = sl_eaji_kj  * eaji_hat_from_phil + ic_eaji_kj
hfd_k_hat   = sl_eaji_k   * eaji_hat_from_phil + ic_eaji_k
hfd_j_hat   = sl_eaji_j   * eaji_hat_from_phil + ic_eaji_j

r_med_kj, p_med_kj = stats.pearsonr(hfd_kj_hat, hfd_kj[ok_s])
r_med_k,  p_med_k  = stats.pearsonr(hfd_k_hat,  hfd_k[ok_s])
r_med_j,  p_med_j  = stats.pearsonr(hfd_j_hat,  hfd_j[ok_s])
r_loo_med_kj, _    = loyo_skill(eaji_hat_from_phil, hfd_kj[ok_s])

print(f'\n  Phil SST MAM → EAJI → Korea+Japan HFD (two-stage):')
print(f'    Mediated r(Korea+Japan) = {r_med_kj:+.3f}{star(p_med_kj)}')
print(f'    Mediated r(Korea)       = {r_med_k:+.3f}{star(p_med_k)}')
print(f'    Mediated r(Japan)       = {r_med_j:+.3f}{star(p_med_j)}')
print(f'    LOYO skill (K+J)        = {r_loo_med_kj:+.3f}')

# ── 11. Tercile composite: quantify expected HFD change ───────────────────────
print('\n' + '='*70)
print('TERCILE COMPOSITES: Quantified HFD anomaly by predictor category')
print('='*70)

print('\n[TP AMJ → ZE → SE China HFD]')
tc_tp_ze  = tercile_composite(tp_dt_h[ok_s], ze_dt_h[ok_s])
tc_tp_hfd = tercile_composite(tp_dt_h[ok_s], hfd_sec[ok_s])
tc_ze_hfd = tercile_composite(ze_dt_h[ok_s], hfd_sec[ok_s])

ze_clim = ze_raw_h[ok_s].mean()
print(f'  ZE climatology: {ze_clim:.1f}°lon')
print(f'  When TP AMJ is top-tercile (High TP):')
print(f'    → ZE anomaly = {tc_tp_ze["hi_anom"]:+.2f}°lon  '
      f'(ZE = {ze_clim + tc_tp_ze["hi_anom"]:.1f}°lon, '
      f'{tc_tp_ze["hi_anom"]/ze_raw_h[ok_s].std()*100:+.0f}% of σ)')
print(f'    → SE China HFD anomaly = {tc_tp_hfd["hi_anom"]:+.2f}%  '
      f'(HFD = {tc_tp_hfd["hi_mean"]:.1f}%)')
print(f'  When TP AMJ is bottom-tercile (Low TP):')
print(f'    → ZE anomaly = {tc_tp_ze["lo_anom"]:+.2f}°lon')
print(f'    → SE China HFD anomaly = {tc_tp_hfd["lo_anom"]:+.2f}%  '
      f'(HFD = {tc_tp_hfd["lo_mean"]:.1f}%)')
print(f'\n  Direct ZE → SE China HFD (for reference):')
print(f'  When ZE is top-tercile:  HFD = {tc_ze_hfd["hi_mean"]:.1f}%  '
      f'(anom = {tc_ze_hfd["hi_anom"]:+.2f}%)')
print(f'  When ZE is bottom-tercile: HFD = {tc_ze_hfd["lo_mean"]:.1f}%  '
      f'(anom = {tc_ze_hfd["lo_anom"]:+.2f}%)')

print('\n[Phil SST MAM → EAJI → Korea+Japan HFD]')
tc_ps_eaji = tercile_composite(phil_dt_h[ok_s], eaji_dt_h[ok_s])
tc_ps_kj   = tercile_composite(phil_dt_h[ok_s], hfd_kj[ok_s])
tc_ps_k    = tercile_composite(phil_dt_h[ok_s], hfd_k[ok_s])
tc_ps_j    = tercile_composite(phil_dt_h[ok_s], hfd_j[ok_s])
tc_eaji_kj = tercile_composite(eaji_dt_h[ok_s], hfd_kj[ok_s])
tc_eaji_k  = tercile_composite(eaji_dt_h[ok_s], hfd_k[ok_s])
tc_eaji_j  = tercile_composite(eaji_dt_h[ok_s], hfd_j[ok_s])

eaji_clim = eaji_raw_h[ok_s].mean()
print(f'  EAJI climatology: {eaji_clim:.2f} m/s')
print(f'\n  When Phil SST is top-tercile (Warm Phil Sea):')
print(f'    → EAJI anomaly = {tc_ps_eaji["hi_anom"]:+.2f} m/s  '
      f'(EAJI = {eaji_clim + tc_ps_eaji["hi_anom"]:.2f} m/s)')
print(f'    → Korea+Japan HFD anomaly = {tc_ps_kj["hi_anom"]:+.2f}%  '
      f'(HFD = {tc_ps_kj["hi_mean"]:.1f}%)')
print(f'    → Korea HFD anomaly       = {tc_ps_k["hi_anom"]:+.2f}%')
print(f'    → Japan HFD anomaly       = {tc_ps_j["hi_anom"]:+.2f}%')
print(f'\n  When Phil SST is bottom-tercile (Cool Phil Sea):')
print(f'    → EAJI anomaly = {tc_ps_eaji["lo_anom"]:+.2f} m/s')
print(f'    → Korea+Japan HFD anomaly = {tc_ps_kj["lo_anom"]:+.2f}%  '
      f'(HFD = {tc_ps_kj["lo_mean"]:.1f}%)')
print(f'\n  Direct EAJI → HFD (for reference):')
print(f'  ZE→K+J top-tercile:    HFD = {tc_eaji_kj["hi_mean"]:.1f}%  (anom={tc_eaji_kj["hi_anom"]:+.2f}%)')
print(f'  ZE→K+J bottom-tercile: HFD = {tc_eaji_kj["lo_mean"]:.1f}%  (anom={tc_eaji_kj["lo_anom"]:+.2f}%)')
print(f'  ZE→Korea top-tercile:  HFD = {tc_eaji_k["hi_mean"]:.1f}%  (anom={tc_eaji_k["hi_anom"]:+.2f}%)')
print(f'  ZE→Japan top-tercile:  HFD = {tc_eaji_j["hi_mean"]:.1f}%  (anom={tc_eaji_j["hi_anom"]:+.2f}%)')

# ── 12. Summary ───────────────────────────────────────────────────────────────
print('\n' + '='*70)
print('SUMMARY')
print('='*70)
print(f"""
Pathway 1 — ZE (TP-driven, SAH eastward extension):
  AMJ TP heating → ZE(JA): r={r1_tp_ze:+.3f}{star(p1_tp_ze)}
  ZE(JA) → SE China HFD:   r={stats.pearsonr(ze_dt_h[ok_s], hfd_sec[ok_s])[0]:+.3f}{star(stats.pearsonr(ze_dt_h[ok_s], hfd_sec[ok_s])[1])}
  Two-stage (TP→ZE→HFD):   r={r_med_sec:+.3f}{star(p_med_sec)}, LOO={r_loo_med_sec:+.3f}

  Tercile quantification:
    High TP year → SE China HFD = {tc_tp_hfd["hi_mean"]:.1f}% ({tc_tp_hfd["hi_anom"]:+.1f}% anomaly)
    Low  TP year → SE China HFD = {tc_tp_hfd["lo_mean"]:.1f}% ({tc_tp_hfd["lo_anom"]:+.1f}% anomaly)

Pathway 2 — EAJI (Phil SST-driven, jet northward shift):
  MAM Phil SST → EAJI(JA): r={r1_ps_eaji:+.3f}{star(p1_ps_eaji)}
  EAJI(JA) → K+J HFD:      r={stats.pearsonr(eaji_dt_h[ok_s], hfd_kj[ok_s])[0]:+.3f}{star(stats.pearsonr(eaji_dt_h[ok_s], hfd_kj[ok_s])[1])}
  Two-stage (SST→EAJI→HFD): r={r_med_kj:+.3f}{star(p_med_kj)}, LOO={r_loo_med_kj:+.3f}

  Tercile quantification:
    Warm Phil Sea → K+J HFD = {tc_ps_kj["hi_mean"]:.1f}% ({tc_ps_kj["hi_anom"]:+.1f}% anomaly)
    Cool Phil Sea → K+J HFD = {tc_ps_kj["lo_mean"]:.1f}% ({tc_ps_kj["lo_anom"]:+.1f}% anomaly)
    Warm Phil Sea → Korea    = {tc_ps_k["hi_mean"]:.1f}% ({tc_ps_k["hi_anom"]:+.1f}% anomaly)
    Warm Phil Sea → Japan    = {tc_ps_j["hi_mean"]:.1f}% ({tc_ps_j["hi_anom"]:+.1f}% anomaly)
""")
print('Done.')
