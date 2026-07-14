"""
Mediated predictability re-analysis using hfd_onsets_per_grid (annual event frequency)
"""
import os
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

BASE    = '/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought'
GPH_DIR = '/data1/ERA5/pressure_level/monthly_1.0/geopotential/dataset'
UWD_DIR = '/data1/ERA5/pressure_level/monthly_1.0/u_component_of_wind/dataset'
SST_DIR = '/data1/ERA5/single_level/monthly_1.0/sea_surface_temperature'

YEARS = np.arange(1979, 2024)

def detrend_1d(yr, v):
    sl, ic = np.polyfit(yr, v, 1)
    return v - (sl * yr + ic)

def lwm_1d(d2, la, lo, la_s, la_n, lo_w, lo_e):
    lm = (la >= la_s) & (la <= la_n)
    om = (lo >= lo_w) & (lo <= lo_e)
    sub = d2[lm, :][:, om].astype(float)
    w   = np.cos(np.deg2rad(la[lm]))
    wt  = np.broadcast_to(w[:, None], sub.shape).copy()
    wt[np.isnan(sub)] = 0.0
    tw  = wt.sum()
    return np.nansum(sub * wt) / tw if tw > 0 else np.nan

def loyo(x, y):
    n    = len(x)
    pred = np.full(n, np.nan)
    for i in range(n):
        m = np.ones(n, bool); m[i] = False
        sl2, ic = np.polyfit(x[m], y[m], 1)
        pred[i] = sl2 * x[i] + ic
    ok = np.isfinite(pred) & np.isfinite(y)
    if ok.sum() < 3:
        return np.nan, np.nan
    return stats.pearsonr(pred[ok], y[ok])

def tercile(pred, tgt):
    t33, t66 = np.percentile(pred, [33.3, 66.7])
    hi = pred >= t66
    lo = pred <= t33
    return {
        'hi': tgt[hi].mean(), 'lo': tgt[lo].mean(), 'all': tgt.mean(),
        'hi_a': tgt[hi].mean() - tgt.mean(),
        'lo_a': tgt[lo].mean() - tgt.mean(),
        'n_hi': hi.sum(), 'n_lo': lo.sum(),
    }

def star(p):
    return '***' if p < .001 else '**' if p < .01 else '*' if p < .05 else 'n.s.'

# ── 1. Load HFD annual event frequency (hfd_onsets_per_grid) ─────────────────
print('Loading annual HFD event metrics …')
df_hfd = pd.read_csv(
    f'{BASE}/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/'
    'annual_HFD_event_metrics.csv')

HFD = {
    'SE China': df_hfd[df_hfd.region == 'SE China'].set_index('year')['hfd_onsets_per_grid'],
    'Korea':    df_hfd[df_hfd.region == 'Korea'].set_index('year')['hfd_onsets_per_grid'],
    'Japan':    df_hfd[df_hfd.region == 'Japan'].set_index('year')['hfd_onsets_per_grid'],
}

# Overlap: YEARS and HFD index
yrs_ov = np.array([y for y in YEARS if y in HFD['SE China'].index and y <= 2023])
print(f'  Overlap: {yrs_ov[0]}-{yrs_ov[-1]}, N={len(yrs_ov)}')

# ── 2. Load GPH500(AMJ), GPH200(JA), GPH500(JA), U200(JA) ───────────────────
print('Loading ERA5 monthly fields …')
gph500_AMJ, gph200_JA, gph500_JA, u200_JA = [], [], [], []
lat_g = lon_g = None

for yr in YEARS:
    sl_amj = []
    for mo in [4, 5, 6]:
        ds = xr.open_dataset(f'{GPH_DIR}/ERA5m_{yr}{mo:02d}.nc')
        z  = ds['z'].squeeze()
        if lat_g is None:
            lat_g = z.latitude.values
            lon_g = z.longitude.values
        lv = 'level' if 'level' in z.dims else 'pressure_level'
        sl_amj.append(z.sel({lv: 500}).values / 9.80665)
        ds.close()
    gph500_AMJ.append(np.mean(sl_amj, axis=0))

    sl_u, sl_z2, sl_z5 = [], [], []
    for mo in [7, 8]:
        dsu = xr.open_dataset(f'{UWD_DIR}/ERA5m_{yr}{mo:02d}.nc')
        dsg = xr.open_dataset(f'{GPH_DIR}/ERA5m_{yr}{mo:02d}.nc')
        u   = dsu['u'].squeeze()
        z   = dsg['z'].squeeze()
        lv  = 'level' if 'level' in u.dims else 'pressure_level'
        sl_u.append(u.sel({lv: 200}).values)
        sl_z2.append(z.sel({lv: 200}).values / 9.80665)
        sl_z5.append(z.sel({lv: 500}).values / 9.80665)
        dsu.close(); dsg.close()
    u200_JA.append(np.mean(sl_u, axis=0))
    gph200_JA.append(np.mean(sl_z2, axis=0))
    gph500_JA.append(np.mean(sl_z5, axis=0))

gph500_AMJ = np.array(gph500_AMJ)
u200_JA    = np.array(u200_JA)
gph200_JA  = np.array(gph200_JA)
gph500_JA  = np.array(gph500_JA)

# ── 3. Compute ZE ─────────────────────────────────────────────────────────────
print('Computing ZE …')
lat_m    = (lat_g >= 25) & (lat_g <= 35)
lon_e100 = lon_g >= 100
w_ze     = np.cos(np.deg2rad(lat_g[lat_m]))
ze_raw   = np.full(len(YEARS), np.nan)
for i in range(len(YEARS)):
    sah_e, wnp_w = [], []
    for li, li_idx in enumerate(np.where(lat_m)[0]):
        row  = gph200_JA[i, li_idx, :]
        v    = np.where(row >= 12480)[0]
        sah_e.append((lon_g[v[-1]] if len(v) else lon_g[0], w_ze[li]))
        row2 = gph500_JA[i, li_idx, :].copy(); row2[~lon_e100] = 0
        v2   = np.where(row2 >= 5880)[0]
        wnp_w.append((lon_g[v2[0]] if len(v2) else lon_g[-1], w_ze[li]))
    ze_raw[i] = (np.average([a for a, _ in sah_e], weights=[b for _, b in sah_e]) -
                 np.average([a for a, _ in wnp_w], weights=[b for _, b in wnp_w]))
ze_dt = detrend_1d(YEARS, ze_raw)

# ── 4. Compute EAJI ──────────────────────────────────────────────────────────
print('Computing EAJI …')
lat_n_e = (lat_g >= 40) & (lat_g <= 50)
lat_s_e = (lat_g >= 30) & (lat_g <= 40)
lon_jet = (lon_g >= 120) & (lon_g <= 150)
wn_e    = np.cos(np.deg2rad(lat_g[lat_n_e]))
ws_e    = np.cos(np.deg2rad(lat_g[lat_s_e]))
eaji_raw = np.array([
    np.average(u200_JA[i][lat_n_e, :][:, lon_jet].mean(axis=1), weights=wn_e) -
    np.average(u200_JA[i][lat_s_e, :][:, lon_jet].mean(axis=1), weights=ws_e)
    for i in range(len(YEARS))])
eaji_dt = detrend_1d(YEARS, eaji_raw)

# ── 5. TP AMJ predictor ───────────────────────────────────────────────────────
tp_raw = np.array([lwm_1d(gph500_AMJ[i], lat_g, lon_g, 28, 38, 90, 105)
                   for i in range(len(YEARS))])
tp_dt  = detrend_1d(YEARS, tp_raw)

# ── 6. Phil SST MAM predictor ────────────────────────────────────────────────
print('Loading Phil Sea SST (MAM) …')
phil_raw = []
for yr in YEARS:
    sl = []
    for mo in [3, 4, 5]:
        try:
            ds  = xr.open_dataset(f'{SST_DIR}/ERA5m_{yr}{mo:02d}.nc')
            sst = ds['sst'].squeeze()
            sl.append(lwm_1d(sst.values, sst.latitude.values,
                             sst.longitude.values, 5, 20, 120, 150))
            ds.close()
        except Exception:
            sl.append(np.nan)
    phil_raw.append(np.nanmean(sl))
phil_raw = np.array(phil_raw)
phil_dt  = detrend_1d(YEARS, phil_raw)

# ── 7. Subset to overlap years ────────────────────────────────────────────────
idx      = np.array([np.where(YEARS == y)[0][0] for y in yrs_ov])
ze_o     = ze_dt[idx]
eaji_o   = eaji_dt[idx]
tp_o     = tp_dt[idx]
phil_o   = phil_dt[idx]
ze_raw_o = ze_raw[idx]

hfd_sec_raw = np.array([HFD['SE China'][y] for y in yrs_ov])
hfd_kor_raw = np.array([HFD['Korea'][y]    for y in yrs_ov])
hfd_jap_raw = np.array([HFD['Japan'][y]    for y in yrs_ov])
hfd_sec = detrend_1d(yrs_ov, hfd_sec_raw)
hfd_kor = detrend_1d(yrs_ov, hfd_kor_raw)
hfd_jap = detrend_1d(yrs_ov, hfd_jap_raw)

# ── 8. Results ────────────────────────────────────────────────────────────────
print('\n' + '='*65)
print('STAGE 1: Spring Predictors -> Summer Circulation Indices')
print('='*65)
r1_tp_ze,   p1_tp_ze   = stats.pearsonr(tp_o,   ze_o)
r1_ps_eaji, p1_ps_eaji = stats.pearsonr(phil_o, eaji_o)
sl_tp_ze   = np.polyfit(tp_o,   ze_o,   1)[0]
sl_ps_eaji = np.polyfit(phil_o, eaji_o, 1)[0]
print(f'  TP AMJ GPH500  -> ZE(JA):   r={r1_tp_ze:+.3f}{star(p1_tp_ze)}')
print(f'    per 1sigma TP ({tp_o.std():.1f}m) -> ZE {sl_tp_ze*tp_o.std():+.2f} deg.lon')
print(f'  Phil SST MAM   -> EAJI(JA): r={r1_ps_eaji:+.3f}{star(p1_ps_eaji)}')
print(f'    per 1sigma Phil ({phil_o.std():.3f}K) -> EAJI {sl_ps_eaji*phil_o.std():+.2f} m/s')

print('\n' + '='*65)
print('STAGE 2: Circulation -> HFD (hfd_onsets_per_grid)')
print('='*65)
for lab, hfd in [('SE China', hfd_sec), ('Korea', hfd_kor), ('Japan', hfd_jap)]:
    r_ze,  p_ze  = stats.pearsonr(ze_o,   hfd)
    r_ea,  p_ea  = stats.pearsonr(eaji_o, hfd)
    sl_ze  = np.polyfit(ze_o,   hfd, 1)[0]
    sl_ea  = np.polyfit(eaji_o, hfd, 1)[0]
    r_loo_ze,  _ = loyo(ze_o,   hfd)
    r_loo_ea,  _ = loyo(eaji_o, hfd)
    print(f'  {lab:<12}:')
    print(f'    ZE  -> HFD:  r={r_ze:+.3f}{star(p_ze):5s}  LOYO={r_loo_ze:+.3f}  '
          f'slope={sl_ze:.4f} events/grid per deg.lon')
    print(f'    EAJI-> HFD:  r={r_ea:+.3f}{star(p_ea):5s}  LOYO={r_loo_ea:+.3f}  '
          f'slope={sl_ea:.4f} events/grid per m/s')

print('\n' + '='*65)
print('TERCILE COMPOSITES (raw hfd_onsets_per_grid)')
print('='*65)
clim_sec = hfd_sec_raw.mean()
clim_kor = hfd_kor_raw.mean()
clim_jap = hfd_jap_raw.mean()

# TP AMJ -> SE China HFD
tc = tercile(tp_o, hfd_sec_raw)
print(f'\n[TP AMJ -> SE China HFD]  climatology={clim_sec:.3f} events/grid')
print(f'  High TP (top tercile,  N={tc["n_hi"]}): HFD={tc["hi"]:.3f}  (anom={tc["hi_a"]:+.3f},  {tc["hi_a"]/clim_sec*100:+.0f}%)')
print(f'  Low  TP (bot tercile,  N={tc["n_lo"]}): HFD={tc["lo"]:.3f}  (anom={tc["lo_a"]:+.3f},  {tc["lo_a"]/clim_sec*100:+.0f}%)')

# ZE -> SE China HFD (direct)
tc_ze = tercile(ze_o, hfd_sec_raw)
print(f'\n[ZE(JA) -> SE China HFD]  (for reference)')
print(f'  High ZE (top tercile):  HFD={tc_ze["hi"]:.3f}  (anom={tc_ze["hi_a"]:+.3f},  {tc_ze["hi_a"]/clim_sec*100:+.0f}%)')
print(f'  Low  ZE (bot tercile):  HFD={tc_ze["lo"]:.3f}  (anom={tc_ze["lo_a"]:+.3f},  {tc_ze["lo_a"]/clim_sec*100:+.0f}%)')

# Phil SST -> Korea/Japan
tc_pk = tercile(phil_o, hfd_kor_raw)
tc_pj = tercile(phil_o, hfd_jap_raw)
print(f'\n[Phil SST MAM -> Korea HFD]  climatology={clim_kor:.3f} events/grid')
print(f'  Warm Phil Sea (top tercile, N={tc_pk["n_hi"]}): HFD={tc_pk["hi"]:.3f}  (anom={tc_pk["hi_a"]:+.3f},  {tc_pk["hi_a"]/clim_kor*100:+.0f}%)')
print(f'  Cool Phil Sea (bot tercile, N={tc_pk["n_lo"]}): HFD={tc_pk["lo"]:.3f}  (anom={tc_pk["lo_a"]:+.3f},  {tc_pk["lo_a"]/clim_kor*100:+.0f}%)')
print(f'\n[Phil SST MAM -> Japan HFD]  climatology={clim_jap:.3f} events/grid')
print(f'  Warm Phil Sea (top tercile, N={tc_pj["n_hi"]}): HFD={tc_pj["hi"]:.3f}  (anom={tc_pj["hi_a"]:+.3f},  {tc_pj["hi_a"]/clim_jap*100:+.0f}%)')
print(f'  Cool Phil Sea (bot tercile, N={tc_pj["n_lo"]}): HFD={tc_pj["lo"]:.3f}  (anom={tc_pj["lo_a"]:+.3f},  {tc_pj["lo_a"]/clim_jap*100:+.0f}%)')

# EAJI -> Korea/Japan
tc_ek = tercile(eaji_o, hfd_kor_raw)
tc_ej = tercile(eaji_o, hfd_jap_raw)
print(f'\n[EAJI(JA) -> Korea/Japan HFD]  (direct, for reference)')
print(f'  High EAJI -> Korea: HFD={tc_ek["hi"]:.3f}  (anom={tc_ek["hi_a"]:+.3f},  {tc_ek["hi_a"]/clim_kor*100:+.0f}%)')
print(f'  Low  EAJI -> Korea: HFD={tc_ek["lo"]:.3f}  (anom={tc_ek["lo_a"]:+.3f},  {tc_ek["lo_a"]/clim_kor*100:+.0f}%)')
print(f'  High EAJI -> Japan: HFD={tc_ej["hi"]:.3f}  (anom={tc_ej["hi_a"]:+.3f},  {tc_ej["hi_a"]/clim_jap*100:+.0f}%)')
print(f'  Low  EAJI -> Japan: HFD={tc_ej["lo"]:.3f}  (anom={tc_ej["lo_a"]:+.3f},  {tc_ej["lo_a"]/clim_jap*100:+.0f}%)')

print('\nDone.')
