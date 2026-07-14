"""Full chain LOYO: Spring predictor -> Circulation -> HFD"""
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

def detrend(yr, v):
    sl, ic = np.polyfit(yr, v, 1)
    return v - (sl * yr + ic)

def lwm(d2, la, lo, a, b, c, d):
    lm = (la >= a) & (la <= b)
    om = (lo >= c) & (lo <= d)
    sub = d2[lm, :][:, om].astype(float)
    w   = np.cos(np.deg2rad(la[lm]))
    wt  = np.broadcast_to(w[:, None], sub.shape).copy()
    wt[np.isnan(sub)] = 0.0
    tw  = wt.sum()
    return np.nansum(sub * wt) / tw if tw > 0 else np.nan

def star(p):
    return '***' if p < .001 else '**' if p < .01 else '*' if p < .05 else 'n.s.'

def loyo_1stage(x, y):
    n    = len(x)
    pred = np.full(n, np.nan)
    for i in range(n):
        m       = np.ones(n, bool); m[i] = False
        sl, ic  = np.polyfit(x[m], y[m], 1)
        pred[i] = sl * x[i] + ic
    ok = np.isfinite(pred) & np.isfinite(y)
    return stats.pearsonr(pred[ok], y[ok])

def loyo_chain(x, z, hfd):
    """
    Full chain LOYO: for each held-out year i,
      Step 1: train x[m]->z[m], predict z_hat[i]
      Step 2: train z[m]->hfd[m], predict hfd_hat[i] from z_hat[i]
    """
    n    = len(x)
    pred = np.full(n, np.nan)
    for i in range(n):
        m        = np.ones(n, bool); m[i] = False
        sl1, ic1 = np.polyfit(x[m], z[m], 1)
        z_hat_i  = sl1 * x[i] + ic1
        sl2, ic2 = np.polyfit(z[m], hfd[m], 1)
        pred[i]  = sl2 * z_hat_i + ic2
    ok = np.isfinite(pred) & np.isfinite(hfd)
    return stats.pearsonr(pred[ok], hfd[ok])

# ── Load data ─────────────────────────────────────────────────────────────────
print('Loading data...')
gph500_AMJ, gph200_JA, gph500_JA, u200_JA = [], [], [], []
lat_g = lon_g = None

for yr in YEARS:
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

    sl_u, sl_z2, sl_z5 = [], [], []
    for mo in [7, 8]:
        dsu = xr.open_dataset(f'{UWD_DIR}/ERA5m_{yr}{mo:02d}.nc')
        dsg = xr.open_dataset(f'{GPH_DIR}/ERA5m_{yr}{mo:02d}.nc')
        u   = dsu['u'].squeeze(); z = dsg['z'].squeeze()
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

# Phil SST
print('Loading Phil SST...')
phil_raw = []
for yr in YEARS:
    sl = []
    for mo in [3, 4, 5]:
        try:
            ds  = xr.open_dataset(f'{SST_DIR}/ERA5m_{yr}{mo:02d}.nc')
            sst = ds['sst'].squeeze()
            sl.append(lwm(sst.values, sst.latitude.values, sst.longitude.values, 5, 20, 120, 150))
            ds.close()
        except Exception:
            sl.append(np.nan)
    phil_raw.append(np.nanmean(sl))
phil_raw = np.array(phil_raw)

# ZE
lat_m = (lat_g >= 25) & (lat_g <= 35)
lon_e100 = lon_g >= 100
w_ze  = np.cos(np.deg2rad(lat_g[lat_m]))
ze_raw = np.full(len(YEARS), np.nan)
for i in range(len(YEARS)):
    sah_e, wnp_w = [], []
    for li, li_idx in enumerate(np.where(lat_m)[0]):
        row = gph200_JA[i, li_idx, :]
        v   = np.where(row >= 12480)[0]
        sah_e.append((lon_g[v[-1]] if len(v) else lon_g[0], w_ze[li]))
        row2 = gph500_JA[i, li_idx, :].copy(); row2[~lon_e100] = 0
        v2   = np.where(row2 >= 5880)[0]
        wnp_w.append((lon_g[v2[0]] if len(v2) else lon_g[-1], w_ze[li]))
    ze_raw[i] = (np.average([a for a, _ in sah_e], weights=[b for _, b in sah_e]) -
                 np.average([a for a, _ in wnp_w], weights=[b for _, b in wnp_w]))
ze_dt = detrend(YEARS, ze_raw)

# Jet Lat
lat_jb = (lat_g >= 30) & (lat_g <= 65)
lon_jb = (lon_g >= 120) & (lon_g <= 150)
lv_jb  = lat_g[lat_jb]
jl_raw = np.full(len(YEARS), np.nan)
for i in range(len(YEARS)):
    u_b  = u200_JA[i][lat_jb, :][:, lon_jb].mean(axis=1)
    im   = np.argmax(u_b)
    if 0 < im < len(lv_jb) - 1:
        y0, y1, y2 = u_b[im-1], u_b[im], u_b[im+1]
        denom = 2 * (2*y1 - y0 - y2)
        jl_raw[i] = lv_jb[im] + (y0 - y2) / denom * (lv_jb[1] - lv_jb[0]) if denom != 0 else lv_jb[im]
    else:
        jl_raw[i] = lv_jb[im]
jl_dt = detrend(YEARS, jl_raw)

# TP AMJ
tp_raw = np.array([lwm(gph500_AMJ[i], lat_g, lon_g, 28, 38, 90, 105) for i in range(len(YEARS))])
tp_dt  = detrend(YEARS, tp_raw)
phil_dt = detrend(YEARS, phil_raw)

# HFD
df_hfd = pd.read_csv(
    f'{BASE}/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/annual_HFD_event_metrics.csv')
HFD_SEC = df_hfd[df_hfd.region == 'SE China'].set_index('year')['hfd_onsets_per_grid']
HFD_KOR = df_hfd[df_hfd.region == 'Korea'].set_index('year')['hfd_onsets_per_grid']
HFD_JAP = df_hfd[df_hfd.region == 'Japan'].set_index('year')['hfd_onsets_per_grid']

yrs_ov = np.array([y for y in YEARS if y in HFD_SEC.index and y <= 2023])
idx    = np.array([np.where(YEARS == y)[0][0] for y in yrs_ov])

ze_o   = ze_dt[idx]; jl_o   = jl_dt[idx]
tp_o   = tp_dt[idx]; phil_o = phil_dt[idx]

hfd_sec_raw = np.array([HFD_SEC[y] for y in yrs_ov])
hfd_kor_raw = np.array([HFD_KOR[y] for y in yrs_ov])
hfd_jap_raw = np.array([HFD_JAP[y] for y in yrs_ov])
hfd_kj_raw  = (hfd_kor_raw + hfd_jap_raw) / 2

hfd_sec = detrend(yrs_ov, hfd_sec_raw)
hfd_kor = detrend(yrs_ov, hfd_kor_raw)
hfd_jap = detrend(yrs_ov, hfd_jap_raw)
hfd_kj  = detrend(yrs_ov, hfd_kj_raw)

# ── Full chain analysis ────────────────────────────────────────────────────────
print('\n' + '='*65)
print('PREDICTABILITY BREAKDOWN')
print('='*65)

r1, p1 = stats.pearsonr(tp_o, ze_o)
r2, p2 = stats.pearsonr(phil_o, jl_o)
r3, p3 = stats.pearsonr(ze_o, hfd_sec)
r4, p4 = stats.pearsonr(jl_o, hfd_kj)
r4k,p4k = stats.pearsonr(jl_o, hfd_kor)
r4j,p4j = stats.pearsonr(jl_o, hfd_jap)
r_tp_direct, p_tp_direct = stats.pearsonr(tp_o, hfd_sec)
r_ps_direct, p_ps_direct = stats.pearsonr(phil_o, hfd_kj)

print(f'\n[A] Stage 1 — Spring predictor → Circulation (3-month lead):')
print(f'  TP AMJ GPH500  → ZE(JA):      r = {r1:+.3f}{star(p1):5s}  R² = {r1**2*100:.0f}%')
print(f'  Phil SST MAM   → JetLat(JA):  r = {r2:+.3f}{star(p2):5s}  R² = {r2**2*100:.0f}%')

print(f'\n[B] Stage 2 — Circulation → HFD (concurrent JA):')
print(f'  ZE(JA)     → SE China HFD:    r = {r3:+.3f}{star(p3):5s}  R² = {r3**2*100:.0f}%')
print(f'  JetLat(JA) → Korea+Japan HFD: r = {r4:+.3f}{star(p4):5s}  R² = {r4**2*100:.0f}%')
print(f'  JetLat(JA) → Korea HFD:       r = {r4k:+.3f}{star(p4k)}')
print(f'  JetLat(JA) → Japan HFD:       r = {r4j:+.3f}{star(p4j)}')

print(f'\n[C] LOYO Skill (Stage 2 only — best-case, using actual circulation):')
loo_ze,  _ = loyo_1stage(ze_o,   hfd_sec)
loo_jl,  _ = loyo_1stage(jl_o,   hfd_kj)
loo_jlk, _ = loyo_1stage(jl_o,   hfd_kor)
loo_jlj, _ = loyo_1stage(jl_o,   hfd_jap)
print(f'  ZE     → SE China LOYO:       {loo_ze:+.3f}')
print(f'  JetLat → K+J LOYO:            {loo_jl:+.3f}')
print(f'  JetLat → Korea LOYO:          {loo_jlk:+.3f}')
print(f'  JetLat → Japan LOYO:          {loo_jlj:+.3f}')

print(f'\n[D] FULL CHAIN LOYO (spring pred → circ-estimate → HFD):')
chain_sec = loyo_chain(tp_o,   ze_o, hfd_sec)
chain_kj  = loyo_chain(phil_o, jl_o, hfd_kj)
chain_kor = loyo_chain(phil_o, jl_o, hfd_kor)
chain_jap = loyo_chain(phil_o, jl_o, hfd_jap)
print(f'  TP AMJ→ZE→SE China HFD:       r = {chain_sec[0]:+.3f}{star(chain_sec[1]):5s}  (true 3-month skill)')
print(f'  Phil SST→JL→Korea+Japan HFD:  r = {chain_kj[0]:+.3f}{star(chain_kj[1]):5s}  (true 3-month skill)')
print(f'  Phil SST→JL→Korea HFD:        r = {chain_kor[0]:+.3f}{star(chain_kor[1])}')
print(f'  Phil SST→JL→Japan HFD:        r = {chain_jap[0]:+.3f}{star(chain_jap[1])}')

print(f'\n[E] Direct spring → HFD (no intermediary):')
print(f'  TP AMJ → SE China HFD (direct):      r = {r_tp_direct:+.3f}{star(p_tp_direct)}')
print(f'  Phil SST → Korea+Japan HFD (direct): r = {r_ps_direct:+.3f}{star(p_ps_direct)}')

print(f'\n[F] Variance decomposition:')
print(f'  SE China HFD: ZE explains {r3**2*100:.0f}% | '
      f'TP via ZE explains {r1**2 * r3**2 * 100:.0f}% (theoretical)')
print(f'  K+J HFD:      JL explains {r4**2*100:.0f}% | '
      f'PhilSST via JL explains {r2**2 * r4**2 * 100:.0f}% (theoretical)')

print('\n' + '='*65)
print('SUMMARY TABLE')
print('='*65)
print(f'{"Metric":<45} {"Pathway 1":<15} {"Pathway 2":<15}')
print(f'{"":45} {"(TP→ZE→SEC)":<15} {"(Phil→JL→KJ)":<15}')
print('-'*75)
print(f'{"Stage 1: Spring → Circulation (r, 3-mo lead)":<45} {r1:+.3f}{star(p1):<10} {r2:+.3f}{star(p2)}')
print(f'{"Stage 2: Circulation → HFD (r, concurrent)":<45} {r3:+.3f}{star(p3):<10} {r4:+.3f}{star(p4)}')
print(f'{"Stage 2 LOYO (best-case forecast skill)":<45} {loo_ze:+.3f}{"":10} {loo_jl:+.3f}')
print(f'{"Full chain LOYO (true 3-month skill)":<45} {chain_sec[0]:+.3f}{star(chain_sec[1]):<10} {chain_kj[0]:+.3f}{star(chain_kj[1])}')
print(f'{"Direct spring → HFD (no intermediary)":<45} {r_tp_direct:+.3f}{star(p_tp_direct):<10} {r_ps_direct:+.3f}{star(p_ps_direct)}')
print(f'{"Variance in HFD explained by spring pred.":<45} {"~"+str(round(r1**2*r3**2*100))+"% (theory)":<15} {"~"+str(round(r2**2*r4**2*100))+"% (theory)"}')
print('\nDone.')
