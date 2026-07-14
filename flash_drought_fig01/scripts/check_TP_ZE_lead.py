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

YEARS = np.arange(1979, 2024)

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

def star(p):
    return '***' if p < .001 else '**' if p < .01 else '*' if p < .05 else 'n.s.'

# ── Load JA GPH200/500 for ZE ──────────────────────────────────────────────
print('Loading JA GPH 200/500 …')
gph200_JA, gph500_JA = [], []
lat_g = lon_g = None

for yr in YEARS:
    s200, s500 = [], []
    for mo in [7, 8]:
        ds = xr.open_dataset(f'{GPH_DIR}/ERA5m_{yr}{mo:02d}.nc')
        z  = ds['z'].squeeze()
        if lat_g is None:
            lat_g = z.latitude.values; lon_g = z.longitude.values
        lv = 'level' if 'level' in z.dims else 'pressure_level'
        s200.append(z.sel({lv: 200}).values / 9.80665)
        s500.append(z.sel({lv: 500}).values / 9.80665)
        ds.close()
    gph200_JA.append(np.mean(s200, axis=0))
    gph500_JA.append(np.mean(s500, axis=0))

gph200_JA = np.array(gph200_JA)
gph500_JA = np.array(gph500_JA)

# ── ZE ─────────────────────────────────────────────────────────────────────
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

ze_raw = compute_ze(gph200_JA, gph500_JA, lat_g, lon_g)
ze_dt  = detrend_1d(YEARS, ze_raw)

# ── Load seasonal GPH500 for TP east T500 proxy (90-105E, 28-38N) ──────────
# GPH500 over TP as proxy for T500 (TP surface ~500 hPa)
# TP east domain: 90-105E, 28-38N (adjust as needed)
TP_LAT_S, TP_LAT_N = 28, 38
TP_LON_W, TP_LON_E = 90, 105

season_windows = {
    'DJF': [12, 1, 2],
    'MAM': [3, 4, 5],
    'AMJ': [4, 5, 6],
    'MJ' : [5, 6],
    'MJJ': [5, 6, 7],
    'JJA': [6, 7, 8],
    'JA' : [7, 8],
}

print('Loading seasonal GPH500 for TP east …')
tp_season = {s: [] for s in season_windows}

for yr in YEARS:
    for sname, months in season_windows.items():
        slices = []
        for mo in months:
            # DJF: Dec is from previous year
            actual_yr = yr - 1 if (sname == 'DJF' and mo == 12) else yr
            f = f'{GPH_DIR}/ERA5m_{actual_yr}{mo:02d}.nc'
            ds = xr.open_dataset(f)
            z  = ds['z'].squeeze()
            lv = 'level' if 'level' in z.dims else 'pressure_level'
            slices.append(z.sel({lv: 500}).values / 9.80665)
            ds.close()
        tp_field = np.mean(slices, axis=0)
        tp_season[sname].append(
            lwm_box(tp_field[np.newaxis], lat_g, lon_g,
                    TP_LAT_S, TP_LAT_N, TP_LON_W, TP_LON_E)[0]
        )

# ── Correlations ──────────────────────────────────────────────────────────
print('\n=== TP east GPH500 → ZE(JA) lead correlation ===')
print(f'TP domain: {TP_LON_W}-{TP_LON_E}E, {TP_LAT_S}-{TP_LAT_N}N')
print(f'{"Season":<8} {"r(raw)":>8} {"r(dt)":>8} {"p(dt)":>10}')
print('-' * 40)
for sname in ['DJF', 'MAM', 'AMJ', 'MJ', 'MJJ', 'JJA', 'JA']:
    tp = np.array(tp_season[sname])
    tp_dt = detrend_1d(YEARS, tp)
    r_raw, p_raw = stats.pearsonr(tp, ze_raw)
    r_dt,  p_dt  = stats.pearsonr(tp_dt, ze_dt)
    print(f'{sname:<8} {r_raw:>+8.3f} {r_dt:>+8.3f} {p_dt:>10.4f}  {star(p_dt)}')
