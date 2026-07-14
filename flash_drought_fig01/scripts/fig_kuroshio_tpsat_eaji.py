import os
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'

import numpy as np
import xarray as xr
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ============================================================
# Paths
# ============================================================
BASE    = '/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought'
FIGDIR  = (f'{BASE}/004.Teleconnection/figure01/EastAsia/'
           'true_vertical_overlap/FINAL_QUALITY')
U_DIR   = ('/data1/ERA5/pressure_level/monthly_1.0/000.priors/v2/'
           '000.u_component_of_wind.priors')
SST_DIR = '/data1/ERA5/single_level/monthly_1.0/sea_surface_temperature'
T2M_GRIB= '/data1/ERA5/single_level/monthly_1.0/2m_temperature/ERA5m_194001-202602.grib'
LSM_DIR = '/data1/ERA5/single_level/monthly_1.0/land_sea_mask'

YEARS = np.arange(1982, 2025)
N = len(YEARS)

SEASONS = {
    'FM' : [2, 3],
    'MAM': [3, 4, 5],
    'AMJ': [4, 5, 6],
    'MJ' : [5, 6],
    'J'  : [6],
    'JJ' : [6, 7],
}

# ============================================================
# Helper functions
# ============================================================
def detrend_1d(years, arr):
    mask = np.isfinite(arr)
    if mask.sum() < 3:
        return arr * np.nan
    slope, intercept, *_ = stats.linregress(years[mask], arr[mask])
    trend = slope * years + intercept
    dt = arr.copy().astype(float)
    dt[mask] = arr[mask] - trend[mask]
    return dt

def lat_weighted_mean(data2d, lat1d):
    """data2d shape: (lat, lon), lat1d shape: (lat,). Returns scalar."""
    w = np.cos(np.deg2rad(lat1d))[:, None] * np.ones(data2d.shape[1])
    valid = np.isfinite(data2d)
    dw = np.where(valid, w, 0.0)
    total_w = dw.sum()
    if total_w == 0:
        return np.nan
    return (np.where(valid, data2d * w, 0.0)).sum() / total_w

def pearsonr_safe(x, y):
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 5:
        return np.nan, np.nan
    return stats.pearsonr(x[mask], y[mask])

# ============================================================
# 1. EAJI (JA, detrended)
# ============================================================
print('Computing EAJI (JA)...', flush=True)
eaji_raw = np.full(N, np.nan)
for ki, y in enumerate(YEARS):
    vals = []
    for mo in [7, 8]:
        fp = f'{U_DIR}/ERA5m_{y}{mo:02d}.nc'
        if not os.path.exists(fp):
            continue
        ds   = xr.open_dataset(fp)
        u200 = ds['u'].sel(level=200).squeeze().load()
        lat  = u200.latitude.values
        lon  = u200.longitude.values
        elon = (lon >= 120) & (lon <= 150)
        nb   = (lat >= 40) & (lat <= 50)
        sb   = (lat >= 30) & (lat <= 40)
        wn   = np.cos(np.deg2rad(lat[nb]))
        ws   = np.cos(np.deg2rad(lat[sb]))
        vals.append(
            np.average(u200.values[nb][:, elon].mean(axis=1), weights=wn) -
            np.average(u200.values[sb][:, elon].mean(axis=1), weights=ws))
        ds.close()
    if vals:
        eaji_raw[ki] = np.mean(vals)
    if ki % 10 == 0:
        print(f'  EAJI {y}...', flush=True)

eaji_dt = detrend_1d(YEARS.astype(float), eaji_raw)
print(f'  EAJI valid: {np.sum(np.isfinite(eaji_raw))}/{N}', flush=True)

# ============================================================
# 2. Land-sea mask (for TP masking)
# ============================================================
print('Loading land-sea mask...', flush=True)
ds_lsm  = xr.open_dataset(f'{LSM_DIR}/ERA5m_198201.nc')
lsm_var = [v for v in ds_lsm.data_vars][0]
lsm2d   = ds_lsm[lsm_var].squeeze().values   # (lat, lon)
lsm_lat = ds_lsm['latitude'].values
lsm_lon = ds_lsm['longitude'].values
ds_lsm.close()

# ============================================================
# 3. Load T2m grib → extract TP SAT per (year, month)
# ============================================================
all_months = sorted(set(mo for mos in SEASONS.values() for mo in mos))
print(f'Loading T2m grib (months needed: {all_months})...', flush=True)

ds_t2m  = xr.open_dataset(T2M_GRIB, engine='cfgrib')
t2m_lat = ds_t2m['latitude'].values
t2m_lon = ds_t2m['longitude'].values
t2m_time= ds_t2m['time'].values

# TP region (27-40N, 70-105E) + land mask
tp_lat_idx = np.where((t2m_lat >= 27) & (t2m_lat <= 40))[0]
tp_lon_idx = np.where((t2m_lon >= 70)  & (t2m_lon <= 105))[0]
lsm_tp     = lsm2d[np.ix_(tp_lat_idx, tp_lon_idx)]
tp_land    = lsm_tp > 0.5

t2m_monthly = {}   # (year, month) -> scalar
for i, t in enumerate(t2m_time):
    yr = int(str(t)[:4])
    mo = int(str(t)[5:7])
    if yr < 1982 or yr > 2024 or mo not in all_months:
        continue
    slab    = ds_t2m['t2m'].isel(time=i).values
    slab_tp = slab[np.ix_(tp_lat_idx, tp_lon_idx)]
    slab_tp = np.where(tp_land, slab_tp, np.nan)
    t2m_monthly[(yr, mo)] = lat_weighted_mean(slab_tp, t2m_lat[tp_lat_idx])

ds_t2m.close()
print(f'  TP SAT entries: {len(t2m_monthly)}', flush=True)

# ============================================================
# 4. Load SST → Kuroshio gradient per (year, month)
# ============================================================
print('Loading SST (Kuroshio region)...', flush=True)
ds0      = xr.open_dataset(f'{SST_DIR}/ERA5m_198201.nc')
sst_lat  = ds0['latitude'].values
sst_lon  = ds0['longitude'].values
ds0.close()

kuro_lat_n = np.where((sst_lat >= 30) & (sst_lat <= 40))[0]
kuro_lat_s = np.where((sst_lat >= 20) & (sst_lat <= 30))[0]
kuro_lon_i = np.where((sst_lon >= 140) & (sst_lon <= 180))[0]

sst_kuro_monthly = {}   # (year, month) -> (north_mean, south_mean)
for y in YEARS:
    for mo in all_months:
        fp = f'{SST_DIR}/ERA5m_{y}{mo:02d}.nc'
        if not os.path.exists(fp):
            continue
        ds  = xr.open_dataset(fp)
        sst = ds['sst'].squeeze().values
        ds.close()
        sn  = sst[np.ix_(kuro_lat_n, kuro_lon_i)]
        ss  = sst[np.ix_(kuro_lat_s, kuro_lon_i)]
        sst_kuro_monthly[(y, mo)] = (
            lat_weighted_mean(sn, sst_lat[kuro_lat_n]),
            lat_weighted_mean(ss, sst_lat[kuro_lat_s]))

print(f'  SST Kuroshio entries: {len(sst_kuro_monthly)}', flush=True)

# ============================================================
# 5. Build seasonal indices & detrend
# ============================================================
print('Building seasonal indices...', flush=True)
tp_sat    = {s: np.full(N, np.nan) for s in SEASONS}
kuro_grad = {s: np.full(N, np.nan) for s in SEASONS}

for ki, y in enumerate(YEARS):
    for sname, months in SEASONS.items():
        # TP SAT
        v = [t2m_monthly[(y, mo)] for mo in months if (y, mo) in t2m_monthly]
        if v:
            tp_sat[sname][ki] = np.nanmean(v)
        # Kuroshio gradient
        gn, gs = [], []
        for mo in months:
            if (y, mo) in sst_kuro_monthly:
                n, s = sst_kuro_monthly[(y, mo)]
                gn.append(n); gs.append(s)
        if gn:
            kuro_grad[sname][ki] = np.nanmean(gn) - np.nanmean(gs)

tp_sat_dt    = {s: detrend_1d(YEARS.astype(float), tp_sat[s])    for s in SEASONS}
kuro_grad_dt = {s: detrend_1d(YEARS.astype(float), kuro_grad[s]) for s in SEASONS}

# ============================================================
# 6. Correlate with EAJI
# ============================================================
season_labels = list(SEASONS.keys())
r_kuro = np.full(len(season_labels), np.nan)
p_kuro = np.full(len(season_labels), np.nan)
r_tp   = np.full(len(season_labels), np.nan)
p_tp   = np.full(len(season_labels), np.nan)

print('\n===== Lead-time Correlation: EAJI vs Kuroshio Gradient & TP SAT =====\n')
print(f"{'Season':8s}  {'Kuro Grad':>10s}  {'p':>7s}  {'TP SAT':>8s}  {'p':>7s}")
for si, sname in enumerate(season_labels):
    r1, p1 = pearsonr_safe(kuro_grad_dt[sname], eaji_dt)
    r2, p2 = pearsonr_safe(tp_sat_dt[sname],    eaji_dt)
    r_kuro[si], p_kuro[si] = r1, p1
    r_tp[si],   p_tp[si]   = r2, p2
    s1 = '*' if np.isfinite(p1) and p1 < 0.05 else ' '
    s2 = '*' if np.isfinite(p2) and p2 < 0.05 else ' '
    print(f'{sname:8s}  {r1:+.3f}{s1}  {p1:.4f}   {r2:+.3f}{s2}  {p2:.4f}')

# ============================================================
# 7. Bar chart
# ============================================================
print('\nPlotting bar chart...', flush=True)
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
fig.suptitle('Lead-time Correlations with EAJI (JA, detrended)',
             fontsize=13, fontweight='bold')

plot_cfg = [
    (axes[0], r_kuro, p_kuro,
     'Kuroshio SST Gradient\n(30–40N minus 20–30N, 140–180E)', 'steelblue'),
    (axes[1], r_tp,   p_tp,
     'TP SAT (2m Temperature)\n(27–40N, 70–105E, land only)', 'darkorange'),
]

for ax, r_arr, p_arr, title, color in plot_cfg:
    bars = ax.bar(season_labels, r_arr, color=color, alpha=0.75,
                  edgecolor='k', linewidth=0.8)
    for bi, (r, p) in enumerate(zip(r_arr, p_arr)):
        if np.isfinite(p) and p < 0.05:
            sign = np.sign(r) if np.isfinite(r) else 1
            ax.text(bi, r + 0.03*sign, '★', ha='center',
                    va='bottom' if sign >= 0 else 'top',
                    fontsize=13, color='crimson')
        if np.isfinite(r):
            ax.text(bi, -0.57, f'{r:+.2f}', ha='center', va='bottom',
                    fontsize=8, color='k')
    ax.axhline(0,      color='k',    lw=0.8)
    ax.axhline( 0.284, color='gray', lw=1.0, ls='--', label='p=0.05 (N=43)')
    ax.axhline(-0.284, color='gray', lw=1.0, ls='--')
    ax.set_ylim(-0.65, 0.65)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel('Lead Season', fontsize=10)
    ax.set_ylabel('Pearson r', fontsize=10)
    ax.legend(fontsize=8, loc='upper right')
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)

plt.tight_layout()
out = f'{FIGDIR}/Fig_Kuroshio_TPSAT_EAJI_LeadCorr.png'
plt.savefig(out, dpi=150, bbox_inches='tight')
plt.close()
print(f'  Saved: {out}', flush=True)

# ============================================================
# 8. Scatter (best season per predictor)
# ============================================================
best_kuro_idx = int(np.nanargmax(np.abs(r_kuro)))
best_tp_idx   = int(np.nanargmax(np.abs(r_tp)))
best_kuro_s   = season_labels[best_kuro_idx]
best_tp_s     = season_labels[best_tp_idx]

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
fig.suptitle('Best-case Lead Correlations with EAJI', fontsize=13, fontweight='bold')

for ax, sname, xarr, label, color in [
    (axes[0], best_kuro_s, kuro_grad_dt[best_kuro_s], 'Kuroshio SST Gradient', 'steelblue'),
    (axes[1], best_tp_s,   tp_sat_dt[best_tp_s],      'TP SAT',                'darkorange'),
]:
    mask = np.isfinite(xarr) & np.isfinite(eaji_dt)
    r, p = pearsonr_safe(xarr, eaji_dt)
    m, b, *_ = stats.linregress(xarr[mask], eaji_dt[mask])
    xf = np.linspace(xarr[mask].min(), xarr[mask].max(), 100)
    ax.scatter(xarr[mask], eaji_dt[mask], color=color, s=35,
               alpha=0.8, edgecolors='k', lw=0.5)
    ax.plot(xf, m*xf+b, color='k', lw=1.5, ls='--')
    sig = ' ★' if np.isfinite(p) and p < 0.05 else ''
    ax.set_title(f'{label} ({sname}) → EAJI\nr={r:+.3f}  p={p:.4f}{sig}', fontsize=10)
    ax.set_xlabel(f'{label} ({sname})', fontsize=9)
    ax.set_ylabel('EAJI (JA, detrended) [m/s]', fontsize=9)
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)

plt.tight_layout()
out2 = f'{FIGDIR}/Fig_Kuroshio_TPSAT_EAJI_BestCase.png'
plt.savefig(out2, dpi=150, bbox_inches='tight')
plt.close()
print(f'  Saved: {out2}', flush=True)

print('\nAll done.', flush=True)
