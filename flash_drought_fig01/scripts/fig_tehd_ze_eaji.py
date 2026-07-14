"""
TEHD index (Jeong et al. 2025, Sci.Adv.) vs ZE and EAJI
TEHD: Trans-Eurasian Heatwave-Drought Train
  = z-score average of JA GPH250 over:
    European Russia (ER): 30-65E, 50-70N
    Northeast Asia (NEA): 85-120E, 30-50N
"""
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
import matplotlib.gridspec as gridspec

# ============================================================
# Paths
# ============================================================
BASE    = '/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought'
FIGDIR  = (f'{BASE}/004.Teleconnection/figure01/EastAsia/'
           'true_vertical_overlap/FINAL_QUALITY')
GPH_DIR = '/data1/ERA5/pressure_level/monthly_1.0/geopotential/dataset'
U_DIR   = ('/data1/ERA5/pressure_level/monthly_1.0/000.priors/v2/'
           '000.u_component_of_wind.priors')

YEARS = np.arange(1982, 2025)
N     = len(YEARS)

def detrend_1d(yr, v):
    m = np.isfinite(v)
    sl, ic, *_ = stats.linregress(yr[m], v[m])
    dt = v.copy().astype(float)
    dt[m] = v[m] - (sl * yr + ic)[m]
    return dt

def lat_weighted_mean(data2d, lat1d):
    w   = np.cos(np.deg2rad(lat1d))[:, None] * np.ones(data2d.shape[1])
    val = np.isfinite(data2d)
    dw  = np.where(val, w, 0.0)
    tw  = dw.sum()
    return np.nan if tw == 0 else (np.where(val, data2d * w, 0.0)).sum() / tw

def pearsonr_safe(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 5: return np.nan, np.nan
    return stats.pearsonr(x[m], y[m])

# ============================================================
# 1. ZE (JA, detrended) — computed from ERA5 monthly GPH
#    SAH eastern edge (Z200 >= 12480m, 25-35N) minus
#    WNPSH western edge (Z500 >= 5880m, 25-35N)
# ============================================================
print('Computing ZE (JA)...', flush=True)
ze_raw = np.full(N, np.nan)

# Get grid from one file
_ds0   = xr.open_dataset(f'{GPH_DIR}/ERA5m_198207.nc')
lats_z = _ds0['z'].latitude.values
lons_z = _ds0['z'].longitude.values
_ds0.close()

lat_ze_mask = (lats_z >= 25) & (lats_z <= 35)

for ki, y in enumerate(YEARS):
    sah_e_all, wnp_w_all = [], []
    for mo in [7, 8]:
        fp = f'{GPH_DIR}/ERA5m_{y}{mo:02d}.nc'
        if not os.path.exists(fp): continue
        ds    = xr.open_dataset(fp)
        z200m = (ds['z'].sel(level=200).squeeze().values) / 9.80665
        z500m = (ds['z'].sel(level=500).squeeze().values) / 9.80665
        ds.close()
        for row in z200m[lat_ze_mask]:
            if (row >= 12480).any():
                sah_e_all.append(float(lons_z[np.where(row >= 12480)[0][-1]]))
        for row in z500m[lat_ze_mask]:
            idx = np.where(row >= 5880)[0]
            if idx.size: wnp_w_all.append(float(lons_z[idx[0]]))
    if sah_e_all and wnp_w_all:
        ze_raw[ki] = np.mean(sah_e_all) - np.mean(wnp_w_all)
    if ki % 10 == 0: print(f'  ZE {y}...', flush=True)

ze    = ze_raw
ze_dt = detrend_1d(YEARS.astype(float), ze)
print(f'  ZE valid: {np.isfinite(ze).sum()}/{N}', flush=True)

# ============================================================
# 2. EAJI (JA, detrended)
# ============================================================
print('Computing EAJI...', flush=True)
eaji_raw = np.full(N, np.nan)
for ki, y in enumerate(YEARS):
    vals = []
    for mo in [7, 8]:
        fp = f'{U_DIR}/ERA5m_{y}{mo:02d}.nc'
        if not os.path.exists(fp): continue
        ds   = xr.open_dataset(fp)
        u200 = ds['u'].sel(level=200).squeeze().load()
        lat, lon = u200.latitude.values, u200.longitude.values
        elon = (lon >= 120) & (lon <= 150)
        nb   = (lat >= 40) & (lat <= 50)
        sb   = (lat >= 30) & (lat <= 40)
        vals.append(
            np.average(u200.values[nb][:, elon].mean(1), weights=np.cos(np.deg2rad(lat[nb]))) -
            np.average(u200.values[sb][:, elon].mean(1), weights=np.cos(np.deg2rad(lat[sb]))))
        ds.close()
    if vals: eaji_raw[ki] = np.mean(vals)
    if ki % 10 == 0: print(f'  EAJI {y}...', flush=True)

eaji_dt = detrend_1d(YEARS.astype(float), eaji_raw)
print(f'  EAJI valid: {np.isfinite(eaji_raw).sum()}/{N}', flush=True)

# ============================================================
# 3. TEHD index (JA, detrended)
#    = z-score(ER GPH250) + z-score(NEA GPH250) averaged
#    ER:  30-65E, 50-70N
#    NEA: 85-120E, 30-50N
# ============================================================
print('Computing TEHD index (GPH250)...', flush=True)

# Load one file to get grid
ds0  = xr.open_dataset(f'{GPH_DIR}/ERA5m_198207.nc')
g_lat = ds0['z'].latitude.values   # descending: 90 -> -90
g_lon = ds0['z'].longitude.values  # 0 -> 359
ds0.close()

# Region indices
er_lat  = np.where((g_lat >= 50) & (g_lat <= 70))[0]
er_lon  = np.where((g_lon >= 30) & (g_lon <= 65))[0]
nea_lat = np.where((g_lat >= 30) & (g_lat <= 50))[0]
nea_lon = np.where((g_lon >= 85) & (g_lon <= 120))[0]

tehd_er_raw  = np.full(N, np.nan)
tehd_nea_raw = np.full(N, np.nan)

for ki, y in enumerate(YEARS):
    er_vals, nea_vals = [], []
    for mo in [7, 8]:
        fp = f'{GPH_DIR}/ERA5m_{y}{mo:02d}.nc'
        if not os.path.exists(fp): continue
        ds  = xr.open_dataset(fp)
        # GPH250 in m (z / g)
        gph250 = (ds['z'].sel(level=250).squeeze().values) / 9.80665
        ds.close()
        er_vals.append( lat_weighted_mean(gph250[np.ix_(er_lat,  er_lon)],  g_lat[er_lat]))
        nea_vals.append(lat_weighted_mean(gph250[np.ix_(nea_lat, nea_lon)], g_lat[nea_lat]))
    if er_vals:
        tehd_er_raw[ki]  = np.mean(er_vals)
        tehd_nea_raw[ki] = np.mean(nea_vals)
    if ki % 10 == 0: print(f'  GPH250 {y}...', flush=True)

# Remove climatological mean (anomaly) then z-score normalize each region
clim_mask = np.ones(N, dtype=bool)   # use full period for mean/std
er_mean  = np.nanmean(tehd_er_raw[clim_mask])
er_std   = np.nanstd(tehd_er_raw[clim_mask])
nea_mean = np.nanmean(tehd_nea_raw[clim_mask])
nea_std  = np.nanstd(tehd_nea_raw[clim_mask])

er_z  = (tehd_er_raw  - er_mean)  / er_std
nea_z = (tehd_nea_raw - nea_mean) / nea_std
tehd_raw = (er_z + nea_z) / 2.0

# Scale by mean regression coefficient (approximate: use std of actual GPH250 in each core)
tehd_dt = detrend_1d(YEARS.astype(float), tehd_raw)
print(f'  TEHD valid: {np.isfinite(tehd_raw).sum()}/{N}', flush=True)
print(f'  TEHD range: {np.nanmin(tehd_raw):.3f} ~ {np.nanmax(tehd_raw):.3f}', flush=True)

# ============================================================
# 4. Correlations
# ============================================================
print('\n===== Correlations =====\n')
pairs = [
    ('TEHD', tehd_dt, 'ZE',   ze_dt),
    ('TEHD', tehd_dt, 'EAJI', eaji_dt),
    ('ZE',   ze_dt,   'EAJI', eaji_dt),   # reference
]
for xn, x, yn, y in pairs:
    r, p = pearsonr_safe(x, y)
    print(f'{xn:5s} -> {yn:5s}: r={r:+.3f}  p={p:.4f}  {"★" if p<0.05 else ""}')

# ============================================================
# 5. Plot
# ============================================================
print('\nPlotting...', flush=True)
fig = plt.figure(figsize=(16, 12))
fig.suptitle('TEHD Pattern (Jeong et al. 2025) vs ZE & EAJI  [JA, detrended, 1982-2024]',
             fontsize=13, fontweight='bold')

gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35)

# --- (a) Time series: TEHD vs ZE ---
ax1 = fig.add_subplot(gs[0, :])
ax1b = ax1.twinx()
l1, = ax1.plot(YEARS,  tehd_dt, 'r-o', ms=4, lw=1.8, label='TEHD index (detrended)')
l2, = ax1b.plot(YEARS, ze_dt,   'g-s', ms=4, lw=1.8, label='ZE (detrended)')
ax1.axhline(0, color='r', lw=0.5, ls='--', alpha=0.4)
ax1b.axhline(0, color='g', lw=0.5, ls='--', alpha=0.4)
ax1.set_ylabel('TEHD index [normalized]', color='r', fontsize=10)
ax1b.set_ylabel('ZE [°lon]', color='g', fontsize=10)
ax1.tick_params(axis='y', colors='r')
ax1b.tick_params(axis='y', colors='g')
r_ze, p_ze = pearsonr_safe(tehd_dt, ze_dt)
sig_ze = '★' if p_ze < 0.05 else ''
ax1.set_title(f'(a) TEHD vs ZE: r={r_ze:+.3f}, p={p_ze:.4f} {sig_ze}', fontsize=11)
ax1.legend(handles=[l1, l2], loc='upper left', fontsize=9)
for sp in ['top']: ax1.spines[sp].set_visible(False)

# --- (b) Time series: TEHD vs EAJI ---
ax2 = fig.add_subplot(gs[1, :])
ax2b = ax2.twinx()
l3, = ax2.plot(YEARS,  tehd_dt,  'r-o', ms=4, lw=1.8, label='TEHD index (detrended)')
l4, = ax2b.plot(YEARS, eaji_dt,  'm-^', ms=4, lw=1.8, label='EAJI (detrended)')
ax2.axhline(0, color='r', lw=0.5, ls='--', alpha=0.4)
ax2b.axhline(0, color='m', lw=0.5, ls='--', alpha=0.4)
ax2.set_ylabel('TEHD index [normalized]', color='r', fontsize=10)
ax2b.set_ylabel('EAJI [m/s]', color='m', fontsize=10)
ax2.tick_params(axis='y', colors='r')
ax2b.tick_params(axis='y', colors='m')
r_ea, p_ea = pearsonr_safe(tehd_dt, eaji_dt)
sig_ea = '★' if p_ea < 0.05 else ''
ax2.set_title(f'(b) TEHD vs EAJI: r={r_ea:+.3f}, p={p_ea:.4f} {sig_ea}', fontsize=11)
ax2.legend(handles=[l3, l4], loc='upper left', fontsize=9)
for sp in ['top']: ax2.spines[sp].set_visible(False)

# --- (c) Scatter: TEHD vs ZE ---
ax3 = fig.add_subplot(gs[2, 0])
mask = np.isfinite(tehd_dt) & np.isfinite(ze_dt)
ax3.scatter(tehd_dt[mask], ze_dt[mask], c='darkgreen', s=35,
            edgecolors='k', lw=0.5, alpha=0.85)
m, b, *_ = stats.linregress(tehd_dt[mask], ze_dt[mask])
xf = np.linspace(tehd_dt[mask].min(), tehd_dt[mask].max(), 100)
ax3.plot(xf, m*xf+b, 'k--', lw=1.5)
# label extreme years
for ki, y in enumerate(YEARS):
    if np.isfinite(tehd_dt[ki]) and abs(tehd_dt[ki]) > 1.0:
        ax3.annotate(str(y), (tehd_dt[ki], ze_dt[ki]),
                     fontsize=7, ha='center', va='bottom',
                     xytext=(0, 4), textcoords='offset points')
ax3.set_xlabel('TEHD index (detrended)', fontsize=10)
ax3.set_ylabel('ZE [°lon]', fontsize=10)
ax3.set_title(f'(c) TEHD vs ZE\nr={r_ze:+.3f}, p={p_ze:.4f} {sig_ze}', fontsize=11)
for sp in ['top','right']: ax3.spines[sp].set_visible(False)

# --- (d) Scatter: TEHD vs EAJI ---
ax4 = fig.add_subplot(gs[2, 1])
mask2 = np.isfinite(tehd_dt) & np.isfinite(eaji_dt)
ax4.scatter(tehd_dt[mask2], eaji_dt[mask2], c='darkorchid', s=35,
            edgecolors='k', lw=0.5, alpha=0.85)
m2, b2, *_ = stats.linregress(tehd_dt[mask2], eaji_dt[mask2])
xf2 = np.linspace(tehd_dt[mask2].min(), tehd_dt[mask2].max(), 100)
ax4.plot(xf2, m2*xf2+b2, 'k--', lw=1.5)
for ki, y in enumerate(YEARS):
    if np.isfinite(tehd_dt[ki]) and abs(tehd_dt[ki]) > 1.0:
        ax4.annotate(str(y), (tehd_dt[ki], eaji_dt[ki]),
                     fontsize=7, ha='center', va='bottom',
                     xytext=(0, 4), textcoords='offset points')
ax4.set_xlabel('TEHD index (detrended)', fontsize=10)
ax4.set_ylabel('EAJI [m/s]', fontsize=10)
ax4.set_title(f'(d) TEHD vs EAJI\nr={r_ea:+.3f}, p={p_ea:.4f} {sig_ea}', fontsize=11)
for sp in ['top','right']: ax4.spines[sp].set_visible(False)

out = f'{FIGDIR}/Fig_TEHD_ZE_EAJI.png'
plt.savefig(out, dpi=150, bbox_inches='tight')
plt.close()
print(f'  Saved: {out}', flush=True)

# ============================================================
# 6. Print TEHD annual values for reference
# ============================================================
print('\n=== TEHD index by year ===')
print(f"{'Year':6s}  {'TEHD_raw':>10s}  {'TEHD_dt':>10s}  {'ZE_dt':>8s}  {'EAJI_dt':>8s}")
for ki, y in enumerate(YEARS):
    print(f'{y:6d}  {tehd_raw[ki]:+10.3f}  {tehd_dt[ki]:+10.3f}  '
          f'{ze_dt[ki]:+8.2f}  {eaji_dt[ki]:+8.3f}')

print('\nAll done.', flush=True)
