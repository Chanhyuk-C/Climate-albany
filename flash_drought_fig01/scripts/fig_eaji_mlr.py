import os
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'

import numpy as np
import xarray as xr
from scipy import stats
import statsmodels.api as sm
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

# Test seasons for sensitivity
TEST_SEASONS = {
    'FM' : [2, 3],
    'MAM': [3, 4, 5],
    'AMJ': [4, 5, 6],
    'MJ' : [5, 6],
}

def detrend_1d(years, arr):
    mask = np.isfinite(arr)
    slope, intercept, *_ = stats.linregress(years[mask], arr[mask])
    dt = arr.copy().astype(float)
    dt[mask] = arr[mask] - (slope * years + intercept)[mask]
    return dt

def lat_weighted_mean(data2d, lat1d):
    w = np.cos(np.deg2rad(lat1d))[:, None] * np.ones(data2d.shape[1])
    valid = np.isfinite(data2d)
    dw = np.where(valid, w, 0.0)
    tw = dw.sum()
    return np.nan if tw == 0 else (np.where(valid, data2d*w, 0.0)).sum() / tw

# ============================================================
# 1. EAJI (JA, detrended)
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

eaji_dt = detrend_1d(YEARS.astype(float), eaji_raw)
print(f'  EAJI valid: {np.isfinite(eaji_raw).sum()}/{N}', flush=True)

# ============================================================
# 2. TP SAT (2m temperature, 27-40N, 70-105E, land only)
# ============================================================
print('Loading T2m (TP SAT)...', flush=True)
ds_lsm  = xr.open_dataset(f'{LSM_DIR}/ERA5m_198201.nc')
lsm2d   = ds_lsm[[v for v in ds_lsm.data_vars][0]].squeeze().values
ds_lsm.close()

ds_t2m  = xr.open_dataset(T2M_GRIB, engine='cfgrib')
t2m_lat = ds_t2m['latitude'].values
t2m_lon = ds_t2m['longitude'].values
t2m_time= ds_t2m['time'].values

tp_lat_idx = np.where((t2m_lat >= 27) & (t2m_lat <= 40))[0]
tp_lon_idx = np.where((t2m_lon >= 70) & (t2m_lon <= 105))[0]
tp_land    = lsm2d[np.ix_(tp_lat_idx, tp_lon_idx)] > 0.5

all_months = [2, 3, 4, 5, 6]
t2m_mo = {}   # (year, month) -> scalar
for i, t in enumerate(t2m_time):
    yr, mo = int(str(t)[:4]), int(str(t)[5:7])
    if yr < 1982 or yr > 2024 or mo not in all_months: continue
    slab = ds_t2m['t2m'].isel(time=i).values
    slab = np.where(tp_land, slab[np.ix_(tp_lat_idx, tp_lon_idx)], np.nan)
    t2m_mo[(yr, mo)] = lat_weighted_mean(slab, t2m_lat[tp_lat_idx])
ds_t2m.close()
print(f'  TP SAT entries: {len(t2m_mo)}', flush=True)

# ============================================================
# 3. IO_BW SST (20S-20N, 40-110E)
# ============================================================
print('Loading IO_BW SST...', flush=True)
ds0     = xr.open_dataset(f'{SST_DIR}/ERA5m_198201.nc')
sst_lat = ds0['latitude'].values
sst_lon = ds0['longitude'].values
ds0.close()

io_lat_idx = np.where((sst_lat >= -20) & (sst_lat <= 20))[0]
io_lon_idx = np.where((sst_lon >= 40)  & (sst_lon <= 110))[0]

sst_mo = {}   # (year, month) -> scalar
for y in YEARS:
    for mo in all_months:
        fp = f'{SST_DIR}/ERA5m_{y}{mo:02d}.nc'
        if not os.path.exists(fp): continue
        ds  = xr.open_dataset(fp)
        sst = ds['sst'].squeeze().values
        ds.close()
        slab = sst[np.ix_(io_lat_idx, io_lon_idx)]
        sst_mo[(y, mo)] = lat_weighted_mean(slab, sst_lat[io_lat_idx])
print(f'  IO_BW entries: {len(sst_mo)}', flush=True)

# ============================================================
# 4. Build seasonal indices & detrend
# ============================================================
print('Building seasonal indices...', flush=True)
tp_dt  = {}
io_dt  = {}
for sname, months in TEST_SEASONS.items():
    tp_raw = np.array([np.nanmean([t2m_mo.get((y,m)) for m in months
                                   if t2m_mo.get((y,m)) is not None] or [np.nan])
                       for y in YEARS])
    io_raw = np.array([np.nanmean([sst_mo.get((y,m)) for m in months
                                   if sst_mo.get((y,m)) is not None] or [np.nan])
                       for y in YEARS])
    tp_dt[sname] = detrend_1d(YEARS.astype(float), tp_raw)
    io_dt[sname] = detrend_1d(YEARS.astype(float), io_raw)

# ============================================================
# 5. Multiple regression across all season combos
# ============================================================
print('\n===== Multiple Regression: TP SAT + IO_BW → EAJI =====\n')
print(f"{'Season':8s}  {'R²_adj':>7s}  {'p_F':>7s}  "
      f"{'β_TP':>7s}  {'p_TP':>6s}  {'β_IO':>7s}  {'p_IO':>6s}  "
      f"{'r_TP':>6s}  {'r_IO':>6s}")

season_labels = list(TEST_SEASONS.keys())
res_table = []

for sname in season_labels:
    mask = np.isfinite(tp_dt[sname]) & np.isfinite(io_dt[sname]) & np.isfinite(eaji_dt)
    X = np.column_stack([tp_dt[sname][mask], io_dt[sname][mask]])
    y = eaji_dt[mask]
    Xs = sm.add_constant(X)
    model = sm.OLS(y, Xs).fit()

    r2adj = model.rsquared_adj
    p_f   = model.f_pvalue
    b_tp, p_tp = model.params[1], model.pvalues[1]
    b_io, p_io = model.params[2], model.pvalues[2]
    r_tp, _ = stats.pearsonr(tp_dt[sname][mask], y)
    r_io, _ = stats.pearsonr(io_dt[sname][mask], y)

    s_tp = '*' if p_tp < 0.05 else ' '
    s_io = '*' if p_io < 0.05 else ' '
    s_f  = '★' if p_f  < 0.05 else ' '
    print(f'{sname:8s}  {r2adj:+.3f}{s_f}  {p_f:.4f}  '
          f'{b_tp:+.3f}{s_tp}  {p_tp:.4f}  {b_io:+.3f}{s_io}  {p_io:.4f}  '
          f'{r_tp:+.3f}  {r_io:+.3f}')

    res_table.append(dict(season=sname, r2adj=r2adj, p_f=p_f,
                          b_tp=b_tp, p_tp=p_tp, b_io=b_io, p_io=p_io,
                          r_tp=r_tp, r_io=r_io, model=model,
                          mask=mask, sname=sname))

# ============================================================
# 6. VIF for best season (MAM)
# ============================================================
from statsmodels.stats.outliers_influence import variance_inflation_factor
best = next(r for r in res_table if r['season'] == 'MAM')
mask_b = best['mask']
X_vif = np.column_stack([tp_dt['MAM'][mask_b], io_dt['MAM'][mask_b]])
vif_tp = variance_inflation_factor(X_vif, 0)
vif_io = variance_inflation_factor(X_vif, 1)
print(f'\nVIF (MAM): TP SAT={vif_tp:.2f}, IO_BW={vif_io:.2f}')
r_btw, p_btw = stats.pearsonr(tp_dt['MAM'][mask_b], io_dt['MAM'][mask_b])
print(f'Correlation between predictors (MAM): r={r_btw:+.3f}, p={p_btw:.4f}')

# ============================================================
# 7. Plot — best season = MAM
# ============================================================
print('\nPlotting...', flush=True)
best_s = 'MAM'
br = next(r for r in res_table if r['season'] == best_s)
mask_b = br['mask']
y_obs  = eaji_dt[mask_b]
y_pred = br['model'].fittedvalues
yr_b   = YEARS[mask_b]

fig = plt.figure(figsize=(14, 10))
fig.suptitle(f'Multiple Regression: TP SAT + IO_BW ({best_s}) → EAJI (JA)',
             fontsize=13, fontweight='bold')

# --- (a) Observed vs Predicted ---
ax1 = fig.add_subplot(2, 2, 1)
ax1.scatter(y_pred, y_obs, color='steelblue', s=35, edgecolors='k', lw=0.5, alpha=0.85)
lims = [min(y_pred.min(), y_obs.min())-0.3, max(y_pred.max(), y_obs.max())+0.3]
ax1.plot(lims, lims, 'k--', lw=1.2)
ax1.set_xlim(lims); ax1.set_ylim(lims)
ax1.set_xlabel('Predicted EAJI [m/s]', fontsize=10)
ax1.set_ylabel('Observed EAJI [m/s]', fontsize=10)
ax1.set_title(f'Observed vs Predicted\nR²={br["model"].rsquared:.3f}, '
              f'R²_adj={br["r2adj"]:.3f}, p_F={br["p_f"]:.4f}', fontsize=10)
for s in ['top','right']: ax1.spines[s].set_visible(False)

# --- (b) Time series ---
ax2 = fig.add_subplot(2, 2, 2)
ax2.plot(yr_b, y_obs,  'k-o', ms=4, lw=1.5, label='Observed EAJI')
ax2.plot(yr_b, y_pred, 'r-^', ms=4, lw=1.5, label=f'MLR predicted (R²={br["model"].rsquared:.2f})')
ax2.axhline(0, color='gray', lw=0.8, ls='--')
ax2.set_xlabel('Year', fontsize=10)
ax2.set_ylabel('EAJI [m/s]', fontsize=10)
ax2.set_title('Time Series: Observed vs Predicted', fontsize=10)
ax2.legend(fontsize=8)
for s in ['top','right']: ax2.spines[s].set_visible(False)

# --- (c) Partial scatter: TP SAT ---
ax3 = fig.add_subplot(2, 2, 3)
x_tp = tp_dt[best_s][mask_b]
ax3.scatter(x_tp, y_obs, color='darkorange', s=35, edgecolors='k', lw=0.5, alpha=0.85)
m3, b3, *_ = stats.linregress(x_tp, y_obs)
xf = np.linspace(x_tp.min(), x_tp.max(), 100)
ax3.plot(xf, m3*xf+b3, 'k--', lw=1.5)
s_tp = '★' if br['p_tp'] < 0.05 else ''
ax3.set_xlabel(f'TP SAT ({best_s}) detrended [K]', fontsize=10)
ax3.set_ylabel('EAJI [m/s]', fontsize=10)
ax3.set_title(f'TP SAT → EAJI  r={br["r_tp"]:+.3f}  β={br["b_tp"]:+.3f}{s_tp}', fontsize=10)
for s in ['top','right']: ax3.spines[s].set_visible(False)

# --- (d) Partial scatter: IO_BW ---
ax4 = fig.add_subplot(2, 2, 4)
x_io = io_dt[best_s][mask_b]
ax4.scatter(x_io, y_obs, color='steelblue', s=35, edgecolors='k', lw=0.5, alpha=0.85)
m4, b4, *_ = stats.linregress(x_io, y_obs)
xf = np.linspace(x_io.min(), x_io.max(), 100)
ax4.plot(xf, m4*xf+b4, 'k--', lw=1.5)
s_io = '★' if br['p_io'] < 0.05 else ''
ax4.set_xlabel(f'IO_BW SST ({best_s}) detrended [K]', fontsize=10)
ax4.set_ylabel('EAJI [m/s]', fontsize=10)
ax4.set_title(f'IO_BW → EAJI  r={br["r_io"]:+.3f}  β={br["b_io"]:+.3f}{s_io}', fontsize=10)
for s in ['top','right']: ax4.spines[s].set_visible(False)

plt.tight_layout()
out = f'{FIGDIR}/Fig_EAJI_MLR_TPSAT_IOBW.png'
plt.savefig(out, dpi=150, bbox_inches='tight')
plt.close()
print(f'  Saved: {out}', flush=True)

# ============================================================
# 8. R² comparison: individual vs combined
# ============================================================
fig2, ax = plt.subplots(figsize=(8, 4.5))
x_pos  = np.arange(len(season_labels))
w = 0.25

r2_tp   = [stats.pearsonr(tp_dt[s][mask_b], eaji_dt[mask_b])[0]**2
           for s, mask_b in [(r['season'], r['mask']) for r in res_table]]
r2_io   = [stats.pearsonr(io_dt[r['season']][r['mask']], eaji_dt[r['mask']])[0]**2
           for r in res_table]
r2_mlr  = [r['model'].rsquared for r in res_table]
r2_adj  = [r['r2adj'] for r in res_table]

ax.bar(x_pos - w,   r2_tp,  width=w, label='TP SAT alone (r²)',  color='darkorange', alpha=0.8, edgecolor='k', lw=0.7)
ax.bar(x_pos,       r2_io,  width=w, label='IO_BW alone (r²)',   color='steelblue',  alpha=0.8, edgecolor='k', lw=0.7)
ax.bar(x_pos + w,   r2_mlr, width=w, label='MLR R²',             color='mediumseagreen', alpha=0.8, edgecolor='k', lw=0.7)

# Mark significant MLR
for i, r in enumerate(res_table):
    if r['p_f'] < 0.05:
        ax.text(x_pos[i]+w, r['r2adj']+0.01, '★', ha='center', fontsize=12, color='crimson')

ax.set_xticks(x_pos)
ax.set_xticklabels(season_labels, fontsize=11)
ax.set_ylabel('Explained Variance (R²)', fontsize=11)
ax.set_title('TP SAT + IO_BW → EAJI: Individual vs MLR R²', fontsize=12, fontweight='bold')
ax.set_ylim(0, 0.35)
ax.legend(fontsize=9)
ax.axhline(0.081, color='gray', ls='--', lw=1.0, label='p=0.05 threshold (r²=0.081)')
for s in ['top','right']: ax.spines[s].set_visible(False)

plt.tight_layout()
out2 = f'{FIGDIR}/Fig_EAJI_MLR_R2comparison.png'
plt.savefig(out2, dpi=150, bbox_inches='tight')
plt.close()
print(f'  Saved: {out2}', flush=True)

print('\nAll done.', flush=True)
