#!/usr/bin/env python3
"""
Step 1: Spring predictor exploration for EAJI (northward shift) and ZE.

Correlation maps (detrended, 1982-2024):
  (a) MAM snow depth -> JA EAJI  [Eurasian domain]
  (b) MAM snow depth -> JA ZE    [Eurasian domain]
  (c) MAM SST        -> JA EAJI  [global, Robinson]
  (d) MAM SST        -> JA ZE    [global, Robinson]

Time series figure:
  Regional snow indices (Siberia / TP / W.Eurasia) vs EAJI / ZE

Physical rationale:
  - Siberia/W.Eurasia spring snow: less snow -> faster land warming ->
    weakened summer monsoon circulation -> jet shifts poleward (EAJI+)
  - TP spring snow: less snow -> stronger TP heating -> stronger SAH ->
    ZE expands; also shifts jet northward
  - Tropical/N.Atlantic SST: Hadley/Rossby wave pathways

Output:
  Fig_Spring_Predictors_CorrelationMap.png
  Fig_Spring_Predictors_TimeSeries.png
"""
import os
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'

import warnings; warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg')

import numpy as np
import xarray as xr
from scipy import stats
from scipy.stats import t as t_dist
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# ============================================================
# Paths
# ============================================================
BASE     = ('/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought/'
            '004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY')
CACHE_Z  = f'{BASE}/tmp/Fig2_robust_z_metrics.npz'
U_DIR    = ('/data1/ERA5/pressure_level/monthly_1.0/000.priors/v2/'
            '000.u_component_of_wind.priors')
SNOW_DIR = '/data1/ERA5/single_level/monthly_1.0/snow_depth'
SST_DIR  = '/data1/ERA5/single_level/monthly_1.0/sea_surface_temperature'
OUT_DIR  = BASE

Y0, Y1       = 1982, 2024
YEARS        = np.arange(Y0, Y1 + 1)
N            = len(YEARS)
CLIM0, CLIM1 = 1982, 2011
clim_mask    = (YEARS >= CLIM0) & (YEARS <= CLIM1)

# ============================================================
# Helper functions
# ============================================================
def detrend_1d(yr, v):
    m = np.isfinite(v)
    if m.sum() < 3:
        return v.copy()
    sl, ic, *_ = stats.linregress(yr[m], v[m])
    return v - (sl * yr + ic)


def detrend_2d(yr, field):
    """Vectorised linear detrend along axis=0; NaN-safe."""
    sh      = field.shape
    f       = field.reshape(len(yr), -1).astype(float)
    yr_dm   = yr - yr.mean()
    yr_var  = np.sum(yr_dm ** 2)
    col_mean = np.nanmean(f, axis=0)
    col_mean = np.where(np.isfinite(col_mean), col_mean, 0.0)
    f_dm    = f - col_mean[np.newaxis]
    f_dm[np.isnan(f)] = np.nan
    slopes  = np.nansum(yr_dm[:, np.newaxis] * f_dm, axis=0) / yr_var
    result  = f_dm - slopes[np.newaxis] * yr_dm[:, np.newaxis]
    result[np.isnan(f)] = np.nan
    return result.reshape(sh)


def corr_map_fast(field_dt, target_dt):
    """Vectorised Pearson r + 2-tailed p-value; returns (nlat, nlon) arrays."""
    sh   = field_dt.shape
    f    = field_dt.reshape(len(target_dt), -1).astype(float)
    t    = target_dt.astype(float)
    mt   = np.isfinite(t)
    f    = f[mt];  t = t[mt]
    n_eff = int(mt.sum()) - 2
    if n_eff < 3:
        return np.full(sh[1:], np.nan), np.full(sh[1:], np.nan)
    t_dm     = t - t.mean()
    col_mean = np.nanmean(f, axis=0)
    col_mean = np.where(np.isfinite(col_mean), col_mean, 0.0)
    f_dm     = f - col_mean[np.newaxis]
    num      = np.nansum(f_dm * t_dm[:, np.newaxis], axis=0)
    var_f    = np.nansum(f_dm ** 2, axis=0)
    var_t    = np.sum(t_dm ** 2)
    denom    = np.sqrt(var_f * var_t)
    r_flat   = np.where(denom > 1e-10, num / denom, np.nan)
    t_stat   = r_flat * np.sqrt(n_eff / np.maximum(1 - r_flat ** 2, 1e-10))
    p_flat   = 2 * t_dist.sf(np.abs(t_stat), n_eff)
    return r_flat.reshape(sh[1:]), p_flat.reshape(sh[1:])


def region_mean(field, lat, lon, lat0, lat1, lon0, lon1):
    """Latitude-weighted regional mean time series."""
    lm  = (lat >= lat0) & (lat <= lat1)
    lnm = (lon >= lon0) & (lon <= lon1)
    sub = field[:, lm][:, :, lnm]
    wt  = np.cos(np.deg2rad(lat[lm]))
    out = np.full(field.shape[0], np.nan)
    for ki in range(field.shape[0]):
        v    = sub[ki]
        m    = np.isfinite(v)
        if m.any():
            wt2d   = np.broadcast_to(wt[:, np.newaxis], v.shape)
            out[ki] = np.average(v[m], weights=wt2d[m])
    return out


def pearsonr_safe(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 5:
        return np.nan, np.nan
    return stats.pearsonr(x[m], y[m])


def norm1d(x):
    m = np.isfinite(x)
    return (x - x[m].mean()) / x[m].std()


# ============================================================
# 1.  ZE  (JA, detrended)
# ============================================================
print('Computing ZE...', flush=True)
d      = np.load(CACHE_Z)
lats_z = d['lats'];  lons_z = d['lons']
z200   = d['z200'];  z500   = d['z500']

ze_all = np.full(44, np.nan)
for i in range(44):
    lat_ze = (lats_z >= 25) & (lats_z <= 35)
    sah_e  = [float(lons_z[np.where(row >= 12480)[0][-1]])
              for row in z200[i, lat_ze] if (row >= 12480).any()]
    wnp_w  = []
    for row in z500[i, lat_ze]:
        idx = np.where((row >= 5860) & (lons_z >= 100))[0]
        if len(idx):
            wnp_w.append(float(lons_z[idx[0]]))
    ze_all[i] = (np.mean(sah_e) - np.mean(wnp_w)) if sah_e and wnp_w else np.nan
ze    = ze_all[:N]
ze_dt = detrend_1d(YEARS.astype(float), ze)
print(f'  ZE valid: {np.sum(np.isfinite(ze))}/{N}', flush=True)

# ============================================================
# 2.  EAJI  (JA, detrended)
# ============================================================
print('Computing EAJI...', flush=True)
eaji = np.full(N, np.nan)
for ki, y in enumerate(YEARS):
    vals = []
    for mo in [7, 8]:
        fpath = f'{U_DIR}/ERA5m_{y}{mo:02d}.nc'
        if not os.path.exists(fpath):
            continue
        ds   = xr.open_dataset(fpath)
        u200 = ds['u'].sel(level=200).squeeze().load()
        lat  = u200.latitude.values;  lon = u200.longitude.values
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
        eaji[ki] = np.mean(vals)
    if ki % 10 == 0:
        print(f'  EAJI {y}...', flush=True)
eaji_dt = detrend_1d(YEARS.astype(float), eaji)
print(f'  EAJI valid: {np.sum(np.isfinite(eaji))}/{N}', flush=True)

# ============================================================
# 3.  Spring (MAM) snow depth anomaly + detrend
# ============================================================
print('Loading spring snow depth (MAM)...', flush=True)
ds0   = xr.open_dataset(f'{SNOW_DIR}/ERA5m_{Y0}03.nc')
s_lat = ds0['sd'].squeeze().latitude.values
s_lon = ds0['sd'].squeeze().longitude.values
ds0.close()
nlat_s, nlon_s = len(s_lat), len(s_lon)

snow_mam = np.full((N, nlat_s, nlon_s), np.nan, dtype='float32')
for ki, y in enumerate(YEARS):
    mo_data = []
    for mo in [3, 4, 5]:
        fp = f'{SNOW_DIR}/ERA5m_{y}{mo:02d}.nc'
        if not os.path.exists(fp):
            continue
        ds = xr.open_dataset(fp)
        mo_data.append(ds['sd'].squeeze().values.astype('float32'))
        ds.close()
    if mo_data:
        snow_mam[ki] = np.nanmean(mo_data, axis=0)
    if ki % 10 == 0:
        print(f'  Snow {y}...', flush=True)

snow_clim = np.nanmean(snow_mam[clim_mask], axis=0)
snow_anom = snow_mam.astype(float) - snow_clim[np.newaxis]
snow_dt   = detrend_2d(YEARS.astype(float), snow_anom)
print('  Snow loaded & detrended.', flush=True)

# ============================================================
# 4.  Spring (MAM) SST anomaly + detrend
# ============================================================
print('Loading spring SST (MAM)...', flush=True)
ds0     = xr.open_dataset(f'{SST_DIR}/ERA5m_{Y0}03.nc')
sst_lat = ds0['sst'].squeeze().latitude.values
sst_lon = ds0['sst'].squeeze().longitude.values
ds0.close()

sst_mam = np.full((N, len(sst_lat), len(sst_lon)), np.nan, dtype='float32')
for ki, y in enumerate(YEARS):
    mo_data = []
    for mo in [3, 4, 5]:
        fp = f'{SST_DIR}/ERA5m_{y}{mo:02d}.nc'
        if not os.path.exists(fp):
            continue
        ds = xr.open_dataset(fp)
        mo_data.append(ds['sst'].squeeze().values.astype('float32'))
        ds.close()
    if mo_data:
        sst_mam[ki] = np.nanmean(mo_data, axis=0)
    if ki % 10 == 0:
        print(f'  SST {y}...', flush=True)

sst_clim = np.nanmean(sst_mam[clim_mask], axis=0)
sst_anom = sst_mam.astype(float) - sst_clim[np.newaxis]
sst_dt   = detrend_2d(YEARS.astype(float), sst_anom)
print('  SST loaded & detrended.', flush=True)

# ============================================================
# 5.  Correlation maps
# ============================================================
print('Computing correlation maps...', flush=True)
r_snow_eaji, p_snow_eaji = corr_map_fast(snow_dt, eaji_dt)
r_snow_ze,   p_snow_ze   = corr_map_fast(snow_dt, ze_dt)
r_sst_eaji,  p_sst_eaji  = corr_map_fast(sst_dt,  eaji_dt)
r_sst_ze,    p_sst_ze    = corr_map_fast(sst_dt,  ze_dt)
print('  Correlations done.', flush=True)

# ============================================================
# 6.  Regional snow indices (detrended anomaly)
# ============================================================
sib_idx  = region_mean(snow_dt, s_lat, s_lon, 50, 75,  60, 130)  # Siberia
tp_idx   = region_mean(snow_dt, s_lat, s_lon, 27, 40,  70, 105)  # Tibetan Plateau
weur_idx = region_mean(snow_dt, s_lat, s_lon, 45, 65,   0,  60)  # W.Eurasia

# ============================================================
# 7.  Figure 1: 2x2 Correlation maps
# ============================================================
print('Plotting Figure 1...', flush=True)

plt.rcParams.update({
    'font.family':       'DejaVu Sans',
    'axes.linewidth':    1.2,
    'axes.titlesize':    13,
    'axes.labelsize':    11,
    'xtick.labelsize':   10,
    'ytick.labelsize':   10,
    'savefig.facecolor': 'white',
})

CMAP  = 'RdBu_r'
VLIM  = 0.65
ALPHA = 0.05
STIP  = 2.0

fig = plt.figure(figsize=(17, 12))
gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.30, wspace=0.06)

SNOW_PROJ = ccrs.PlateCarree()
SNOW_EXT  = [-20, 160, 12, 85]
SST_PROJ  = ccrs.Robinson(central_longitude=180)

panels = [
    (0, 0, r_snow_eaji, p_snow_eaji, s_lat,   s_lon,
     SNOW_PROJ, SNOW_EXT, '(a)', 'MAM Snow Depth  ->  JA EAJI', 'snow'),
    (0, 1, r_snow_ze,   p_snow_ze,   s_lat,   s_lon,
     SNOW_PROJ, SNOW_EXT, '(b)', 'MAM Snow Depth  ->  JA ZE',   'snow'),
    (1, 0, r_sst_eaji,  p_sst_eaji,  sst_lat, sst_lon,
     SST_PROJ,  None,     '(c)', 'MAM SST  ->  JA EAJI',         'sst'),
    (1, 1, r_sst_ze,    p_sst_ze,    sst_lat, sst_lon,
     SST_PROJ,  None,     '(d)', 'MAM SST  ->  JA ZE',           'sst'),
]

for row, col, r_map, p_map, lat, lon, proj, ext, lbl, title, kind in panels:
    ax = fig.add_subplot(gs[row, col], projection=proj)
    if ext:
        ax.set_extent(ext, crs=ccrs.PlateCarree())
    else:
        ax.set_global()

    ax.add_feature(cfeature.COASTLINE, linewidth=0.6, color='k')
    ax.add_feature(cfeature.BORDERS,   linewidth=0.3, color='gray', alpha=0.6)

    if ext:
        gl = ax.gridlines(draw_labels=True, linewidth=0.4,
                          color='gray', alpha=0.4,
                          x_inline=False, y_inline=False)
        gl.top_labels   = False
        gl.right_labels = False

    lon2d, lat2d = np.meshgrid(lon, lat)
    cs = ax.pcolormesh(lon2d, lat2d, r_map,
                       vmin=-VLIM, vmax=VLIM, cmap=CMAP,
                       transform=ccrs.PlateCarree(), shading='auto')

    sig = (p_map < ALPHA) & np.isfinite(r_map)
    if sig.any():
        ax.scatter(lon2d[sig], lat2d[sig], s=STIP, c='k',
                   alpha=0.35, transform=ccrs.PlateCarree(),
                   linewidths=0, zorder=3)

    if kind == 'snow':
        kw = dict(transform=ccrs.PlateCarree(), lw=2.0, zorder=5)
        ax.plot([60, 130, 130, 60, 60], [50, 50, 75, 75, 50],
                color='limegreen',    ls='--', **kw, label='Siberia')
        ax.plot([70, 105, 105, 70, 70], [27, 27, 40, 40, 27],
                color='orange',       ls='--', **kw, label='TP')
        ax.plot([ 0,  60,  60,  0,  0], [45, 45, 65, 65, 45],
                color='mediumpurple', ls=':',  **kw, label='W.Eurasia')
        if row == 0 and col == 0:
            ax.legend(fontsize=8, loc='lower right', framealpha=0.75)

    ax.set_title(f'{lbl}  {title}', fontsize=13, fontweight='bold', pad=5)
    cb = plt.colorbar(cs, ax=ax, orientation='horizontal',
                      pad=0.04, shrink=0.88, extend='both',
                      ticks=[-0.6, -0.4, -0.2, 0, 0.2, 0.4, 0.6])
    cb.set_label('Pearson r', fontsize=10)
    cb.ax.tick_params(labelsize=9)

fig.suptitle(
    'Spring (MAM) Predictors  ->  Summer (JA) EAJI & ZE\n'
    '(detrended 1982-2024;  dots: p < 0.05)',
    fontsize=14, fontweight='bold', y=1.01)

out1 = f'{OUT_DIR}/Fig_Spring_Predictors_CorrelationMap.png'
fig.savefig(out1, dpi=200, bbox_inches='tight')
plt.close(fig)
print(f'  Saved: {out1}', flush=True)

# ============================================================
# 8.  Figure 2: Time series + scatter + bar chart
# ============================================================
print('Plotting Figure 2...', flush=True)

fig2, axes2 = plt.subplots(2, 2, figsize=(16, 9))
fig2.subplots_adjust(hspace=0.45, wspace=0.32)

# (a) Siberia snow vs EAJI
ax    = axes2[0, 0]
sib_n = norm1d(sib_idx)
en    = norm1d(eaji_dt)
ax.fill_between(YEARS, 0, sib_n, where=sib_n >= 0, alpha=0.45, color='steelblue')
ax.fill_between(YEARS, 0, sib_n, where=sib_n < 0,  alpha=0.45, color='steelblue')
ax.plot(YEARS, en,    color='tomato',    lw=2.2, label='JA EAJI')
ax.plot(YEARS, sib_n, color='steelblue', lw=1.0, alpha=0.6, label='Siberia Snow')
r1, p1 = pearsonr_safe(sib_idx, eaji_dt)
ax.set_title(f'(a)  Siberia MAM Snow  vs  JA EAJI\nr = {r1:.2f},  p = {p1:.3f}',
             fontsize=11, fontweight='bold')
ax.axhline(0, color='gray', lw=0.8, ls=':')
ax.set_ylabel('Normalised anomaly', fontsize=10)
ax.legend(fontsize=9, loc='upper right', framealpha=0.7)
ax.set_xlim(Y0, Y1)

# (b) TP snow vs ZE
ax   = axes2[0, 1]
tp_n = norm1d(tp_idx)
zn   = norm1d(ze_dt)
ax.fill_between(YEARS, 0, tp_n, where=tp_n >= 0, alpha=0.45, color='darkorange')
ax.fill_between(YEARS, 0, tp_n, where=tp_n < 0,  alpha=0.45, color='darkorange')
ax.plot(YEARS, zn,   color='darkgreen',  lw=2.2, label='JA ZE')
ax.plot(YEARS, tp_n, color='darkorange', lw=1.0, alpha=0.6, label='TP Snow')
r2, p2 = pearsonr_safe(tp_idx, ze_dt)
ax.set_title(f'(b)  TP MAM Snow  vs  JA ZE\nr = {r2:.2f},  p = {p2:.3f}',
             fontsize=11, fontweight='bold')
ax.axhline(0, color='gray', lw=0.8, ls=':')
ax.set_ylabel('Normalised anomaly', fontsize=10)
ax.legend(fontsize=9, loc='upper right', framealpha=0.7)
ax.set_xlim(Y0, Y1)

# (c) Summary bar
ax      = axes2[1, 0]
labels  = ['Siberia\n(50-75N,60-130E)',
           'TP\n(27-40N,70-105E)',
           'W.Eurasia\n(45-65N,0-60E)']
indices = [sib_idx, tp_idx, weur_idx]
re_list, re_p = [], []
rz_list, rz_p = [], []
for idx in indices:
    r_e, p_e = pearsonr_safe(idx, eaji_dt)
    r_z, p_z = pearsonr_safe(idx, ze_dt)
    re_list.append(r_e);  re_p.append(p_e)
    rz_list.append(r_z);  rz_p.append(p_z)

x  = np.arange(len(labels))
w  = 0.35
b1 = ax.bar(x - w/2, re_list, w, color='tomato',    label='-> EAJI', alpha=0.85)
b2 = ax.bar(x + w/2, rz_list, w, color='steelblue', label='-> ZE',   alpha=0.85)

for bars, plist in [(b1, re_p), (b2, rz_p)]:
    for bar, pv in zip(bars, plist):
        if np.isfinite(pv) and pv < 0.05:
            ypos = bar.get_height() + 0.03 * np.sign(bar.get_height())
            ax.text(bar.get_x() + bar.get_width() / 2, ypos,
                    '*', ha='center', va='bottom', fontsize=14, fontweight='bold')

p95 = 0.284   # |r| at p=0.05, df=41
ax.axhline(0,    color='k',    lw=0.9)
ax.axhline( p95, color='gray', lw=1.2, ls='--', alpha=0.7, label='p<0.05 threshold')
ax.axhline(-p95, color='gray', lw=1.2, ls='--', alpha=0.7)
ax.set_xticks(x);  ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel('Pearson r  (MAM snow -> JA index)', fontsize=10)
ax.set_title('(c)  Snow Region Summary', fontsize=11, fontweight='bold')
ax.legend(fontsize=9, loc='upper right', framealpha=0.7)
ax.set_ylim(-0.80, 0.80)

# (d) Scatter: Siberia snow vs EAJI, colour by year
ax = axes2[1, 1]
m  = np.isfinite(sib_idx) & np.isfinite(eaji_dt)
sc = ax.scatter(sib_idx[m], eaji_dt[m], c=YEARS[m],
                cmap='viridis', s=50, zorder=3,
                edgecolors='k', linewidths=0.4)
sl, ic, r3, p3, _ = stats.linregress(sib_idx[m], eaji_dt[m])
xfit = np.linspace(sib_idx[m].min(), sib_idx[m].max(), 50)
ax.plot(xfit, sl * xfit + ic, color='tomato', lw=2.2)
plt.colorbar(sc, ax=ax, label='Year', shrink=0.85)
ax.set_xlabel('MAM Siberia Snow Depth Anomaly (m)', fontsize=10)
ax.set_ylabel('JA EAJI  (m/s)', fontsize=10)
ax.set_title(f'(d)  Siberia Snow  vs  EAJI\nr = {r3:.2f},  p = {p3:.3f}',
             fontsize=11, fontweight='bold')
ax.axhline(0, color='gray', lw=0.8, ls=':')
ax.axvline(0, color='gray', lw=0.8, ls=':')

for i in np.argsort(np.abs(sib_idx[m]))[-5:]:
    ax.annotate(str(YEARS[m][i]),
                (sib_idx[m][i], eaji_dt[m][i]),
                fontsize=7.5, ha='center', va='bottom',
                xytext=(0, 4), textcoords='offset points')

fig2.suptitle(
    'MAM Snow Depth Regional Indices  vs  JA EAJI & ZE  (detrended, 1982-2024)',
    fontsize=13, fontweight='bold')

out2 = f'{OUT_DIR}/Fig_Spring_Predictors_TimeSeries.png'
fig2.savefig(out2, dpi=200, bbox_inches='tight')
plt.close(fig2)
print(f'  Saved: {out2}', flush=True)
print('All done.', flush=True)
