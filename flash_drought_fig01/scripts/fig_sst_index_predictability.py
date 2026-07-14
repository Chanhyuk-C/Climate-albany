#!/usr/bin/env python3
"""
MAM SST regional indices -> JA Jet Latitude & KJ HFD predictability.

Regions tested:
  North Atlantic:
    NA_SUB   : Subpolar gyre     40-60N, 10-60W
    NA_TROP  : Tropical N.Atl    0-20N,  0-40W
    AMO      : Full AMO region   0-65N, 10-75W
  Indian Ocean:
    IO_BASIN : Basin-wide        20S-20N, 40-110E
    IO_WEST  : W.Tropical IO     0-15N,  50-80E
    IO_TROP  : Equatorial IO     10S-10N, 60-100E

Output:
  Fig_SST_Index_CorrelationMap.png   -- MAM SST corr map with boxes
  Fig_SST_Index_Predictability.png   -- bar + scatter + time series
"""
import os
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'

import warnings; warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg')

import numpy as np
import xarray as xr
import pandas as pd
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
U_DIR    = ('/data1/ERA5/pressure_level/monthly_1.0/000.priors/v2/'
            '000.u_component_of_wind.priors')
SST_DIR  = '/data1/ERA5/single_level/monthly_1.0/sea_surface_temperature'
HFD_FILE = ('/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought/'
            '003.Heatwave_Prcp/000.data/02.For_Satellite/'
            'ERA5-land_RZ_pentad_Flash_drought_19802025.nc')
OUT_DIR  = BASE

Y0, Y1       = 1982, 2024
YEARS        = np.arange(Y0, Y1 + 1)
N            = len(YEARS)
CLIM0, CLIM1 = 1982, 2011
clim_mask    = (YEARS >= CLIM0) & (YEARS <= CLIM1)

KJ_LAT0, KJ_LAT1 = 33, 38
KJ_LON0, KJ_LON1 = 125, 145

# SST region definitions (lat0, lat1, lon0, lon1) — lon in -180~180
SST_REGIONS = {
    'NA_SUB\n(40-60N,10-60W)':   (40,  60, -60, -10),
    'NA_TROP\n(0-20N,0-40W)':    ( 0,  20, -40,   0),
    'AMO\n(0-65N,10-75W)':       ( 0,  65, -75, -10),
    'IO_BASIN\n(20S-20N,40-110E)': (-20, 20,  40, 110),
    'IO_WEST\n(0-15N,50-80E)':   ( 0,  15,  50,  80),
    'IO_TROP\n(10S-10N,60-100E)': (-10, 10,  60, 100),
}

# Box colors for map overlay
BOX_COLORS = {
    'NA_SUB':   ('royalblue',   '--'),
    'NA_TROP':  ('dodgerblue',  ':'),
    'AMO':      ('navy',        '-.'),
    'IO_BASIN': ('tomato',      '--'),
    'IO_WEST':  ('orangered',   ':'),
    'IO_TROP':  ('darkred',     '-.'),
}

# ============================================================
# Helpers
# ============================================================
def detrend_1d(yr, v):
    m = np.isfinite(v)
    if m.sum() < 3:
        return v.copy()
    sl, ic, *_ = stats.linregress(yr[m], v[m])
    return v - (sl * yr + ic)

def detrend_2d(yr, field):
    sh       = field.shape
    f        = field.reshape(len(yr), -1).astype(float)
    yr_dm    = yr - yr.mean()
    yr_var   = np.sum(yr_dm ** 2)
    col_mean = np.nanmean(f, axis=0)
    col_mean = np.where(np.isfinite(col_mean), col_mean, 0.0)
    f_dm     = f - col_mean[np.newaxis]
    f_dm[np.isnan(f)] = np.nan
    slopes   = np.nansum(yr_dm[:, np.newaxis] * f_dm, axis=0) / yr_var
    result   = f_dm - slopes[np.newaxis] * yr_dm[:, np.newaxis]
    result[np.isnan(f)] = np.nan
    return result.reshape(sh)

def corr_map_fast(field_dt, target_dt):
    sh    = field_dt.shape
    f     = field_dt.reshape(len(target_dt), -1).astype(float)
    t     = target_dt.astype(float)
    mt    = np.isfinite(t)
    f     = f[mt];  t = t[mt]
    n_eff = int(mt.sum()) - 2
    if n_eff < 3:
        return np.full(sh[1:], np.nan), np.full(sh[1:], np.nan)
    t_dm     = t - t.mean()
    col_mean = np.nanmean(f, axis=0)
    col_mean = np.where(np.isfinite(col_mean), col_mean, 0.0)
    f_dm     = f - col_mean[np.newaxis]
    num      = np.nansum(f_dm * t_dm[:, np.newaxis], axis=0)
    var_f    = np.nansum(f_dm ** 2, axis=0)
    denom    = np.sqrt(var_f * np.sum(t_dm ** 2))
    r_flat   = np.where(denom > 1e-10, num / denom, np.nan)
    t_stat   = r_flat * np.sqrt(n_eff / np.maximum(1 - r_flat ** 2, 1e-10))
    p_flat   = 2 * t_dist.sf(np.abs(t_stat), n_eff)
    return r_flat.reshape(sh[1:]), p_flat.reshape(sh[1:])

def region_mean_sst(field, lat, lon, la0, la1, lo0, lo1):
    """Latitude-weighted regional mean; lon in -180~180."""
    lm  = (lat >= la0) & (lat <= la1)
    lnm = (lon >= lo0) & (lon <= lo1)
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
# 1.  Jet Latitude (JA, detrended)
# ============================================================
print('Computing EA Jet Latitude (JA)...', flush=True)
jet_lat = np.full(N, np.nan)
for ki, y in enumerate(YEARS):
    u_ja = [];  lat_ref = None
    for mo in [7, 8]:
        fp = f'{U_DIR}/ERA5m_{y}{mo:02d}.nc'
        if not os.path.exists(fp): continue
        ds   = xr.open_dataset(fp)
        u200 = ds['u'].sel(level=200).squeeze().load()
        lat  = u200.latitude.values;  lon = u200.longitude.values
        elon = (lon >= 120) & (lon <= 150)
        u_ja.append(u200.values[:, elon].mean(axis=1))
        if lat_ref is None: lat_ref = lat
        ds.close()
    if u_ja:
        u_mean = np.mean(u_ja, axis=0)
        band   = (lat_ref >= 15) & (lat_ref <= 70)
        jet_lat[ki] = lat_ref[band][np.argmax(u_mean[band])]
    if ki % 10 == 0: print(f'  Jet {y}...', flush=True)
jet_lat_dt = detrend_1d(YEARS.astype(float), jet_lat)
print(f'  Jet Lat mean={np.nanmean(jet_lat):.1f}N  std={np.nanstd(jet_lat):.1f}', flush=True)

# ============================================================
# 2.  KJ HFD frequency (JA, detrended)
# ============================================================
print('Computing KJ HFD frequency (JA)...', flush=True)
with xr.open_dataset(HFD_FILE) as ds:
    hfd     = ds['HFD']
    hfd_lat = hfd.lat.values;  hfd_lon = hfd.lon.values
    times   = pd.DatetimeIndex(hfd.time.values)
    lm  = (hfd_lat >= KJ_LAT0) & (hfd_lat <= KJ_LAT1)
    lnm = (hfd_lon >= KJ_LON0) & (hfd_lon <= KJ_LON1)
    hfd_kj  = hfd[:, lm, :][:, :, lnm].values.astype(float)
    lat_kj  = hfd_lat[lm]
land_mask = np.nanmean(hfd_kj, axis=0) > 0
wt_kj     = np.cos(np.deg2rad(lat_kj))
hfd_kj_freq = np.full(N, np.nan)
for ki, y in enumerate(YEARS):
    ja = (times.year == y) & (times.month.isin([7, 8]))
    if ja.sum() == 0: continue
    sub = hfd_kj[ja].copy(); sub[:, ~land_mask] = np.nan
    freq = np.nanmean(sub, axis=0)
    m2d  = np.isfinite(freq) & land_mask
    if m2d.any():
        wt2d = np.broadcast_to(wt_kj[:, np.newaxis], freq.shape)
        hfd_kj_freq[ki] = np.average(freq[m2d], weights=wt2d[m2d])
hfd_kj_dt = detrend_1d(YEARS.astype(float), hfd_kj_freq)
print(f'  KJ HFD mean={np.nanmean(hfd_kj_freq)*100:.1f}%', flush=True)

# ============================================================
# 3.  Spring (MAM) SST anomaly + detrend
# ============================================================
print('Loading MAM SST...', flush=True)
ds0     = xr.open_dataset(f'{SST_DIR}/ERA5m_{Y0}03.nc')
sst_lat = ds0['sst'].squeeze().latitude.values   # 90->-90
sst_lon = ds0['sst'].squeeze().longitude.values  # 0->359
ds0.close()

# Convert lon to -180~180 for region masking
sst_lon180 = np.where(sst_lon > 180, sst_lon - 360, sst_lon)

sst_mam = np.full((N, len(sst_lat), len(sst_lon)), np.nan, dtype='float32')
for ki, y in enumerate(YEARS):
    mo_data = []
    for mo in [3, 4, 5]:
        fp = f'{SST_DIR}/ERA5m_{y}{mo:02d}.nc'
        if not os.path.exists(fp): continue
        ds = xr.open_dataset(fp)
        mo_data.append(ds['sst'].squeeze().values.astype('float32'))
        ds.close()
    if mo_data:
        sst_mam[ki] = np.nanmean(mo_data, axis=0)
    if ki % 10 == 0: print(f'  SST {y}...', flush=True)

sst_clim = np.nanmean(sst_mam[clim_mask], axis=0)
sst_anom = sst_mam.astype(float) - sst_clim[np.newaxis]
sst_dt   = detrend_2d(YEARS.astype(float), sst_anom)
print('  SST done.', flush=True)

# ============================================================
# 4.  SST correlation maps (MAM -> JA Jet Lat and KJ HFD)
# ============================================================
print('Computing SST correlation maps...', flush=True)
r_sst_jl,  p_sst_jl  = corr_map_fast(sst_dt, jet_lat_dt)
r_sst_hfd, p_sst_hfd = corr_map_fast(sst_dt, hfd_kj_dt)
print('  Done.', flush=True)

# ============================================================
# 5.  Regional SST indices
# ============================================================
sst_idx = {}
for nm, (la0, la1, lo0, lo1) in SST_REGIONS.items():
    sst_idx[nm] = region_mean_sst(sst_dt, sst_lat, sst_lon180, la0, la1, lo0, lo1)

# ============================================================
# 6.  Correlation summary
# ============================================================
print('\n===== MAM SST Region Correlation Summary =====', flush=True)
print(f'{"Region":30s}  {"->JetLat r":>10}  {"p":>8}  {"->KJ_HFD r":>10}  {"p":>8}', flush=True)
rjl_all, rh_all, pjl_all, ph_all, short_names = [], [], [], [], []
for nm, idx in sst_idx.items():
    r1, p1 = pearsonr_safe(idx, jet_lat_dt)
    r2, p2 = pearsonr_safe(idx, hfd_kj_dt)
    s1 = '*' if (np.isfinite(p1) and p1 < 0.05) else ' '
    s2 = '*' if (np.isfinite(p2) and p2 < 0.05) else ' '
    short = nm.split('\n')[0]
    print(f'{short:30s}  {r1:>+.3f}{s1}      {p1:>7.4f}  {r2:>+.3f}{s2}      {p2:>7.4f}', flush=True)
    rjl_all.append(r1); rh_all.append(r2)
    pjl_all.append(p1); ph_all.append(p2)
    short_names.append(short)

# ============================================================
# 7.  Figure 1: SST correlation maps with region boxes
# ============================================================
print('\nPlotting Figure 1 (SST correlation maps)...', flush=True)

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'axes.linewidth': 1.2,
    'axes.titlesize': 13, 'axes.labelsize': 11,
    'xtick.labelsize': 10, 'ytick.labelsize': 10,
    'savefig.facecolor': 'white',
})

CMAP  = 'RdBu_r';  VLIM = 0.65;  ALPHA = 0.05;  STIP = 1.8
lon2d, lat2d = np.meshgrid(sst_lon180, sst_lat)

fig = plt.figure(figsize=(17, 11))
gs  = gridspec.GridSpec(1, 2, figure=fig, hspace=0.10, wspace=0.08)
PROJ = ccrs.Robinson(central_longitude=180)

for col, (r_map, p_map, lbl, title) in enumerate([
        (r_sst_jl,  p_sst_jl,  '(a)', 'MAM SST  ->  JA EA Jet Latitude'),
        (r_sst_hfd, p_sst_hfd, '(b)', 'MAM SST  ->  JA KJ HFD Frequency')]):

    ax = fig.add_subplot(gs[0, col], projection=PROJ)
    ax.set_global()
    ax.add_feature(cfeature.COASTLINE, linewidth=0.6, color='k')
    ax.add_feature(cfeature.BORDERS,   linewidth=0.3, color='gray', alpha=0.5)

    cs = ax.pcolormesh(lon2d, lat2d, r_map, vmin=-VLIM, vmax=VLIM,
                       cmap=CMAP, transform=ccrs.PlateCarree(), shading='auto')

    sig = (p_map < ALPHA) & np.isfinite(r_map)
    if sig.any():
        ax.scatter(lon2d[sig], lat2d[sig], s=STIP, c='k', alpha=0.3,
                   transform=ccrs.PlateCarree(), linewidths=0, zorder=3)

    # Draw region boxes
    for nm, (la0, la1, lo0, lo1) in SST_REGIONS.items():
        key   = nm.split('\n')[0]
        color, ls = BOX_COLORS[key]
        lons_box = [lo0, lo1, lo1, lo0, lo0]
        lats_box = [la0, la0, la1, la1, la0]
        ax.plot(lons_box, lats_box, transform=ccrs.PlateCarree(),
                color=color, lw=2.0, ls=ls, zorder=5, label=key)

    if col == 0:
        ax.legend(fontsize=8, loc='lower left', framealpha=0.8,
                  bbox_to_anchor=(0.0, -0.12), ncol=3)

    ax.set_title(f'{lbl}  {title}', fontsize=13, fontweight='bold', pad=5)
    cb = plt.colorbar(cs, ax=ax, orientation='horizontal', pad=0.04,
                      shrink=0.88, extend='both',
                      ticks=[-0.6, -0.4, -0.2, 0, 0.2, 0.4, 0.6])
    cb.set_label('Pearson r', fontsize=10);  cb.ax.tick_params(labelsize=9)

fig.suptitle('Spring (MAM) SST  ->  JA EA Jet Latitude & Korea-Japan HFD\n'
             '(detrended 1982-2024;  dots: p < 0.05)',
             fontsize=14, fontweight='bold', y=1.02)
out1 = f'{OUT_DIR}/Fig_SST_Index_CorrelationMap.png'
fig.savefig(out1, dpi=200, bbox_inches='tight')
plt.close(fig)
print(f'  Saved: {out1}', flush=True)

# ============================================================
# 8.  Figure 2: 3-panel predictability chain
#     (a) Bar: all regions -> jet_lat and KJ HFD
#     (b) Scatter: best SST index -> jet_lat (+ regression)
#     (c) Predictability chain: SST -> jet_lat -> HFD
# ============================================================
print('Plotting Figure 2 (predictability chain)...', flush=True)

# Find best predictor for jet_lat (largest |r|)
best_jl_idx = int(np.nanargmax(np.abs(rjl_all)))
best_hfd_idx = int(np.nanargmax(np.abs(rh_all)))
best_jl_nm  = short_names[best_jl_idx]
best_hfd_nm = short_names[best_hfd_idx]
best_jl_ts  = list(sst_idx.values())[best_jl_idx]

fig2 = plt.figure(figsize=(18, 14))
gs2  = gridspec.GridSpec(2, 2, figure=fig2, hspace=0.45, wspace=0.32)

# (a) Summary bar
ax = fig2.add_subplot(gs2[0, :])
x  = np.arange(len(short_names));  w = 0.35
b1 = ax.bar(x - w/2, rjl_all, w, color='steelblue',  label='-> EA Jet Lat', alpha=0.85)
b2 = ax.bar(x + w/2, rh_all,  w, color='sandybrown', label='-> KJ HFD',     alpha=0.85)
p95 = 0.284
for bars, plist in [(b1, pjl_all), (b2, ph_all)]:
    for bar, pv in zip(bars, plist):
        if np.isfinite(pv) and pv < 0.05:
            ypos = bar.get_height() + 0.025 * np.sign(bar.get_height() or 1)
            ax.text(bar.get_x() + bar.get_width() / 2, ypos,
                    '*', ha='center', va='bottom', fontsize=14, fontweight='bold')
ax.axhline(0,    color='k',    lw=0.9)
ax.axhline( p95, color='gray', lw=1.2, ls='--', alpha=0.7, label='p<0.05 (|r|=0.284)')
ax.axhline(-p95, color='gray', lw=1.2, ls='--', alpha=0.7)
ax.set_xticks(x);  ax.set_xticklabels(short_names, fontsize=10)
ax.set_ylabel('Pearson r  (MAM SST -> JA index)', fontsize=11)
ax.set_title('(a)  MAM SST Regional Indices  ->  JA EA Jet Lat & KJ HFD\n'
             '(detrended 1982-2024;  *: p < 0.05)',
             fontsize=12, fontweight='bold')
ax.legend(fontsize=10, framealpha=0.75);  ax.set_ylim(-0.75, 0.75)

# (b) Scatter: best SST for jet_lat -> jet_lat
ax = fig2.add_subplot(gs2[1, 0])
m  = np.isfinite(best_jl_ts) & np.isfinite(jet_lat)
sc = ax.scatter(best_jl_ts[m], jet_lat[m], c=YEARS[m],
                cmap='viridis', s=55, zorder=3, edgecolors='k', linewidths=0.4)
sl, ic, r_sc, p_sc, _ = stats.linregress(best_jl_ts[m], jet_lat[m])
xfit = np.linspace(best_jl_ts[m].min(), best_jl_ts[m].max(), 50)
ax.plot(xfit, sl * xfit + ic, color='tomato', lw=2.2)
plt.colorbar(sc, ax=ax, label='Year', shrink=0.85)
ax.set_xlabel(f'MAM {best_jl_nm} SST Anomaly (K)', fontsize=10)
ax.set_ylabel('JA EA Jet Latitude (deg N)', fontsize=10)
ax.set_title(f'(b)  {best_jl_nm} (MAM)  ->  Jet Lat (JA)\n'
             f'r = {r_sc:.2f},  p = {p_sc:.3f}',
             fontsize=11, fontweight='bold')
ax.axhline(np.nanmean(jet_lat), color='gray', lw=0.8, ls=':')
ax.axvline(0, color='gray', lw=0.8, ls=':')
for i in np.argsort(np.abs(best_jl_ts[m]))[-5:]:
    ax.annotate(str(YEARS[m][i]), (best_jl_ts[m][i], jet_lat[m][i]),
                fontsize=7.5, ha='center', va='bottom',
                xytext=(0, 4), textcoords='offset points')

# (c) Predictability chain time series:
#     MAM best SST / JA jet_lat / JA KJ HFD (all normalised)
ax = fig2.add_subplot(gs2[1, 1])
r_jl_hfd, p_jl_hfd = pearsonr_safe(jet_lat_dt, hfd_kj_dt)
ln1, = ax.plot(YEARS, norm1d(best_jl_ts),   color='steelblue', lw=2.0,
               label=f'MAM {best_jl_nm} SST')
ln2, = ax.plot(YEARS, norm1d(jet_lat_dt),   color='darkorange', lw=2.0, ls='--',
               label=f'JA Jet Lat  (r={rjl_all[best_jl_idx]:.2f})')
ln3, = ax.plot(YEARS, norm1d(hfd_kj_dt),   color='tomato',    lw=2.0, ls=':',
               label=f'JA KJ HFD   (r_chain={p_jl_hfd:.3f})')
ax.axhline(0, color='gray', lw=0.8, ls=':');  ax.set_xlim(Y0, Y1)
ax.set_ylabel('Normalised anomaly', fontsize=10)
ax.set_xlabel('Year', fontsize=10)
ax.set_title(f'(c)  Predictability Chain\n'
             f'MAM SST -> JA Jet Lat -> JA KJ HFD',
             fontsize=11, fontweight='bold')
ax.legend(fontsize=9, loc='upper right', framealpha=0.75)

# Add r values as text annotation for the chain
r_sst_jl_best = rjl_all[best_jl_idx]
r_jl_hfd_v, p_jl_hfd_v = pearsonr_safe(jet_lat_dt, hfd_kj_dt)
ax.text(0.02, 0.04,
        f'SST->JetLat: r={r_sst_jl_best:.2f}\n'
        f'JetLat->HFD: r={r_jl_hfd_v:.2f} (p={p_jl_hfd_v:.3f})',
        transform=ax.transAxes, fontsize=9,
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))

fig2.suptitle('MAM SST -> JA Jet Latitude -> KJ HFD  Predictability Chain\n'
              '(detrended 1982-2024)',
              fontsize=13, fontweight='bold')
out2 = f'{OUT_DIR}/Fig_SST_Index_Predictability.png'
fig2.savefig(out2, dpi=200, bbox_inches='tight')
plt.close(fig2)
print(f'  Saved: {out2}', flush=True)
print('All done.', flush=True)
