#!/usr/bin/env python3
"""
Global spring SST correlation with summer ZE and EAJI.

Computes Pearson r between detrended spring SST (MAM / AM / AMJ)
and summer (JA) ZE / EAJI for each grid point.
Significance: p < 0.05 (two-tailed t-test, stippling).

Output: Fig_SST_lead_ZE_EAJI_global_spring.pdf/png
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
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# =============================================================================
# Paths / config
# =============================================================================
CACHE_Z  = ('/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought/'
             '004.Teleconnection/figure01/EastAsia/true_vertical_overlap/'
             'FINAL_QUALITY/tmp/Fig2_robust_z_metrics.npz')
U_DIR    = ('/data1/ERA5/pressure_level/monthly_1.0/000.priors/'
            'v2/000.u_component_of_wind.priors')
SST_DIR  = '/data1/ERA5/single_level/monthly_1.0/sea_surface_temperature'
OUT_DIR  = ('/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought/'
             '004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY')

Y0, Y1        = 1982, 2024
CLIM0, CLIM1  = 1982, 2011
YEARS         = np.arange(Y0, Y1 + 1)
N             = len(YEARS)

SEASONS = {
    'MAM': [3, 4, 5],
    'AM':  [4, 5],
    'AMJ': [4, 5, 6],
}

plt.rcParams.update({
    'font.family':       'DejaVu Sans',
    'axes.linewidth':    1.2,
    'axes.titlesize':    16,
    'axes.labelsize':    14,
    'xtick.labelsize':   13,
    'ytick.labelsize':   13,
    'savefig.facecolor': 'white',
})

# =============================================================================
# 1. Compute ZE (JA mean) from cached z200/z500
# =============================================================================
print('Computing ZE...', flush=True)
d = np.load(CACHE_Z)
lats_z = d['lats']; lons_z = d['lons']
z200   = d['z200'];  z500  = d['z500']   # (44, 56, 220): 1982-2025

ze_all = np.full(44, np.nan)
for i in range(44):
    lat_ze = (lats_z >= 25) & (lats_z <= 35)
    sah_e = [float(lons_z[np.where(row >= 12480)[0][-1]])
             for row in z200[i, lat_ze] if (row >= 12480).any()]
    wnp_w = []
    for row in z500[i, lat_ze]:
        idx = np.where((row >= 5860) & (lons_z >= 100))[0]
        if len(idx):
            wnp_w.append(float(lons_z[idx[0]]))
    ze_all[i] = (np.mean(sah_e) - np.mean(wnp_w)) if sah_e and wnp_w else np.nan

ze = ze_all[:N]    # 1982-2024
print(f'  ZE valid: {np.sum(np.isfinite(ze))}/{N}', flush=True)

# =============================================================================
# 2. Compute EAJI (JA mean U200)
# =============================================================================
print('Computing EAJI...', flush=True)
eaji = np.full(N, np.nan)
for ki, y in enumerate(YEARS):
    vals = []
    for mo in [7, 8]:
        fpath = f'{U_DIR}/ERA5m_{y}{mo:02d}.nc'
        if not os.path.exists(fpath):
            continue
        ds = xr.open_dataset(fpath)
        u200 = ds['u'].sel(level=200).squeeze().load()
        lat = u200.latitude.values; lon = u200.longitude.values
        eaji_lon = (lon >= 120) & (lon <= 150)
        n_box = (lat >= 40) & (lat <= 50)
        s_box = (lat >= 30) & (lat <= 40)
        un = u200.values[n_box][:, eaji_lon].mean(axis=1)
        us = u200.values[s_box][:, eaji_lon].mean(axis=1)
        wt_n = np.cos(np.deg2rad(lat[n_box]))
        wt_s = np.cos(np.deg2rad(lat[s_box]))
        vals.append(np.average(un, weights=wt_n) - np.average(us, weights=wt_s))
        ds.close()
    if vals:
        eaji[ki] = np.mean(vals)
    if ki % 10 == 0:
        print(f'  EAJI {y}...', flush=True)
print(f'  EAJI valid: {np.sum(np.isfinite(eaji))}/{N}', flush=True)

# =============================================================================
# 3. Load global SST and compute seasonal anomalies
# =============================================================================
print('Loading SST...', flush=True)
ds0 = xr.open_dataset(f'{SST_DIR}/ERA5m_{Y0}03.nc')
sst0    = ds0['sst'].squeeze()
sst_lat = sst0.latitude.values   # 181, 90 → -90
sst_lon = sst0.longitude.values   # 360, 0 → 359
ds0.close()
nlat, nlon = len(sst_lat), len(sst_lon)

all_months = sorted({m for v in SEASONS.values() for m in v})   # [3,4,5,6]
mo_idx     = {m: i for i, m in enumerate(all_months)}
sst_raw    = np.full((N, len(all_months), nlat, nlon), np.nan, dtype='float32')

for ki, y in enumerate(YEARS):
    for mo in all_months:
        fpath = f'{SST_DIR}/ERA5m_{y}{mo:02d}.nc'
        if not os.path.exists(fpath):
            continue
        ds = xr.open_dataset(fpath)
        sst_raw[ki, mo_idx[mo]] = ds['sst'].squeeze().values.astype('float32')
        ds.close()
    if ki % 10 == 0:
        print(f'  SST {y}...', flush=True)

clim_mask = (YEARS >= CLIM0) & (YEARS <= CLIM1)
sst_clim  = np.nanmean(sst_raw[clim_mask], axis=0)   # (4, nlat, nlon)
sst_anom  = sst_raw - sst_clim[np.newaxis]

sst_season = {}
for sname, months in SEASONS.items():
    idxs = [mo_idx[m] for m in months]
    sst_season[sname] = np.nanmean(sst_anom[:, idxs], axis=1)   # (N, nlat, nlon)

# =============================================================================
# 4. Detrend helper
# =============================================================================
def detrend(yr, v):
    m = np.isfinite(v)
    if m.sum() < 3:
        return v.copy()
    sl, ic, *_ = stats.linregress(yr[m], v[m])
    return v - (sl * yr + ic)

# =============================================================================
# 5. Vectorised Pearson correlation
# =============================================================================
print('Computing correlations...', flush=True)
INDICES = {'ZE': ze, 'EAJI': eaji}
results = {}

for iname, idx_ts in INDICES.items():
    results[iname] = {}
    idx_dt = detrend(YEARS.astype(float), idx_ts)
    good_i = np.isfinite(idx_dt)
    x_all  = idx_dt[good_i]

    for sname, sst_arr in sst_season.items():
        r_map = np.full((nlat, nlon), np.nan, 'float32')
        p_map = np.full((nlat, nlon), np.nan, 'float32')

        sst_flat = sst_arr.reshape(N, -1).astype('float64')

        for j in range(sst_flat.shape[1]):
            v = sst_flat[:, j]
            if np.isfinite(v).sum() < 5:
                continue
            v_dt = detrend(YEARS.astype(float), v)
            both = good_i & np.isfinite(v_dt)
            if both.sum() < 10:
                continue
            r, p = stats.pearsonr(idx_dt[both], v_dt[both])
            lat_i, lon_j = divmod(j, nlon)
            r_map[lat_i, lon_j] = float(r)
            p_map[lat_i, lon_j] = float(p)

        results[iname][sname] = (r_map, p_map)
        nsig = int(np.sum(np.isfinite(p_map) & (p_map < 0.05)))
        print(f'  {iname} x {sname}: n_sig={nsig}', flush=True)

# =============================================================================
# 6. Plot 2 x 3 global maps
# =============================================================================
print('Plotting...', flush=True)
PROJ = ccrs.Robinson()
PC   = ccrs.PlateCarree()
VLIM = 0.55
CMAP = plt.cm.RdBu_r

# Reorder lons to -180→180 for Robinson
lon_plot = sst_lon.copy()
lon_plot[lon_plot > 180] -= 360
order      = np.argsort(lon_plot)
lon_plot_s = lon_plot[order]

season_labels = {
    'MAM': 'MAM  (Mar–May)',
    'AM':  'AM  (Apr–May)',
    'AMJ': 'AMJ  (Apr–Jun)',
}
idx_labels = {
    'ZE':   'ZE (SAH−WNPSH\nzonal extent)',
    'EAJI': 'EAJI\n(EA Jet Index)',
}

fig, axes = plt.subplots(
    2, 3, figsize=(22, 11),
    subplot_kw={'projection': PROJ})
fig.subplots_adjust(left=0.05, right=0.97, top=0.90, bottom=0.10,
                    hspace=0.06, wspace=0.04)

im_last = None
for row, iname in enumerate(['ZE', 'EAJI']):
    for col, sname in enumerate(['MAM', 'AM', 'AMJ']):
        ax  = axes[row, col]
        r_map, p_map = results[iname][sname]
        r_plot = r_map[:, order]
        p_plot = p_map[:, order]

        im = ax.pcolormesh(
            lon_plot_s, sst_lat, r_plot,
            transform=PC, cmap=CMAP, vmin=-VLIM, vmax=VLIM,
            shading='auto', rasterized=True)
        im_last = im

        # p < 0.05 stippling
        sig = (np.isfinite(p_plot) & (p_plot < 0.05)).astype(float)
        ax.contourf(lon_plot_s, sst_lat, sig,
                    levels=[0.5, 1.5], hatches=['....'],
                    colors='none', transform=PC)

        ax.set_extent([-180, 180, -60, 90], crs=PC)
        ax.add_feature(cfeature.LAND,      facecolor='#EDECE8', zorder=0)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.6, color='#333333')
        ax.add_feature(cfeature.BORDERS,   linewidth=0.3, color='#777777')

        if row == 0:
            ax.set_title(season_labels[sname], fontsize=16, fontweight='bold', pad=6)

        if col == 0:
            ax.text(-0.03, 0.5, idx_labels[iname],
                    transform=ax.transAxes, fontsize=15, fontweight='bold',
                    rotation=90, va='center', ha='right')

        nsig = int(np.sum(np.isfinite(p_plot) & (p_plot < 0.05)))
        ax.text(0.99, 0.03, f'n_sig={nsig}',
                transform=ax.transAxes, fontsize=12, ha='right', va='bottom',
                bbox=dict(facecolor='white', alpha=0.75, edgecolor='none', pad=2))

# Colorbar
cbar_ax = fig.add_axes([0.20, 0.05, 0.60, 0.025])
cbar    = fig.colorbar(im_last, cax=cbar_ax, orientation='horizontal', extend='both')
cbar.set_label('Pearson r  (detrended spring SST vs JA index)', fontsize=15)
cbar.ax.tick_params(labelsize=14)

fig.suptitle('Preceding spring SST correlation with summer (JA) ZE and EAJI  |  1982–2024  |  dots: p < 0.05',
             fontsize=17, fontweight='bold', y=0.97)

for ext in ('pdf', 'png'):
    out = f'{OUT_DIR}/Fig_SST_lead_ZE_EAJI_global_spring.{ext}'
    fig.savefig(out, dpi=250, bbox_inches='tight')
    print(f'Saved: {out}', flush=True)
plt.close()

print('[DONE]', flush=True)
