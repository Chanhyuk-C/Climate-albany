#!/usr/bin/env python3
"""
(1) Arctic spring sea ice concentration correlation with summer ZE / EAJI
(2) Atlantic spring SST correlation with summer ZE / EAJI

Seasons: MAM, AM, AMJ
Output: Fig_SeaIce_Atlantic_ZE_EAJI.pdf/png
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
import matplotlib.gridspec as gridspec
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# =============================================================================
# Paths
# =============================================================================
CACHE_Z = ('/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought/'
           '004.Teleconnection/figure01/EastAsia/true_vertical_overlap/'
           'FINAL_QUALITY/tmp/Fig2_robust_z_metrics.npz')
U_DIR   = ('/data1/ERA5/pressure_level/monthly_1.0/000.priors/'
           'v2/000.u_component_of_wind.priors')
SST_DIR = '/data1/ERA5/single_level/monthly_1.0/sea_surface_temperature'
SIC_DIR = '/data1/ERA5/single_level/monthly_1.0/sea_ice_cover'
OUT_DIR = ('/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought/'
           '004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY')

Y0, Y1       = 1982, 2024
CLIM0, CLIM1 = 1982, 2011
YEARS        = np.arange(Y0, Y1 + 1)
N            = len(YEARS)

SEASONS = {'MAM': [3,4,5], 'AM': [4,5], 'AMJ': [4,5,6]}

plt.rcParams.update({
    'font.family':       'DejaVu Sans',
    'axes.linewidth':    1.2,
    'axes.titlesize':    15,
    'axes.labelsize':    13,
    'xtick.labelsize':   12,
    'ytick.labelsize':   12,
    'savefig.facecolor': 'white',
})

# =============================================================================
# Detrend helper
# =============================================================================
def detrend(yr, v):
    m = np.isfinite(v)
    if m.sum() < 3:
        return v.copy()
    sl, ic, *_ = stats.linregress(yr[m], v[m])
    return v - (sl * yr + ic)

# =============================================================================
# 1. ZE from cache
# =============================================================================
print('Computing ZE...', flush=True)
d = np.load(CACHE_Z)
lats_z = d['lats']; lons_z = d['lons']
z200 = d['z200'];   z500 = d['z500']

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
ze = ze_all[:N]
print(f'  ZE valid: {np.sum(np.isfinite(ze))}/{N}', flush=True)

# =============================================================================
# 2. EAJI from monthly U200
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
        vals.append(np.average(un, weights=np.cos(np.deg2rad(lat[n_box])))
                    - np.average(us, weights=np.cos(np.deg2rad(lat[s_box]))))
        ds.close()
    if vals:
        eaji[ki] = np.mean(vals)
print(f'  EAJI valid: {np.sum(np.isfinite(eaji))}/{N}', flush=True)

INDICES = {'ZE': ze, 'EAJI': eaji}
yr = YEARS.astype(float)

# =============================================================================
# 3. Grid info from first SST file
# =============================================================================
ds0 = xr.open_dataset(f'{SST_DIR}/ERA5m_{Y0}03.nc')
sst0    = ds0['sst'].squeeze()
glat    = sst0.latitude.values   # 181, 90→-90
glon    = sst0.longitude.values  # 360, 0→359
ds0.close()
nlat, nlon = len(glat), len(glon)

# Lon conversion for plotting
lon_plot = glon.copy()
lon_plot[lon_plot > 180] -= 360
order = np.argsort(lon_plot)
lon_s = lon_plot[order]

# =============================================================================
# 4. Load SST and SIC seasonal anomalies
# =============================================================================
def load_seasonal_anom(var_dir, varname, months_dict, clim_mask):
    all_mo = sorted({m for v in months_dict.values() for m in v})
    mo_i   = {m: i for i, m in enumerate(all_mo)}
    raw    = np.full((N, len(all_mo), nlat, nlon), np.nan, dtype='float32')
    for ki, y in enumerate(YEARS):
        for mo in all_mo:
            fp = f'{var_dir}/ERA5m_{y}{mo:02d}.nc'
            if not os.path.exists(fp):
                continue
            ds = xr.open_dataset(fp)
            raw[ki, mo_i[mo]] = ds[varname].squeeze().values.astype('float32')
            ds.close()
        if ki % 10 == 0:
            print(f'    {varname} {y}...', flush=True)
    clim = np.nanmean(raw[clim_mask], axis=0)
    anom = raw - clim[np.newaxis]
    seas = {}
    for sname, months in months_dict.items():
        idxs = [mo_i[m] for m in months]
        seas[sname] = np.nanmean(anom[:, idxs], axis=1)
    return seas

clim_mask = (YEARS >= CLIM0) & (YEARS <= CLIM1)

print('Loading SST...', flush=True)
sst_seas = load_seasonal_anom(SST_DIR, 'sst', SEASONS, clim_mask)

print('Loading Sea Ice...', flush=True)
sic_seas = load_seasonal_anom(SIC_DIR, 'siconc', SEASONS, clim_mask)

# =============================================================================
# 5. Correlation function (vectorised)
# =============================================================================
def corr_map(idx_ts, field_seas):
    """Returns {season: (r_map, p_map)}"""
    idx_dt   = detrend(yr, idx_ts)
    good_i   = np.isfinite(idx_dt)
    results  = {}
    for sname, arr in field_seas.items():
        r_map = np.full((nlat, nlon), np.nan, 'float32')
        p_map = np.full((nlat, nlon), np.nan, 'float32')
        flat  = arr.reshape(N, -1).astype('float64')
        for j in range(flat.shape[1]):
            v = flat[:, j]
            if np.isfinite(v).sum() < 5:
                continue
            v_dt = detrend(yr, v)
            both = good_i & np.isfinite(v_dt)
            if both.sum() < 10:
                continue
            r, p = stats.pearsonr(idx_dt[both], v_dt[both])
            li, lj = divmod(j, nlon)
            r_map[li, lj] = float(r)
            p_map[li, lj] = float(p)
        nsig = int(np.sum(np.isfinite(p_map) & (p_map < 0.05)))
        print(f'    {sname}: n_sig={nsig}', flush=True)
        results[sname] = (r_map, p_map)
    return results

print('Correlating ZE vs SST...', flush=True)
ze_sst  = corr_map(ze,   sst_seas)
print('Correlating EAJI vs SST...', flush=True)
eaji_sst = corr_map(eaji, sst_seas)
print('Correlating ZE vs SIC...', flush=True)
ze_sic   = corr_map(ze,   sic_seas)
print('Correlating EAJI vs SIC...', flush=True)
eaji_sic = corr_map(eaji, sic_seas)

# =============================================================================
# 6. Print summary table
# =============================================================================
print('\n=== Significant cells (p<0.05) ===')
for sname in SEASONS:
    rm, pm = ze_sst[sname]
    n = int(np.sum(np.isfinite(pm) & (pm < 0.05)))
    print(f'  ZE   × {sname} SST : {n:5d}')
for sname in SEASONS:
    rm, pm = eaji_sst[sname]
    n = int(np.sum(np.isfinite(pm) & (pm < 0.05)))
    print(f'  EAJI × {sname} SST : {n:5d}')
for sname in SEASONS:
    rm, pm = ze_sic[sname]
    n = int(np.sum(np.isfinite(pm) & (pm < 0.05)))
    print(f'  ZE   × {sname} SIC : {n:5d}')
for sname in SEASONS:
    rm, pm = eaji_sic[sname]
    n = int(np.sum(np.isfinite(pm) & (pm < 0.05)))
    print(f'  EAJI × {sname} SIC : {n:5d}')

# Atlantic SST stats
print('\n=== Atlantic SST (70W-40E, 0-75N) significant cells ===')
atl_lon = ((glon >= 290) | (glon <= 40))
atl_lat = (glat >= 0) & (glat <= 75)
for sname in SEASONS:
    rm, pm = ze_sst[sname]
    nsig = int(np.sum(np.isfinite(pm[np.ix_(atl_lat, atl_lon)]) &
                      (pm[np.ix_(atl_lat, atl_lon)] < 0.05)))
    ntot = int(np.sum(np.isfinite(pm[np.ix_(atl_lat, atl_lon)])))
    print(f'  ZE   × {sname}: {nsig}/{ntot}')
for sname in SEASONS:
    rm, pm = eaji_sst[sname]
    nsig = int(np.sum(np.isfinite(pm[np.ix_(atl_lat, atl_lon)]) &
                      (pm[np.ix_(atl_lat, atl_lon)] < 0.05)))
    ntot = int(np.sum(np.isfinite(pm[np.ix_(atl_lat, atl_lon)])))
    print(f'  EAJI × {sname}: {nsig}/{ntot}')

# Arctic SIC stats
print('\n=== Arctic SIC (>60N) significant cells ===')
arc_lat = glat >= 60
for sname in SEASONS:
    rm, pm = ze_sic[sname]
    nsig = int(np.sum(np.isfinite(pm[arc_lat]) & (pm[arc_lat] < 0.05)))
    ntot = int(np.sum(np.isfinite(pm[arc_lat])))
    print(f'  ZE   × {sname}: {nsig}/{ntot}')
for sname in SEASONS:
    rm, pm = eaji_sic[sname]
    nsig = int(np.sum(np.isfinite(pm[arc_lat]) & (pm[arc_lat] < 0.05)))
    ntot = int(np.sum(np.isfinite(pm[arc_lat])))
    print(f'  EAJI × {sname}: {nsig}/{ntot}')

# =============================================================================
# 7. Figure: 4-row × 3-col
#    Row 0: ZE   × SST  (Atlantic zoom)
#    Row 1: EAJI × SST  (Atlantic zoom)
#    Row 2: ZE   × SIC  (Arctic Stereo)
#    Row 3: EAJI × SIC  (Arctic Stereo)
# =============================================================================
print('\nPlotting...', flush=True)

PC       = ccrs.PlateCarree()
ATL_PROJ = ccrs.PlateCarree()
ARC_PROJ = ccrs.NorthPolarStereo()
VLIM_SST = 0.55
VLIM_SIC = 0.55
CMAP     = plt.cm.RdBu_r
snames   = ['MAM', 'AM', 'AMJ']
s_labels = {'MAM': 'MAM (Mar–May)', 'AM': 'AM (Apr–May)', 'AMJ': 'AMJ (Apr–Jun)'}

fig = plt.figure(figsize=(22, 20))
gs  = gridspec.GridSpec(
    4, 3, figure=fig,
    left=0.06, right=0.97, top=0.94, bottom=0.06,
    hspace=0.12, wspace=0.06)

row_info = [
    ('ZE',   'SST', ze_sst,   ATL_PROJ, VLIM_SST, [-80, 40,  0, 75]),
    ('EAJI', 'SST', eaji_sst, ATL_PROJ, VLIM_SST, [-80, 40,  0, 75]),
    ('ZE',   'SIC', ze_sic,   ARC_PROJ, VLIM_SIC, None),
    ('EAJI', 'SIC', eaji_sic, ARC_PROJ, VLIM_SIC, None),
]
row_labels = [
    'ZE\nvs\nAtl SST',
    'EAJI\nvs\nAtl SST',
    'ZE\nvs\nArctic SIC',
    'EAJI\nvs\nArctic SIC',
]

for row, (iname, vname, corr_dict, proj, vlim, ext) in enumerate(row_info):
    for col, sname in enumerate(snames):
        ax = fig.add_subplot(gs[row, col], projection=proj)
        r_map, p_map = corr_dict[sname]
        r_plot = r_map[:, order]
        p_plot = p_map[:, order]

        if proj == ATL_PROJ:
            # Atlantic zoom
            im = ax.pcolormesh(lon_s, glat, r_plot,
                               transform=PC, cmap=CMAP,
                               vmin=-vlim, vmax=vlim,
                               shading='auto', rasterized=True)
            sig = (np.isfinite(p_plot) & (p_plot < 0.05)).astype(float)
            ax.contourf(lon_s, glat, sig,
                        levels=[0.5, 1.5], hatches=['....'],
                        colors='none', transform=PC)
            ax.set_extent(ext, crs=PC)
            ax.add_feature(cfeature.LAND,      facecolor='#EDECE8', zorder=1)
            ax.add_feature(cfeature.COASTLINE, linewidth=0.7, color='#333')
            ax.add_feature(cfeature.BORDERS,   linewidth=0.3, color='#777')
            # Gridlines
            gl = ax.gridlines(draw_labels=(col == 0 or row == 1),
                              linewidth=0.4, color='gray', alpha=0.5, linestyle='--')
            gl.top_labels = False; gl.right_labels = False
        else:
            # Arctic Stereo
            im = ax.pcolormesh(lon_s, glat, r_plot,
                               transform=PC, cmap=CMAP,
                               vmin=-vlim, vmax=vlim,
                               shading='auto', rasterized=True)
            sig = (np.isfinite(p_plot) & (p_plot < 0.05)).astype(float)
            ax.contourf(lon_s, glat, sig,
                        levels=[0.5, 1.5], hatches=['....'],
                        colors='none', transform=PC)
            ax.set_extent([-180, 180, 50, 90], crs=PC)
            ax.add_feature(cfeature.LAND,      facecolor='#EDECE8', zorder=1)
            ax.add_feature(cfeature.COASTLINE, linewidth=0.7, color='#333')
            ax.gridlines(linewidth=0.4, color='gray', alpha=0.5, linestyle='--')

        if row == 0:
            ax.set_title(s_labels[sname], fontsize=15, fontweight='bold', pad=5)
        if col == 0:
            ax.text(-0.12, 0.5, row_labels[row],
                    transform=ax.transAxes, fontsize=14, fontweight='bold',
                    rotation=90, va='center', ha='right')

        nsig = int(np.sum(np.isfinite(p_plot) & (p_plot < 0.05)))
        ax.text(0.99, 0.03, f'n_sig={nsig}',
                transform=ax.transAxes, fontsize=11, ha='right', va='bottom',
                bbox=dict(facecolor='white', alpha=0.75, edgecolor='none', pad=2))
        im_last = im

# Shared colorbar
cbar_ax = fig.add_axes([0.20, 0.02, 0.60, 0.018])
cbar    = fig.colorbar(im_last, cax=cbar_ax, orientation='horizontal', extend='both')
cbar.set_label('Pearson r  (detrended spring field vs JA index)', fontsize=14)
cbar.ax.tick_params(labelsize=13)

fig.suptitle(
    'Spring SST (Atlantic) and Sea Ice (Arctic) correlation with summer ZE & EAJI  |  1982–2024  |  dots: p<0.05',
    fontsize=16, fontweight='bold', y=0.98)

for ext_str in ('pdf', 'png'):
    out = f'{OUT_DIR}/Fig_SeaIce_Atlantic_ZE_EAJI.{ext_str}'
    fig.savefig(out, dpi=250, bbox_inches='tight')
    print(f'Saved: {out}', flush=True)
plt.close()
print('[DONE]', flush=True)
