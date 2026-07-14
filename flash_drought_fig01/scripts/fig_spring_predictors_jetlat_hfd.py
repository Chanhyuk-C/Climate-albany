#!/usr/bin/env python3
"""
Spring predictor exploration: Jet Latitude & Korea-Japan HFD frequency.

Target variables (JA, detrended, 1982-2024):
  - jet_lat  : latitude of U200 maximum at 120-150E (direct northward shift)
  - hfd_kj   : fraction of JA pentads with HFD active (ERA5-Land, Korea-Japan box)

Predictor: Spring (MAM)
  - Snow depth  [Eurasian domain]
  - Global SST

Figures:
  Fig_Spring_Predictors_JetLat_HFD_CorrelationMap.png  -- 3x2 maps
  Fig_Spring_Predictors_JetLat_HFD_TimeSeries.png      -- time series / bar / scatter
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
BASE    = ('/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought/'
           '004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY')
U_DIR   = ('/data1/ERA5/pressure_level/monthly_1.0/000.priors/v2/'
           '000.u_component_of_wind.priors')
SNOW_DIR = '/data1/ERA5/single_level/monthly_1.0/snow_depth'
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

# Korea-Japan box for HFD
KJ_LAT0, KJ_LAT1 = 33, 38
KJ_LON0, KJ_LON1 = 125, 145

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
    """Vectorised NaN-safe linear detrend along axis=0."""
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
    """Vectorised Pearson r + 2-tailed p-value map."""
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


def region_mean(field, lat, lon, lat0, lat1, lon0, lon1):
    """Latitude-weighted area mean time series; NaN = ocean or missing."""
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
# 1.  Jet Latitude  (JA, detrended)
#     = latitude of U200 maximum over 120-150E, 15-70N
# ============================================================
print('Computing Jet Latitude (JA)...', flush=True)
jet_lat = np.full(N, np.nan)

for ki, y in enumerate(YEARS):
    u_ja = []
    lat_ref = None
    for mo in [7, 8]:
        fpath = f'{U_DIR}/ERA5m_{y}{mo:02d}.nc'
        if not os.path.exists(fpath):
            continue
        ds   = xr.open_dataset(fpath)
        u200 = ds['u'].sel(level=200).squeeze().load()
        lat  = u200.latitude.values
        lon  = u200.longitude.values
        # zonal mean over 120-150E
        elon = (lon >= 120) & (lon <= 150)
        u_zm = u200.values[:, elon].mean(axis=1)   # (nlat,)
        u_ja.append(u_zm)
        lat_ref = lat
        ds.close()
    if u_ja and lat_ref is not None:
        u_mean = np.mean(u_ja, axis=0)
        # Search between 15N and 70N
        band = (lat_ref >= 15) & (lat_ref <= 70)
        jet_lat[ki] = lat_ref[band][np.argmax(u_mean[band])]
    if ki % 10 == 0:
        print(f'  Jet lat {y}...', flush=True)

jet_lat_dt = detrend_1d(YEARS.astype(float), jet_lat)
print(f'  Jet lat valid: {np.sum(np.isfinite(jet_lat))}/{N}', flush=True)
print(f'  Jet lat mean: {np.nanmean(jet_lat):.1f}N  '
      f'std: {np.nanstd(jet_lat):.1f}deg', flush=True)

# ============================================================
# 2.  Korea-Japan HFD frequency  (JA, detrended)
#     = fraction of JA pentads with HFD active,
#       averaged over Korea-Japan land grid points
# ============================================================
print('Computing Korea-Japan HFD frequency (JA)...', flush=True)
with xr.open_dataset(HFD_FILE) as ds:
    hfd = ds['HFD']
    hfd_lat = hfd.lat.values   # -55.75 to 83.75 (S->N)
    hfd_lon = hfd.lon.values
    times   = pd.DatetimeIndex(hfd.time.values)

    # Select Korea-Japan box
    lm  = (hfd_lat >= KJ_LAT0) & (hfd_lat <= KJ_LAT1)
    lnm = (hfd_lon >= KJ_LON0) & (hfd_lon <= KJ_LON1)
    hfd_kj = hfd[:, lm, :][:, :, lnm].values.astype(float)   # (time, nlat_kj, nlon_kj)
    lat_kj = hfd_lat[lm]

# Ocean / always-zero mask: keep grid points that have at least some HFD
hfd_mean_all = np.nanmean(hfd_kj, axis=0)
land_mask    = hfd_mean_all > 0   # (nlat_kj, nlon_kj)

# Latitude weights
wt_kj = np.cos(np.deg2rad(lat_kj))   # (nlat_kj,)

# Annual JA HFD fraction
hfd_kj_freq = np.full(N, np.nan)
for ki, y in enumerate(YEARS):
    ja_mask = (times.year == y) & (times.month.isin([7, 8]))
    if ja_mask.sum() == 0:
        continue
    sub = hfd_kj[ja_mask]   # (n_pentads, nlat_kj, nlon_kj)
    sub[:, ~land_mask] = np.nan
    freq_grid = np.nanmean(sub, axis=0)   # (nlat_kj, nlon_kj)
    m2d = np.isfinite(freq_grid) & land_mask
    if m2d.any():
        wt2d = np.broadcast_to(wt_kj[:, np.newaxis], freq_grid.shape)
        hfd_kj_freq[ki] = np.average(freq_grid[m2d], weights=wt2d[m2d])

hfd_kj_dt = detrend_1d(YEARS.astype(float), hfd_kj_freq)
print(f'  HFD KJ valid: {np.sum(np.isfinite(hfd_kj_freq))}/{N}', flush=True)
print(f'  HFD KJ freq mean: {np.nanmean(hfd_kj_freq)*100:.1f}%', flush=True)

# ============================================================
# 3.  Spring (MAM) snow depth anomaly + detrend
# ============================================================
print('Loading spring snow depth (MAM)...', flush=True)
ds0   = xr.open_dataset(f'{SNOW_DIR}/ERA5m_{Y0}03.nc')
s_lat = ds0['sd'].squeeze().latitude.values
s_lon = ds0['sd'].squeeze().longitude.values
ds0.close()

snow_mam = np.full((N, len(s_lat), len(s_lon)), np.nan, dtype='float32')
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
# 5.  Regional snow indices
# ============================================================
sib_idx  = region_mean(snow_dt, s_lat, s_lon, 50, 75,  60, 130)
tp_idx   = region_mean(snow_dt, s_lat, s_lon, 27, 40,  70, 105)
weur_idx = region_mean(snow_dt, s_lat, s_lon, 45, 65,   0,  60)

# ============================================================
# 6.  Correlation maps
# ============================================================
print('Computing correlation maps...', flush=True)
r_snow_jl,  p_snow_jl  = corr_map_fast(snow_dt, jet_lat_dt)
r_snow_hfd, p_snow_hfd = corr_map_fast(snow_dt, hfd_kj_dt)
r_sst_jl,   p_sst_jl   = corr_map_fast(sst_dt,  jet_lat_dt)
r_sst_hfd,  p_sst_hfd  = corr_map_fast(sst_dt,  hfd_kj_dt)
print('  Done.', flush=True)

# ============================================================
# 7.  Figure 1: 2x2 Correlation maps
# ============================================================
print('Plotting Figure 1 (correlation maps)...', flush=True)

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
    (0, 0, r_snow_jl,  p_snow_jl,  s_lat,   s_lon,
     SNOW_PROJ, SNOW_EXT, '(a)', 'MAM Snow Depth  ->  JA Jet Latitude', 'snow'),
    (0, 1, r_snow_hfd, p_snow_hfd, s_lat,   s_lon,
     SNOW_PROJ, SNOW_EXT, '(b)', 'MAM Snow Depth  ->  JA KJ-HFD Freq.',  'snow'),
    (1, 0, r_sst_jl,   p_sst_jl,   sst_lat, sst_lon,
     SST_PROJ,  None,     '(c)', 'MAM SST  ->  JA Jet Latitude',          'sst'),
    (1, 1, r_sst_hfd,  p_sst_hfd,  sst_lat, sst_lon,
     SST_PROJ,  None,     '(d)', 'MAM SST  ->  JA KJ-HFD Freq.',          'sst'),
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

    if kind == 'sst':
        # Mark Korea-Japan box on SST panels
        ax.plot([KJ_LON0, KJ_LON1, KJ_LON1, KJ_LON0, KJ_LON0],
                [KJ_LAT0, KJ_LAT0, KJ_LAT1, KJ_LAT1, KJ_LAT0],
                transform=ccrs.PlateCarree(), color='yellow',
                lw=1.8, ls='-', zorder=5, label='KJ box')

    ax.set_title(f'{lbl}  {title}', fontsize=13, fontweight='bold', pad=5)
    cb = plt.colorbar(cs, ax=ax, orientation='horizontal',
                      pad=0.04, shrink=0.88, extend='both',
                      ticks=[-0.6, -0.4, -0.2, 0, 0.2, 0.4, 0.6])
    cb.set_label('Pearson r', fontsize=10)
    cb.ax.tick_params(labelsize=9)

fig.suptitle(
    'Spring (MAM) Predictors  ->  JA Jet Latitude & Korea-Japan HFD Frequency\n'
    '(detrended 1982-2024;  dots: p < 0.05)',
    fontsize=14, fontweight='bold', y=1.01)

out1 = f'{OUT_DIR}/Fig_Spring_Predictors_JetLat_HFD_CorrelationMap.png'
fig.savefig(out1, dpi=200, bbox_inches='tight')
plt.close(fig)
print(f'  Saved: {out1}', flush=True)

# ============================================================
# 8.  Figure 2: Time series, scatter, bar
# ============================================================
print('Plotting Figure 2 (time series)...', flush=True)

fig2 = plt.figure(figsize=(18, 12))
gs2  = gridspec.GridSpec(3, 2, figure=fig2, hspace=0.50, wspace=0.32)

# (a) Jet latitude time series
ax = fig2.add_subplot(gs2[0, :])   # full width
ax.plot(YEARS, jet_lat, color='steelblue', lw=2.0, marker='o',
        markersize=4, label='JA Jet Latitude (120-150E)')
ax.fill_between(YEARS, jet_lat,
                np.nanmean(jet_lat),
                where=jet_lat >= np.nanmean(jet_lat),
                alpha=0.35, color='tomato',   label='Northward anomaly')
ax.fill_between(YEARS, jet_lat,
                np.nanmean(jet_lat),
                where=jet_lat < np.nanmean(jet_lat),
                alpha=0.35, color='dodgerblue', label='Southward anomaly')
ax.axhline(np.nanmean(jet_lat), color='gray', lw=1.2, ls='--',
           label=f'Mean = {np.nanmean(jet_lat):.1f}N')
ax.set_ylabel('Jet Latitude (deg N)', fontsize=11)
ax.set_title('(a)  JA East Asian Jet Latitude  (U200 max, 120-150E)',
             fontsize=12, fontweight='bold')
ax.legend(fontsize=9, loc='upper right', framealpha=0.75, ncol=2)
ax.set_xlim(Y0, Y1)

# (b) HFD KJ time series
ax = fig2.add_subplot(gs2[1, :])   # full width
ax.bar(YEARS, hfd_kj_freq * 100, color='sandybrown', alpha=0.7,
       label='KJ HFD JA freq (%)')
ax.plot(YEARS, pd.Series(hfd_kj_freq * 100).rolling(5, center=True).mean(),
        color='saddlebrown', lw=2.2, label='5-yr running mean')
ax.set_ylabel('HFD Active Frequency (%)', fontsize=11)
ax.set_title(f'(b)  JA Korea-Japan HFD Frequency  '
             f'(ERA5-Land, {KJ_LAT0}-{KJ_LAT1}N, {KJ_LON0}-{KJ_LON1}E)',
             fontsize=12, fontweight='bold')
ax.legend(fontsize=9, loc='upper left', framealpha=0.75)
ax.set_xlim(Y0, Y1)

# (c) Snow summary bar: 3 regions -> jet_lat and HFD
ax = fig2.add_subplot(gs2[2, 0])
labels  = ['Siberia\n(50-75N,60-130E)',
           'TP\n(27-40N,70-105E)',
           'W.Eurasia\n(45-65N,0-60E)']
indices = [sib_idx, tp_idx, weur_idx]
rjl_list, rjl_p = [], []
rh_list,  rh_p  = [], []
for idx in indices:
    r1, p1 = pearsonr_safe(idx, jet_lat_dt)
    r2, p2 = pearsonr_safe(idx, hfd_kj_dt)
    rjl_list.append(r1);  rjl_p.append(p1)
    rh_list.append(r2);   rh_p.append(p2)

x  = np.arange(len(labels))
w  = 0.35
b1 = ax.bar(x - w/2, rjl_list, w, color='steelblue',  label='-> Jet Lat', alpha=0.85)
b2 = ax.bar(x + w/2, rh_list,  w, color='sandybrown', label='-> KJ HFD',  alpha=0.85)

p95 = 0.284   # |r| at p=0.05, df=41
for bars, plist in [(b1, rjl_p), (b2, rh_p)]:
    for bar, pv in zip(bars, plist):
        if np.isfinite(pv) and pv < 0.05:
            ypos = bar.get_height() + 0.03 * np.sign(bar.get_height())
            ax.text(bar.get_x() + bar.get_width() / 2, ypos,
                    '*', ha='center', va='bottom', fontsize=14, fontweight='bold')

ax.axhline(0,    color='k',    lw=0.9)
ax.axhline( p95, color='gray', lw=1.2, ls='--', alpha=0.7)
ax.axhline(-p95, color='gray', lw=1.2, ls='--', alpha=0.7, label='p<0.05')
ax.set_xticks(x);  ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel('Pearson r  (MAM snow -> JA index)', fontsize=10)
ax.set_title('(c)  Snow Region -> Jet Lat & KJ HFD', fontsize=11, fontweight='bold')
ax.legend(fontsize=9, framealpha=0.7)
ax.set_ylim(-0.80, 0.80)

# (d) Scatter: Jet Latitude vs KJ HFD frequency
ax = fig2.add_subplot(gs2[2, 1])
m  = np.isfinite(jet_lat) & np.isfinite(hfd_kj_freq)
sc = ax.scatter(jet_lat[m], hfd_kj_freq[m] * 100,
                c=YEARS[m], cmap='viridis', s=50, zorder=3,
                edgecolors='k', linewidths=0.4)
sl, ic, r_jh, p_jh, _ = stats.linregress(jet_lat[m], hfd_kj_freq[m] * 100)
xfit = np.linspace(jet_lat[m].min(), jet_lat[m].max(), 50)
ax.plot(xfit, sl * xfit + ic, color='tomato', lw=2.2)
plt.colorbar(sc, ax=ax, label='Year', shrink=0.85)
ax.set_xlabel('JA Jet Latitude (deg N)', fontsize=10)
ax.set_ylabel('JA KJ HFD Frequency (%)', fontsize=10)
ax.set_title(f'(d)  Jet Latitude  vs  KJ HFD\nr = {r_jh:.2f},  p = {p_jh:.3f}',
             fontsize=11, fontweight='bold')
ax.axhline(np.nanmean(hfd_kj_freq * 100), color='gray', lw=0.8, ls=':')
ax.axvline(np.nanmean(jet_lat),            color='gray', lw=0.8, ls=':')

# Annotate extreme years
for i in np.argsort(np.abs(jet_lat[m] - np.nanmean(jet_lat)))[-5:]:
    ax.annotate(str(YEARS[m][i]),
                (jet_lat[m][i], hfd_kj_freq[m][i] * 100),
                fontsize=7.5, ha='center', va='bottom',
                xytext=(0, 4), textcoords='offset points')

fig2.suptitle(
    'JA Jet Latitude & Korea-Japan HFD Frequency  --  Time Series & Predictors\n'
    '(detrended 1982-2024)',
    fontsize=13, fontweight='bold')

out2 = f'{OUT_DIR}/Fig_Spring_Predictors_JetLat_HFD_TimeSeries.png'
fig2.savefig(out2, dpi=200, bbox_inches='tight')
plt.close(fig2)
print(f'  Saved: {out2}', flush=True)

# ============================================================
# 9.  Print correlation summary
# ============================================================
print('\n===== Correlation Summary =====', flush=True)
r_, p_ = pearsonr_safe(jet_lat_dt, hfd_kj_dt)
print(f'JA Jet Latitude vs KJ HFD:  r={r_:.3f}  p={p_:.4f}', flush=True)
for name, idx in [('Siberia', sib_idx), ('TP', tp_idx), ('W.Eurasia', weur_idx)]:
    r1, p1 = pearsonr_safe(idx, jet_lat_dt)
    r2, p2 = pearsonr_safe(idx, hfd_kj_dt)
    print(f'{name:12s}  -> Jet Lat: r={r1:.3f} p={p1:.3f}'
          f'   -> KJ HFD: r={r2:.3f} p={p2:.3f}', flush=True)
print('All done.', flush=True)
