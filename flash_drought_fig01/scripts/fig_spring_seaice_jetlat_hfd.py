#!/usr/bin/env python3
"""
Spring Arctic sea ice predictor for JA Jet Latitude & Korea-Japan HFD.

MAM sea ice concentration (SIC) -> JA Jet Latitude / KJ HFD frequency
Polar stereographic correlation maps + regional SIC index time series.

Key Arctic regions tested:
  - Barents-Kara Sea   : 65-85N, 30-90E
  - Laptev-E.Siberian  : 65-85N, 100-145E
  - Chukchi-Beaufort   : 65-85N, 160-230E (160E-130W)
  - Total Arctic       : 65-90N

Output:
  Fig_Spring_SeaIce_JetLat_HFD_CorrelationMap.png
  Fig_Spring_SeaIce_JetLat_HFD_TimeSeries.png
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
SIC_DIR  = '/data1/ERA5/single_level/monthly_1.0/sea_ice_cover'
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

# Key Arctic sea ice regions (lon in 0-360)
SIC_REGIONS = {
    'Barents-Kara\n(65-85N,30-90E)':    (65, 85,  30,  90),
    'Laptev-E.Sib\n(65-85N,100-145E)':  (65, 85, 100, 145),
    'Chukchi-Beau\n(65-85N,160-230E)':  (65, 85, 160, 230),
    'Total Arctic\n(65-90N)':            (65, 90,   0, 360),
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


def region_mean_sic(field, lat, lon, lat0, lat1, lon0, lon1):
    """Latitude-weighted SIC regional mean; lon in 0-360."""
    lm  = (lat >= lat0) & (lat <= lat1)
    # wrap-around safe lon masking
    if lon1 <= 360:
        lnm = (lon >= lon0) & (lon <= lon1)
    else:
        lnm = (lon >= lon0) | (lon <= lon1 - 360)
    sub = field[:, lm][:, :, lnm]
    wt  = np.cos(np.deg2rad(lat[lm]))
    out = np.full(field.shape[0], np.nan)
    for ki in range(field.shape[0]):
        v    = sub[ki]
        m    = np.isfinite(v) & (v >= 0)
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
# ============================================================
print('Computing Jet Latitude (JA)...', flush=True)
jet_lat = np.full(N, np.nan)
for ki, y in enumerate(YEARS):
    u_ja = [];  lat_ref = None
    for mo in [7, 8]:
        fp = f'{U_DIR}/ERA5m_{y}{mo:02d}.nc'
        if not os.path.exists(fp):
            continue
        ds   = xr.open_dataset(fp)
        u200 = ds['u'].sel(level=200).squeeze().load()
        lat  = u200.latitude.values;  lon = u200.longitude.values
        elon = (lon >= 120) & (lon <= 150)
        u_ja.append(u200.values[:, elon].mean(axis=1))
        lat_ref = lat;  ds.close()
    if u_ja and lat_ref is not None:
        u_mean = np.mean(u_ja, axis=0)
        band   = (lat_ref >= 15) & (lat_ref <= 70)
        jet_lat[ki] = lat_ref[band][np.argmax(u_mean[band])]
    if ki % 10 == 0:
        print(f'  Jet lat {y}...', flush=True)
jet_lat_dt = detrend_1d(YEARS.astype(float), jet_lat)
print(f'  Jet lat mean={np.nanmean(jet_lat):.1f}N  std={np.nanstd(jet_lat):.1f}', flush=True)

# ============================================================
# 2.  Korea-Japan HFD frequency  (JA, detrended)
# ============================================================
print('Computing KJ HFD frequency (JA)...', flush=True)
with xr.open_dataset(HFD_FILE) as ds:
    hfd     = ds['HFD']
    hfd_lat = hfd.lat.values;  hfd_lon = hfd.lon.values
    times   = pd.DatetimeIndex(hfd.time.values)
    lm  = (hfd_lat >= KJ_LAT0) & (hfd_lat <= KJ_LAT1)
    lnm = (hfd_lon >= KJ_LON0) & (hfd_lon <= KJ_LON1)
    hfd_kj = hfd[:, lm, :][:, :, lnm].values.astype(float)
    lat_kj = hfd_lat[lm]

hfd_mean_all = np.nanmean(hfd_kj, axis=0)
land_mask    = hfd_mean_all > 0
wt_kj        = np.cos(np.deg2rad(lat_kj))

hfd_kj_freq = np.full(N, np.nan)
for ki, y in enumerate(YEARS):
    ja = (times.year == y) & (times.month.isin([7, 8]))
    if ja.sum() == 0:
        continue
    sub = hfd_kj[ja].copy();  sub[:, ~land_mask] = np.nan
    freq = np.nanmean(sub, axis=0)
    m2d  = np.isfinite(freq) & land_mask
    if m2d.any():
        wt2d = np.broadcast_to(wt_kj[:, np.newaxis], freq.shape)
        hfd_kj_freq[ki] = np.average(freq[m2d], weights=wt2d[m2d])
hfd_kj_dt = detrend_1d(YEARS.astype(float), hfd_kj_freq)
print(f'  HFD KJ mean={np.nanmean(hfd_kj_freq)*100:.1f}%', flush=True)

# ============================================================
# 3.  Spring (MAM) sea ice anomaly + detrend
# ============================================================
print('Loading spring sea ice (MAM)...', flush=True)
ds0    = xr.open_dataset(f'{SIC_DIR}/ERA5m_{Y0}03.nc')
si_lat = ds0['siconc'].squeeze().latitude.values   # 90 -> -90
si_lon = ds0['siconc'].squeeze().longitude.values  # 0 -> 359
ds0.close()

sic_mam = np.full((N, len(si_lat), len(si_lon)), np.nan, dtype='float32')
for ki, y in enumerate(YEARS):
    mo_data = []
    for mo in [3, 4, 5]:
        fp = f'{SIC_DIR}/ERA5m_{y}{mo:02d}.nc'
        if not os.path.exists(fp):
            continue
        ds = xr.open_dataset(fp)
        mo_data.append(ds['siconc'].squeeze().values.astype('float32'))
        ds.close()
    if mo_data:
        sic_mam[ki] = np.nanmean(mo_data, axis=0)
    if ki % 10 == 0:
        print(f'  SIC {y}...', flush=True)

sic_clim = np.nanmean(sic_mam[clim_mask], axis=0)
sic_anom = sic_mam.astype(float) - sic_clim[np.newaxis]
# Mask: keep only grid points that have meaningful sea ice (clim > 0.05)
sic_ocean_mask = sic_clim > 0.05
sic_anom[:, ~sic_ocean_mask] = np.nan
sic_dt   = detrend_2d(YEARS.astype(float), sic_anom)
print('  SIC loaded & detrended.', flush=True)

# ============================================================
# 4.  Regional SIC indices
# ============================================================
sic_indices = {}
for name, (la0, la1, lo0, lo1) in SIC_REGIONS.items():
    sic_indices[name] = region_mean_sic(sic_dt, si_lat, si_lon, la0, la1, lo0, lo1)

# ============================================================
# 5.  Correlation maps: MAM SIC -> JA Jet Lat / KJ HFD
# ============================================================
print('Computing correlation maps...', flush=True)
# Use only Arctic domain (lat >= 40N) for the map to keep it informative
arctic_mask = si_lat >= 40
sic_dt_arc  = sic_dt[:, arctic_mask, :]
lat_arc     = si_lat[arctic_mask]

r_sic_jl,  p_sic_jl  = corr_map_fast(sic_dt_arc, jet_lat_dt)
r_sic_hfd, p_sic_hfd  = corr_map_fast(sic_dt_arc, hfd_kj_dt)
print('  Done.', flush=True)

# ============================================================
# 6.  Figure 1: 2x2 polar correlation maps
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
VLIM  = 0.55
ALPHA = 0.05
STIP  = 2.5

PROJ_POLAR = ccrs.NorthPolarStereo(central_longitude=0)

fig = plt.figure(figsize=(14, 12))
gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.25, wspace=0.15)

region_colors = {
    'Barents-Kara':  'limegreen',
    'Laptev-E.Sib':  'orange',
    'Chukchi-Beau':  'mediumpurple',
}

def draw_polar_box(ax, lat0, lat1, lon0, lon1, color='limegreen', lw=2.0, label=None):
    """Draw a lat/lon box on polar stereo projection."""
    lons = np.linspace(lon0, lon1, 60)
    ax.plot(lons, np.full_like(lons, lat0), transform=ccrs.PlateCarree(),
            color=color, lw=lw, ls='--', label=label)
    ax.plot(lons, np.full_like(lons, lat1), transform=ccrs.PlateCarree(),
            color=color, lw=lw, ls='--')
    lats = np.linspace(lat0, lat1, 30)
    ax.plot(np.full_like(lats, lon0), lats, transform=ccrs.PlateCarree(),
            color=color, lw=lw, ls='--')
    ax.plot(np.full_like(lats, lon1), lats, transform=ccrs.PlateCarree(),
            color=color, lw=lw, ls='--')

panels = [
    (0, 0, r_sic_jl,  p_sic_jl,  '(a)', 'MAM SIC  ->  JA Jet Latitude'),
    (0, 1, r_sic_hfd, p_sic_hfd, '(b)', 'MAM SIC  ->  JA KJ-HFD Freq.'),
]

lon2d, lat2d = np.meshgrid(si_lon, lat_arc)

for row, col, r_map, p_map, lbl, title in panels:
    ax = fig.add_subplot(gs[row, col], projection=PROJ_POLAR)
    ax.set_extent([-180, 180, 40, 90], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE, linewidth=0.7, color='k')
    ax.add_feature(cfeature.LAND, color='lightgray', alpha=0.5, zorder=0)
    ax.gridlines(linewidth=0.4, color='gray', alpha=0.5,
                 xlocs=range(-180, 181, 30), ylocs=range(50, 91, 10))

    cs = ax.pcolormesh(lon2d, lat2d, r_map,
                       vmin=-VLIM, vmax=VLIM, cmap=CMAP,
                       transform=ccrs.PlateCarree(), shading='auto')

    sig = (p_map < ALPHA) & np.isfinite(r_map)
    if sig.any():
        ax.scatter(lon2d[sig], lat2d[sig], s=STIP, c='k',
                   alpha=0.4, transform=ccrs.PlateCarree(),
                   linewidths=0, zorder=3)

    # Region boxes
    draw_polar_box(ax, 65, 85,  30,  90, color='limegreen',    label='Barents-Kara')
    draw_polar_box(ax, 65, 85, 100, 145, color='orange',       label='Laptev-E.Sib')
    draw_polar_box(ax, 65, 85, 160, 230, color='mediumpurple', label='Chukchi-Beau')
    if col == 0:
        ax.legend(fontsize=8, loc='lower left',
                  bbox_to_anchor=(0.0, -0.08), framealpha=0.75)

    ax.set_title(f'{lbl}  {title}', fontsize=13, fontweight='bold', pad=8)
    cb = plt.colorbar(cs, ax=ax, orientation='horizontal',
                      pad=0.05, shrink=0.85, extend='both',
                      ticks=[-0.5, -0.3, -0.1, 0.1, 0.3, 0.5])
    cb.set_label('Pearson r', fontsize=10)
    cb.ax.tick_params(labelsize=9)

# ============================================================
# Bottom row: summary bar + correlation print
# ============================================================
# (c) Bar: regional SIC -> jet_lat and KJ HFD
ax_bar = fig.add_subplot(gs[1, 0])
names   = list(SIC_REGIONS.keys())
rjl_list, rjl_p = [], []
rh_list,  rh_p  = [], []
for nm in names:
    r1, p1 = pearsonr_safe(sic_indices[nm], jet_lat_dt)
    r2, p2 = pearsonr_safe(sic_indices[nm], hfd_kj_dt)
    rjl_list.append(r1);  rjl_p.append(p1)
    rh_list.append(r2);   rh_p.append(p2)

x  = np.arange(len(names))
w  = 0.35
b1 = ax_bar.bar(x - w/2, rjl_list, w, color='steelblue',  label='-> Jet Lat', alpha=0.85)
b2 = ax_bar.bar(x + w/2, rh_list,  w, color='sandybrown', label='-> KJ HFD',  alpha=0.85)

p95 = 0.284
for bars, plist in [(b1, rjl_p), (b2, rh_p)]:
    for bar, pv in zip(bars, plist):
        if np.isfinite(pv) and pv < 0.05:
            ypos = bar.get_height() + 0.03 * np.sign(bar.get_height() or 1)
            ax_bar.text(bar.get_x() + bar.get_width() / 2, ypos,
                        '*', ha='center', va='bottom', fontsize=14, fontweight='bold')

ax_bar.axhline(0,    color='k',    lw=0.9)
ax_bar.axhline( p95, color='gray', lw=1.2, ls='--', alpha=0.7, label='p<0.05')
ax_bar.axhline(-p95, color='gray', lw=1.2, ls='--', alpha=0.7)
short_names = ['Barents-Kara\n(30-90E)', 'Laptev-E.Sib\n(100-145E)',
               'Chukchi-Beau\n(160-230E)', 'Total Arctic']
ax_bar.set_xticks(x)
ax_bar.set_xticklabels(short_names, fontsize=8.5)
ax_bar.set_ylabel('Pearson r  (MAM SIC -> JA index)', fontsize=10)
ax_bar.set_title('(c)  Arctic SIC Region Summary', fontsize=11, fontweight='bold')
ax_bar.legend(fontsize=9, framealpha=0.75)
ax_bar.set_ylim(-0.80, 0.80)

# (d) Scatter: most significant SIC region vs jet_lat
# Find the most correlated SIC region with jet_lat
best_nm = names[np.argmax(np.abs(rjl_list))]
best_idx = sic_indices[best_nm]
ax_sc = fig.add_subplot(gs[1, 1])
m  = np.isfinite(best_idx) & np.isfinite(jet_lat)
sc = ax_sc.scatter(best_idx[m], jet_lat[m],
                   c=YEARS[m], cmap='viridis', s=50, zorder=3,
                   edgecolors='k', linewidths=0.4)
sl, ic, r3, p3, _ = stats.linregress(best_idx[m], jet_lat[m])
xfit = np.linspace(best_idx[m].min(), best_idx[m].max(), 50)
ax_sc.plot(xfit, sl * xfit + ic, color='tomato', lw=2.2)
plt.colorbar(sc, ax=ax_sc, label='Year', shrink=0.85)
ax_sc.set_xlabel(f'MAM SIC Anomaly  [{best_nm.split(chr(10))[0]}]', fontsize=10)
ax_sc.set_ylabel('JA Jet Latitude (deg N)', fontsize=10)
ax_sc.set_title(f'(d)  {best_nm.split(chr(10))[0]} SIC  vs  Jet Lat\n'
                f'r = {r3:.2f},  p = {p3:.3f}',
                fontsize=11, fontweight='bold')
ax_sc.axhline(np.nanmean(jet_lat), color='gray', lw=0.8, ls=':')
ax_sc.axvline(0, color='gray', lw=0.8, ls=':')

for i in np.argsort(np.abs(best_idx[m]))[-4:]:
    ax_sc.annotate(str(YEARS[m][i]),
                   (best_idx[m][i], jet_lat[m][i]),
                   fontsize=7.5, ha='center', va='bottom',
                   xytext=(0, 4), textcoords='offset points')

fig.suptitle(
    'Spring (MAM) Arctic SIC Predictors  ->  JA Jet Latitude & KJ HFD\n'
    '(detrended 1982-2024;  dots: p < 0.05)',
    fontsize=14, fontweight='bold', y=1.01)

out1 = f'{OUT_DIR}/Fig_Spring_SeaIce_JetLat_HFD_CorrelationMap.png'
fig.savefig(out1, dpi=200, bbox_inches='tight')
plt.close(fig)
print(f'  Saved: {out1}', flush=True)

# ============================================================
# 7.  Figure 2: Time series
# ============================================================
print('Plotting Figure 2 (time series)...', flush=True)

n_reg  = len(SIC_REGIONS)
fig2, axes2 = plt.subplots(n_reg, 1, figsize=(14, 3.8 * n_reg), sharex=True)
fig2.subplots_adjust(hspace=0.45)

panel_labels = ['(a)', '(b)', '(c)', '(d)']
colors_reg   = ['limegreen', 'orange', 'mediumpurple', 'slategray']

for i, (nm, idx) in enumerate(sic_indices.items()):
    ax  = axes2[i]
    rjl, pjl = pearsonr_safe(idx, jet_lat_dt)
    rhf, phf = pearsonr_safe(idx, hfd_kj_dt)

    # SIC as bar fill
    ax.fill_between(YEARS, 0, norm1d(idx),
                    where=norm1d(idx) >= 0, alpha=0.5, color=colors_reg[i])
    ax.fill_between(YEARS, 0, norm1d(idx),
                    where=norm1d(idx) < 0,  alpha=0.5, color=colors_reg[i])

    # Jet lat overlay
    ln1, = ax.plot(YEARS, norm1d(jet_lat_dt), color='steelblue',
                   lw=2.0, label=f'Jet Lat  (r={rjl:.2f}, p={pjl:.3f})')
    # KJ HFD overlay (dashed)
    ln2, = ax.plot(YEARS, norm1d(hfd_kj_dt), color='tomato',
                   lw=2.0, ls='--', label=f'KJ HFD  (r={rhf:.2f}, p={phf:.3f})')

    ax.axhline(0, color='gray', lw=0.8, ls=':')
    short = nm.split('\n')[0]
    ax.set_title(f'{panel_labels[i]}  MAM SIC  [{short}]  vs  JA Jet Lat & KJ HFD',
                 fontsize=11, fontweight='bold')
    ax.set_ylabel('Normalised anomaly', fontsize=10)
    ax.legend(fontsize=9, loc='upper right', framealpha=0.75,
              title=f'SIC fill: {colors_reg[i]}')
    ax.set_xlim(Y0, Y1)

axes2[-1].set_xlabel('Year', fontsize=11)
fig2.suptitle('MAM Arctic SIC Regional Indices  vs  JA Jet Latitude & Korea-Japan HFD\n'
              '(detrended 1982-2024)',
              fontsize=13, fontweight='bold')

out2 = f'{OUT_DIR}/Fig_Spring_SeaIce_JetLat_HFD_TimeSeries.png'
fig2.savefig(out2, dpi=200, bbox_inches='tight')
plt.close(fig2)
print(f'  Saved: {out2}', flush=True)

# ============================================================
# 8.  Print summary
# ============================================================
print('\n===== Arctic SIC Correlation Summary =====', flush=True)
print(f'{"Region":30s}  {"->JetLat r":>12}  {"p":>8}  {"->KJ_HFD r":>12}  {"p":>8}', flush=True)
for nm in names:
    idx = sic_indices[nm]
    r1, p1 = pearsonr_safe(idx, jet_lat_dt)
    r2, p2 = pearsonr_safe(idx, hfd_kj_dt)
    sig1 = '*' if (np.isfinite(p1) and p1 < 0.05) else ' '
    sig2 = '*' if (np.isfinite(p2) and p2 < 0.05) else ' '
    short = nm.split('\n')[0]
    print(f'{short:30s}  {r1:>+.3f}{sig1}      {p1:>7.4f}  '
          f'{r2:>+.3f}{sig2}      {p2:>7.4f}', flush=True)
print('All done.', flush=True)
