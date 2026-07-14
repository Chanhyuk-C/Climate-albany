#!/usr/bin/env python3
"""
Spring atmospheric circulation predictors for JA East Asian Jet Latitude & KJ HFD.

Three new predictors (MAM spring -> JA summer):
  1. Atlantic Jet Latitude  : U200 max lat at 60W-0, 15-70N
  2. Hadley Cell extent     : lat of psi-500hPa = 0 (NH poleward edge)
                              via meridional mass streamfunction from V wind
  3. Meridional T gradient  : T250 (0-20N) - T250 (50-70N), global zonal mean
                              (tropical amplification signal)

All predictors in both seasons:
  - MAM (spring lead)    -> JA jet_lat and KJ HFD
  - JA  (simultaneous)  -> JA jet_lat and KJ HFD

Output:
  Fig_Spring_AtmPredictors_JetLat_HFD.png   (summary bar + time series)
  Fig_Spring_AtmPredictors_LatPressure.png  (lat-pressure T correlation map)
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

# ============================================================
# Paths
# ============================================================
BASE    = ('/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought/'
           '004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY')
U_DIR   = ('/data1/ERA5/pressure_level/monthly_1.0/000.priors/v2/'
           '000.u_component_of_wind.priors')
V_DIR   = ('/data1/ERA5/pressure_level/monthly_1.0/000.priors/v2/'
           '000.v_component_of_wind.priors')
T_DIR   = ('/data1/ERA5/pressure_level/monthly_1.0/000.priors/v2/'
           '000.temperature.priors')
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

a_earth = 6.371e6   # m
g       = 9.80665   # m/s^2

# ============================================================
# Helpers
# ============================================================
def detrend_1d(yr, v):
    m = np.isfinite(v)
    if m.sum() < 3:
        return v.copy()
    sl, ic, *_ = stats.linregress(yr[m], v[m])
    return v - (sl * yr + ic)

def pearsonr_safe(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 5:
        return np.nan, np.nan
    return stats.pearsonr(x[m], y[m])

def norm1d(x):
    m = np.isfinite(x)
    return (x - x[m].mean()) / x[m].std()

def seasonal_mean(data_dict, months):
    """Average over specified months from {month: array} dict."""
    arrs = [data_dict[m] for m in months if m in data_dict]
    return np.nanmean(arrs, axis=0) if arrs else np.nan

def load_u200_zm(year, months, lon0, lon1, lat0=15, lat1=70):
    """Load U200, select lon band, return zonal mean profile (lat,) per month."""
    profiles = []
    for mo in months:
        fp = f'{U_DIR}/ERA5m_{year}{mo:02d}.nc'
        if not os.path.exists(fp):
            continue
        ds   = xr.open_dataset(fp)
        u200 = ds['u'].sel(level=200).squeeze().load()
        lat  = u200.latitude.values
        lon  = u200.longitude.values
        lmask = (lat >= lat0) & (lat <= lat1)
        lnmask = (lon >= lon0) & (lon <= lon1)
        profiles.append(u200.values[lmask][:, lnmask].mean(axis=1))
        ds.close()
    return np.mean(profiles, axis=0) if profiles else None, lat[lmask] if profiles else None

def hadley_extent(year, months):
    """
    Compute NH Hadley Cell poleward edge:
    Meridional mass streamfunction at 500 hPa, find zero crossing (10-45N).
    Psi(phi,p) = (2*pi*a*cos(phi)/g) * integral_TOA^p [<v>] dp
    """
    # Load V at all available levels
    v_monthly = {}
    for mo in months:
        fp = f'{V_DIR}/ERA5m_{year}{mo:02d}.nc'
        if not os.path.exists(fp):
            continue
        ds = xr.open_dataset(fp)
        v  = ds['v'].squeeze().load()   # (level, lat, lon)
        lev = v.level.values
        lat = v.latitude.values
        # zonal mean V: (level, lat)
        v_zm = v.values.mean(axis=-1)
        for il, lv in enumerate(lev):
            if lv not in v_monthly:
                v_monthly[lv] = []
            v_monthly[lv].append(v_zm[il])
        ds.close()

    if not v_monthly:
        return np.nan

    # Average over months
    levs = np.array(sorted(v_monthly.keys()))          # hPa, ascending
    v_zm_mean = np.array([np.mean(v_monthly[lv], axis=0) for lv in levs])  # (nlev, nlat)

    # Pressure in Pa for integration (descending: 1000->1 hPa)
    # Integrate from top (smallest p) downward
    levs_Pa = levs * 100.0   # Pa
    # Sort ascending in pressure (i.e., top -> surface)
    sort_idx = np.argsort(levs_Pa)
    levs_Pa  = levs_Pa[sort_idx]
    v_zm_s   = v_zm_mean[sort_idx]    # (nlev_sorted, nlat)

    lat_rad  = np.deg2rad(lat)
    cos_lat  = np.cos(lat_rad)         # (nlat,)

    # psi(phi, p) = (2*pi*a*cos(phi)/g) * trapz(v, p, axis=0) [from top to p]
    # Cumulative trapz along pressure axis
    from numpy import trapz
    psi = np.zeros_like(v_zm_s)       # (nlev, nlat)
    for i in range(1, len(levs_Pa)):
        dp = levs_Pa[i] - levs_Pa[i-1]
        psi[i] = psi[i-1] + 0.5 * (v_zm_s[i-1] + v_zm_s[i]) * dp
    psi *= (2 * np.pi * a_earth / g) * cos_lat[np.newaxis, :]   # (nlev, nlat)

    # Find psi at 500 hPa
    if 50000. not in levs_Pa:
        # Interpolate to 500 hPa
        idx_500 = np.searchsorted(levs_Pa, 50000.)
        if idx_500 == 0 or idx_500 >= len(levs_Pa):
            return np.nan
        w = (50000. - levs_Pa[idx_500-1]) / (levs_Pa[idx_500] - levs_Pa[idx_500-1])
        psi_500 = (1-w) * psi[idx_500-1] + w * psi[idx_500]
    else:
        psi_500 = psi[levs_Pa == 50000.][0]

    # Find zero crossing in NH (10-45N)
    # lat is descending (90->-90); sort ascending for equator-to-pole search
    nh      = (lat >= 5) & (lat <= 55)
    lat_nh  = lat[nh]
    psi_nh  = psi_500[nh]
    asc_idx = np.argsort(lat_nh)          # equator -> pole
    lat_s   = lat_nh[asc_idx]
    psi_s   = psi_nh[asc_idx]
    # HC poleward edge: psi goes positive (tropics) -> negative (midlat)
    sign_chg = np.where(np.diff(np.sign(psi_s)) < 0)[0]
    if len(sign_chg) == 0:
        return np.nan
    i0     = sign_chg[-1]                 # poleward-most crossing
    r      = -psi_s[i0] / (psi_s[i0+1] - psi_s[i0] + 1e-30)
    hc_lat = lat_s[i0] + r * (lat_s[i0+1] - lat_s[i0])
    return float(hc_lat)

def load_t_gradient(year, months, lev=250):
    """
    T(lev) tropical (0-20N) minus subpolar (50-70N) zonal mean.
    Positive = tropical amplification relative to subpolar.
    """
    trop_vals = [];  subp_vals = []
    for mo in months:
        fp = f'{T_DIR}/ERA5m_{year}{mo:02d}.nc'
        if not os.path.exists(fp):
            continue
        ds  = xr.open_dataset(fp)
        t   = ds['t'].sel(level=lev).squeeze().load()
        lat = t.latitude.values
        trop_m = (lat >= 0) & (lat <= 20)
        subp_m = (lat >= 50) & (lat <= 70)
        wt_t   = np.cos(np.deg2rad(lat[trop_m]))
        wt_s   = np.cos(np.deg2rad(lat[subp_m]))
        t_zm   = t.values.mean(axis=-1)   # zonal mean
        trop_vals.append(np.average(t_zm[trop_m], weights=wt_t))
        subp_vals.append(np.average(t_zm[subp_m], weights=wt_s))
        ds.close()
    if not trop_vals:
        return np.nan
    return np.mean(trop_vals) - np.mean(subp_vals)

def load_t_latpres(year, months):
    """Return zonal-mean T profile: (nlev, nlat) averaged over months."""
    data = {}
    for mo in months:
        fp = f'{T_DIR}/ERA5m_{year}{mo:02d}.nc'
        if not os.path.exists(fp):
            continue
        ds  = xr.open_dataset(fp)
        t   = ds['t'].squeeze().load()   # (lev, lat, lon)
        lev = t.level.values
        lat = t.latitude.values
        t_zm = t.values.mean(axis=-1)     # (lev, lat)
        for il, lv in enumerate(lev):
            if lv not in data:
                data[lv] = []
            data[lv].append(t_zm[il])
        ds.close()
    if not data:
        return None, None, None
    levs = np.array(sorted(data.keys()))
    t_mean = np.array([np.mean(data[lv], axis=0) for lv in levs])
    return t_mean, levs, lat

# ============================================================
# SEASON SETS
# ============================================================
SEASONS = {'MAM': [3, 4, 5], 'JA': [7, 8]}

# ============================================================
# 1. East Asian Jet Latitude (JA)
# ============================================================
print('Computing EA Jet Latitude (JA)...', flush=True)
jet_lat = np.full(N, np.nan)
lat_ea_ref = None
for ki, y in enumerate(YEARS):
    u_ja = []
    for mo in SEASONS['JA']:
        fp = f'{U_DIR}/ERA5m_{y}{mo:02d}.nc'
        if not os.path.exists(fp): continue
        ds   = xr.open_dataset(fp)
        u200 = ds['u'].sel(level=200).squeeze().load()
        lat  = u200.latitude.values; lon = u200.longitude.values
        elon = (lon >= 120) & (lon <= 150)
        u_ja.append(u200.values[:, elon].mean(axis=1))
        if lat_ea_ref is None: lat_ea_ref = lat
        ds.close()
    if u_ja:
        u_mean = np.mean(u_ja, axis=0)
        band   = (lat_ea_ref >= 15) & (lat_ea_ref <= 70)
        jet_lat[ki] = lat_ea_ref[band][np.argmax(u_mean[band])]
    if ki % 10 == 0: print(f'  EA Jet {y}...', flush=True)
jet_lat_dt = detrend_1d(YEARS.astype(float), jet_lat)
print(f'  Jet lat: mean={np.nanmean(jet_lat):.1f}N  std={np.nanstd(jet_lat):.1f}', flush=True)

# ============================================================
# 2. Korea-Japan HFD frequency (JA)
# ============================================================
print('Computing KJ HFD frequency (JA)...', flush=True)
with xr.open_dataset(HFD_FILE) as ds:
    hfd     = ds['HFD']
    hfd_lat = hfd.lat.values; hfd_lon = hfd.lon.values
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
# 3. Atlantic Jet Latitude  (MAM & JA)
# ============================================================
print('Computing Atlantic Jet Latitude...', flush=True)
atl_jet = {s: np.full(N, np.nan) for s in SEASONS}
for s, mos in SEASONS.items():
    for ki, y in enumerate(YEARS):
        profile, lat_a = load_u200_zm(y, mos, lon0=-60, lon1=0, lat0=15, lat1=70)
        if profile is not None:
            atl_jet[s][ki] = lat_a[np.argmax(profile)]
    atl_jet[s + '_dt'] = detrend_1d(YEARS.astype(float), atl_jet[s])
    print(f'  Atl Jet {s}: mean={np.nanmean(atl_jet[s]):.1f}N', flush=True)

# ============================================================
# 4. Hadley Cell Extent  (MAM & JA)
# ============================================================
print('Computing Hadley Cell extent...', flush=True)
hc_ext = {s: np.full(N, np.nan) for s in SEASONS}
for s, mos in SEASONS.items():
    for ki, y in enumerate(YEARS):
        hc_ext[s][ki] = hadley_extent(y, mos)
        if ki % 10 == 0: print(f'  HC {s} {y}: {hc_ext[s][ki]:.1f}N', flush=True)
    hc_ext[s + '_dt'] = detrend_1d(YEARS.astype(float), hc_ext[s])
    print(f'  HC {s}: mean={np.nanmean(hc_ext[s]):.1f}N  std={np.nanstd(hc_ext[s]):.1f}', flush=True)

# ============================================================
# 5. Meridional T gradient  (MAM & JA) at T250
# ============================================================
print('Computing meridional T gradient (T250)...', flush=True)
tgrad = {s: np.full(N, np.nan) for s in SEASONS}
for s, mos in SEASONS.items():
    for ki, y in enumerate(YEARS):
        tgrad[s][ki] = load_t_gradient(y, mos, lev=250)
        if ki % 10 == 0: print(f'  Tgrad {s} {y}...', flush=True)
    tgrad[s + '_dt'] = detrend_1d(YEARS.astype(float), tgrad[s])
    print(f'  Tgrad {s}: mean={np.nanmean(tgrad[s]):.2f}K  std={np.nanstd(tgrad[s]):.2f}K', flush=True)

# ============================================================
# 6. Lat-pressure T correlation map (JA T -> JA Jet Lat)
#    Zonal mean T at each (lev, lat) vs jet_lat
# ============================================================
print('Computing lat-pressure T correlation map (JA)...', flush=True)
t_latpres_list = []
lev_ref = lat_ref = None
for ki, y in enumerate(YEARS):
    tm, levs, lat = load_t_latpres(y, SEASONS['JA'])
    if tm is not None:
        t_latpres_list.append(tm)
        if lev_ref is None: lev_ref = levs; lat_ref = lat
    if ki % 10 == 0: print(f'  T lat-pres {y}...', flush=True)

t_latpres_arr = np.array(t_latpres_list)   # (N, nlev, nlat)
# detrend at each (lev, lat) point
t_lp_dt = np.full_like(t_latpres_arr, np.nan)
for il in range(t_latpres_arr.shape[1]):
    for ilat in range(t_latpres_arr.shape[2]):
        t_lp_dt[:, il, ilat] = detrend_1d(YEARS.astype(float), t_latpres_arr[:, il, ilat])

# Correlation at each (lev, lat)
r_lp = np.full((len(lev_ref), len(lat_ref)), np.nan)
p_lp = np.full_like(r_lp, np.nan)
for il in range(len(lev_ref)):
    for ilat in range(len(lat_ref)):
        r_lp[il, ilat], p_lp[il, ilat] = pearsonr_safe(t_lp_dt[:, il, ilat], jet_lat_dt)

# ============================================================
# 7.  Summary: all predictors correlation table
# ============================================================
predictors = {
    'Atl Jet Lat (MAM)':  atl_jet['MAM_dt'],
    'Atl Jet Lat (JA)':   atl_jet['JA_dt'],
    'HC Extent (MAM)':    hc_ext['MAM_dt'],
    'HC Extent (JA)':     hc_ext['JA_dt'],
    'T250 Grad (MAM)':    tgrad['MAM_dt'],
    'T250 Grad (JA)':     tgrad['JA_dt'],
}

print('\n===== Correlation Summary =====', flush=True)
print(f'{"Predictor":25s}  {"->JetLat r":>10}  {"p":>8}  {"->KJ_HFD r":>10}  {"p":>8}')
rjl_all = [];  rh_all = [];  names_all = []
for nm, idx in predictors.items():
    r1, p1 = pearsonr_safe(idx, jet_lat_dt)
    r2, p2 = pearsonr_safe(idx, hfd_kj_dt)
    s1 = '*' if (np.isfinite(p1) and p1 < 0.05) else ' '
    s2 = '*' if (np.isfinite(p2) and p2 < 0.05) else ' '
    print(f'{nm:25s}  {r1:>+.3f}{s1}      {p1:>7.4f}  {r2:>+.3f}{s2}      {p2:>7.4f}', flush=True)
    rjl_all.append(r1);  rh_all.append(r2);  names_all.append(nm)

# ============================================================
# 8.  Figure 1: Lat-pressure correlation + Summary bar
# ============================================================
print('\nPlotting Figure 1...', flush=True)
plt.rcParams.update({
    'font.family':       'DejaVu Sans',
    'axes.linewidth':    1.2,
    'axes.titlesize':    12,
    'axes.labelsize':    11,
    'xtick.labelsize':   10,
    'ytick.labelsize':   10,
    'savefig.facecolor': 'white',
})

fig = plt.figure(figsize=(16, 14))
gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.30)

# (a) Lat-pressure correlation: JA T -> JA Jet Lat
ax_lp = fig.add_subplot(gs[0, :])
lon2d_lp, lat2d_lp = np.meshgrid(lat_ref, lev_ref)
# Limit to 90S-90N, meaningful pressure range 1000-100
lat_plot = (lat_ref >= -60) & (lat_ref <= 80)
cs = ax_lp.contourf(lat_ref[lat_plot], lev_ref,
                    r_lp[:, lat_plot],
                    levels=np.linspace(-0.65, 0.65, 14),
                    cmap='RdBu_r', extend='both')
# Stipple p < 0.05
sig = p_lp[:, lat_plot] < 0.05
latg, levg = np.meshgrid(lat_ref[lat_plot], lev_ref)
ax_lp.scatter(latg[sig], levg[sig], s=2.5, c='k', alpha=0.3, linewidths=0)

ax_lp.set_yscale('log')
ax_lp.set_ylim(1000, 100)
ax_lp.set_yticks([1000, 700, 500, 300, 200, 100])
ax_lp.set_yticklabels(['1000', '700', '500', '300', '200', '100'])
ax_lp.set_xlabel('Latitude (deg N)', fontsize=11)
ax_lp.set_ylabel('Pressure (hPa)', fontsize=11)
ax_lp.set_title('(a)  JA Zonal-mean T  ->  JA EA Jet Latitude\n'
                '(Pearson r, detrended 1982-2024;  dots: p < 0.05)',
                fontsize=12, fontweight='bold')
ax_lp.axvline(0, color='gray', lw=0.8, ls=':')
ax_lp.axhline(500, color='gray', lw=0.8, ls='--', alpha=0.6, label='500 hPa')
ax_lp.legend(fontsize=9)
plt.colorbar(cs, ax=ax_lp, orientation='vertical', pad=0.02,
             label='Pearson r', shrink=0.85,
             ticks=[-0.6, -0.4, -0.2, 0, 0.2, 0.4, 0.6])

# (b) Summary bar: all predictors -> Jet Lat and KJ HFD
ax_bar = fig.add_subplot(gs[1, :])
x  = np.arange(len(names_all))
w  = 0.35
b1 = ax_bar.bar(x - w/2, rjl_all, w, color='steelblue',  label='-> EA Jet Lat', alpha=0.85)
b2 = ax_bar.bar(x + w/2, rh_all,  w, color='sandybrown', label='-> KJ HFD',     alpha=0.85)

p95 = 0.284
# precompute p-values for each predictor
pjl_all = [pearsonr_safe(v, jet_lat_dt)[1] for v in predictors.values()]
ph_all  = [pearsonr_safe(v, hfd_kj_dt)[1]  for v in predictors.values()]
for bars, plist in [(b1, pjl_all), (b2, ph_all)]:
    for bar, pv in zip(bars, plist):
        if np.isfinite(pv) and pv < 0.05:
            ypos = bar.get_height() + 0.025 * np.sign(bar.get_height() or 1)
            ax_bar.text(bar.get_x() + bar.get_width() / 2, ypos,
                        '*', ha='center', va='bottom', fontsize=14, fontweight='bold')

ax_bar.axhline(0,    color='k',    lw=0.9)
ax_bar.axhline( p95, color='gray', lw=1.2, ls='--', alpha=0.7, label='p<0.05 (|r|>0.284)')
ax_bar.axhline(-p95, color='gray', lw=1.2, ls='--', alpha=0.7)
ax_bar.set_xticks(x)
ax_bar.set_xticklabels(names_all, fontsize=10, rotation=15, ha='right')
ax_bar.set_ylabel('Pearson r', fontsize=11)
ax_bar.set_title('(b)  Atmospheric Circulation Predictors  ->  JA EA Jet Lat & KJ HFD\n'
                 '(detrended 1982-2024;  *: p < 0.05)',
                 fontsize=12, fontweight='bold')
ax_bar.legend(fontsize=10, framealpha=0.75)
ax_bar.set_ylim(-0.80, 0.80)

out1 = f'{OUT_DIR}/Fig_Spring_AtmPredictors_JetLat_HFD.png'
fig.savefig(out1, dpi=200, bbox_inches='tight')
plt.close(fig)
print(f'  Saved: {out1}', flush=True)

# ============================================================
# 9.  Figure 2: Time series of each predictor vs Jet Lat
# ============================================================
print('Plotting Figure 2 (time series)...', flush=True)

var_pairs = [
    ('Atl Jet Lat (MAM)', atl_jet['MAM_dt'], 'Atlantic Jet Latitude (MAM)', 'steelblue', '°N'),
    ('HC Extent (MAM)',   hc_ext['MAM_dt'],  'Hadley Cell Extent (MAM)',     'darkorange', '°N'),
    ('T250 Grad (MAM)',   tgrad['MAM_dt'],   'T250 Gradient (MAM): Trop-SubP', 'darkgreen', 'K'),
]

fig2, axes2 = plt.subplots(len(var_pairs), 1, figsize=(14, 4.2 * len(var_pairs)), sharex=True)
fig2.subplots_adjust(hspace=0.50)
panel_lbl = ['(a)', '(b)', '(c)']

for i, (nm, idx, label, col, unit) in enumerate(var_pairs):
    ax  = axes2[i]
    r1, p1 = pearsonr_safe(idx, jet_lat_dt)
    r2, p2 = pearsonr_safe(idx, hfd_kj_dt)

    ax2 = ax.twinx()
    ax.fill_between(YEARS, 0, norm1d(idx),
                    where=norm1d(idx) >= 0, alpha=0.45, color=col)
    ax.fill_between(YEARS, 0, norm1d(idx),
                    where=norm1d(idx) < 0,  alpha=0.45, color=col, label=label)
    ax.plot(YEARS, norm1d(idx), color=col, lw=1.0, alpha=0.7)

    ax2.plot(YEARS, norm1d(jet_lat_dt), color='navy',   lw=2.0, ls='-',
             label=f'EA Jet Lat  (r={r1:.2f}, p={p1:.3f})')
    ax2.plot(YEARS, norm1d(hfd_kj_dt),  color='tomato', lw=2.0, ls='--',
             label=f'KJ HFD      (r={r2:.2f}, p={p2:.3f})')

    ax.axhline(0, color='gray', lw=0.8, ls=':')
    ax.set_ylabel(f'{label}\n(norm.)', fontsize=10, color=col)
    ax2.set_ylabel('Jet Lat / HFD (norm.)', fontsize=10)
    ax.set_title(f'{panel_lbl[i]}  {label}  vs  JA EA Jet Lat & KJ HFD',
                 fontsize=11, fontweight='bold')

    lines1, labs1 = ax.get_legend_handles_labels()
    lines2, labs2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labs1 + labs2,
              fontsize=9, loc='upper right', framealpha=0.75, ncol=2)
    ax.set_xlim(Y0, Y1)

axes2[-1].set_xlabel('Year', fontsize=11)
fig2.suptitle('MAM Atmospheric Circulation Predictors  vs  JA EA Jet Latitude & KJ HFD\n'
              '(detrended 1982-2024)',
              fontsize=13, fontweight='bold')

out2 = f'{OUT_DIR}/Fig_Spring_AtmPredictors_TimeSeries.png'
fig2.savefig(out2, dpi=200, bbox_inches='tight')
plt.close(fig2)
print(f'  Saved: {out2}', flush=True)
print('All done.', flush=True)
