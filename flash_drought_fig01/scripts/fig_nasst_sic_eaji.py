"""
North Atlantic SST + Arctic SIC -> EAJI lead-time analysis
Papers referenced:
 - Kim et al. (2021, Sci.Rep.): WNP convection -> northward wave -> Korean EHD
 - Cha et al. (2022, Clim.Dyn.): SAH NW displacement (r=0.62 with HWD), CGT-ISM interaction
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
U_DIR   = ('/data1/ERA5/pressure_level/monthly_1.0/000.priors/v2/'
           '000.u_component_of_wind.priors')
SST_DIR = '/data1/ERA5/single_level/monthly_1.0/sea_surface_temperature'
SIC_DIR = '/data1/ERA5/single_level/monthly_1.0/sea_ice_cover'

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

# Arctic SIC regions (lon in 0-360)
SIC_REGIONS = {
    'Barents\nKara':   (70, 85,  15, 100),
    'Laptev\nE.Sib':  (70, 85, 100, 180),
    'Chukchi\nBeau':  (68, 80, 180, 240),
    'Total\nArctic':  (65, 90,   0, 360),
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
    return np.nan if tw == 0 else (np.where(valid, data2d * w, 0.0)).sum() / tw

def pearsonr_safe(x, y):
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 5:
        return np.nan, np.nan
    return stats.pearsonr(x[mask], y[mask])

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
    if ki % 10 == 0: print(f'  EAJI {y}...', flush=True)

eaji_dt = detrend_1d(YEARS.astype(float), eaji_raw)
print(f'  EAJI valid: {np.isfinite(eaji_raw).sum()}/{N}', flush=True)

# ============================================================
# 2. North Atlantic SST (40-60N, 300-360E = 60W-0)
#    Also add subtropical WNP (10-25N, 120-160E) — Kim et al. 2021
# ============================================================
all_months = sorted(set(mo for mos in SEASONS.values() for mo in mos))
print(f'Loading SST (months: {all_months})...', flush=True)

ds0     = xr.open_dataset(f'{SST_DIR}/ERA5m_198201.nc')
sst_lat = ds0['latitude'].values
sst_lon = ds0['longitude'].values
ds0.close()

# Region indices
na_lat  = np.where((sst_lat >= 40)  & (sst_lat <= 60))[0]
na_lon  = np.where((sst_lon >= 300) & (sst_lon <= 360))[0]
wnp_lat = np.where((sst_lat >= 10)  & (sst_lat <= 25))[0]
wnp_lon = np.where((sst_lon >= 120) & (sst_lon <= 160))[0]

sst_mo = {}   # (year, month) -> {'na': scalar, 'wnp': scalar}
for y in YEARS:
    for mo in all_months:
        fp = f'{SST_DIR}/ERA5m_{y}{mo:02d}.nc'
        if not os.path.exists(fp): continue
        ds  = xr.open_dataset(fp)
        sst = ds['sst'].squeeze().values
        ds.close()
        sst_mo[(y, mo)] = {
            'na':  lat_weighted_mean(sst[np.ix_(na_lat,  na_lon)],  sst_lat[na_lat]),
            'wnp': lat_weighted_mean(sst[np.ix_(wnp_lat, wnp_lon)], sst_lat[wnp_lat]),
        }
print(f'  SST entries: {len(sst_mo)}', flush=True)

# ============================================================
# 3. Arctic SIC  (MAM + other seasons)
# ============================================================
print('Loading SIC...', flush=True)
ds0    = xr.open_dataset(f'{SIC_DIR}/ERA5m_198203.nc')
si_lat = ds0['siconc'].squeeze().latitude.values
si_lon = ds0['siconc'].squeeze().longitude.values
ds0.close()

sic_mo = {}   # (year, month) -> 2d array
for y in YEARS:
    for mo in all_months:
        fp = f'{SIC_DIR}/ERA5m_{y}{mo:02d}.nc'
        if not os.path.exists(fp): continue
        ds = xr.open_dataset(fp)
        sic_mo[(y, mo)] = ds['siconc'].squeeze().values.astype('float32')
        ds.close()
print(f'  SIC entries: {len(sic_mo)}', flush=True)

def sic_region_mean(slab, lat1d, lon1d, la0, la1, lo0, lo1):
    lat_i = np.where((lat1d >= la0) & (lat1d <= la1))[0]
    if lo0 < lo1:
        lon_i = np.where((lon1d >= lo0) & (lon1d <= lo1))[0]
    else:
        lon_i = np.where((lon1d >= lo0) | (lon1d <= lo1))[0]
    sub = slab[np.ix_(lat_i, lon_i)].astype(float)
    sub[sub > 1.01] = np.nan
    return lat_weighted_mean(sub, lat1d[lat_i])

# ============================================================
# 4. Build seasonal indices
# ============================================================
print('Building seasonal indices...', flush=True)
na_raw  = {s: np.full(N, np.nan) for s in SEASONS}
wnp_raw = {s: np.full(N, np.nan) for s in SEASONS}
sic_raw = {rname: {s: np.full(N, np.nan) for s in SEASONS}
           for rname in SIC_REGIONS}

for ki, y in enumerate(YEARS):
    for sname, months in SEASONS.items():
        # NA & WNP SST
        na_v, wnp_v = [], []
        for mo in months:
            if (y, mo) in sst_mo:
                na_v.append(sst_mo[(y, mo)]['na'])
                wnp_v.append(sst_mo[(y, mo)]['wnp'])
        if na_v:  na_raw[sname][ki]  = np.nanmean(na_v)
        if wnp_v: wnp_raw[sname][ki] = np.nanmean(wnp_v)

        # SIC regions
        for rname, (la0, la1, lo0, lo1) in SIC_REGIONS.items():
            rv = []
            for mo in months:
                if (y, mo) in sic_mo:
                    rv.append(sic_region_mean(sic_mo[(y, mo)], si_lat, si_lon, la0, la1, lo0, lo1))
            if rv: sic_raw[rname][sname][ki] = np.nanmean(rv)

# Detrend
na_dt  = {s: detrend_1d(YEARS.astype(float), na_raw[s])  for s in SEASONS}
wnp_dt = {s: detrend_1d(YEARS.astype(float), wnp_raw[s]) for s in SEASONS}
sic_dt = {rname: {s: detrend_1d(YEARS.astype(float), sic_raw[rname][s])
                  for s in SEASONS} for rname in SIC_REGIONS}

# ============================================================
# 5. Correlation table
# ============================================================
season_labels = list(SEASONS.keys())
print('\n===== Lead-time Correlation -> EAJI (JA, detrended) =====\n')

# NA SST
print('-- North Atlantic SST (40-60N, 60W-0) --')
print(f"{'Season':6s}  {'r':>7s}  {'p':>7s}")
r_na = np.full(len(season_labels), np.nan)
p_na = np.full(len(season_labels), np.nan)
for si, s in enumerate(season_labels):
    r, p = pearsonr_safe(na_dt[s], eaji_dt)
    r_na[si], p_na[si] = r, p
    print(f'{s:6s}  {r:+.3f}{"*" if p<0.05 else " "}  {p:.4f}')

# WNP SST (from Kim et al. 2021)
print('\n-- WNP SST (10-25N, 120-160E) [Kim et al. 2021] --')
print(f"{'Season':6s}  {'r':>7s}  {'p':>7s}")
r_wnp = np.full(len(season_labels), np.nan)
p_wnp = np.full(len(season_labels), np.nan)
for si, s in enumerate(season_labels):
    r, p = pearsonr_safe(wnp_dt[s], eaji_dt)
    r_wnp[si], p_wnp[si] = r, p
    print(f'{s:6s}  {r:+.3f}{"*" if p<0.05 else " "}  {p:.4f}')

# SIC regions
r_sic = {rname: np.full(len(season_labels), np.nan) for rname in SIC_REGIONS}
p_sic = {rname: np.full(len(season_labels), np.nan) for rname in SIC_REGIONS}
print('\n-- Arctic SIC (by region & season) --')
header = f"{'Season':6s}  " + "  ".join(f"{rn.replace(chr(10),' '):>14s}" for rn in SIC_REGIONS)
print(header)
for si, s in enumerate(season_labels):
    row = f'{s:6s}  '
    for rname in SIC_REGIONS:
        r, p = pearsonr_safe(sic_dt[rname][s], eaji_dt)
        r_sic[rname][si], p_sic[rname][si] = r, p
        row += f'  {r:+.3f}{"*" if p<0.05 else " "}  p={p:.3f}'
    print(row)

# ============================================================
# 6. Plot — NA SST + WNP SST bar chart
# ============================================================
print('\nPlotting...', flush=True)
fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
fig.suptitle('Lead-time Correlations → EAJI (JA, detrended)',
             fontsize=13, fontweight='bold')

pcfg = [
    (axes[0], r_na,  p_na,  'North Atlantic SST\n(40–60N, 60W–0)',     'navy'),
    (axes[1], r_wnp, p_wnp, 'Subtropical WNP SST\n(10–25N, 120–160E)\n[Kim et al. 2021]', 'coral'),
]
for ax, r_arr, p_arr, title, color in pcfg:
    ax.bar(season_labels, r_arr, color=color, alpha=0.75, edgecolor='k', lw=0.8)
    for bi, (r, p) in enumerate(zip(r_arr, p_arr)):
        if np.isfinite(p) and p < 0.05:
            ax.text(bi, r + 0.03*np.sign(r), '★', ha='center',
                    va='bottom' if r >= 0 else 'top', fontsize=13, color='crimson')
        if np.isfinite(r):
            ax.text(bi, -0.57, f'{r:+.2f}', ha='center', va='bottom', fontsize=8)
    ax.axhline(0,      color='k',    lw=0.8)
    ax.axhline( 0.284, color='gray', lw=1.0, ls='--', label='p=0.05')
    ax.axhline(-0.284, color='gray', lw=1.0, ls='--')
    ax.set_ylim(-0.65, 0.65)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel('Lead Season', fontsize=10)
    ax.set_ylabel('Pearson r', fontsize=10)
    ax.legend(fontsize=8)
    for sp in ['top','right']: ax.spines[sp].set_visible(False)

# Arctic SIC: grouped bar
ax3 = axes[2]
rnames = list(SIC_REGIONS.keys())
xp = np.arange(len(season_labels))
w  = 0.2
colors_sic = ['steelblue', 'darkorange', 'seagreen', 'mediumpurple']
for ri, (rname, color) in enumerate(zip(rnames, colors_sic)):
    offset = (ri - 1.5) * w
    bars = ax3.bar(xp + offset, r_sic[rname], width=w, color=color,
                   alpha=0.8, edgecolor='k', lw=0.6,
                   label=rname.replace('\n', ' '))
    for bi, (r, p) in enumerate(zip(r_sic[rname], p_sic[rname])):
        if np.isfinite(p) and p < 0.05:
            ax3.text(bi + offset, r + 0.03*np.sign(r), '★', ha='center',
                     va='bottom' if r >= 0 else 'top', fontsize=9, color='crimson')
ax3.axhline(0,      color='k',    lw=0.8)
ax3.axhline( 0.284, color='gray', lw=1.0, ls='--', label='p=0.05')
ax3.axhline(-0.284, color='gray', lw=1.0, ls='--')
ax3.set_ylim(-0.65, 0.65)
ax3.set_xticks(xp); ax3.set_xticklabels(season_labels, fontsize=9)
ax3.set_title('Arctic SIC (by region)', fontsize=11)
ax3.set_xlabel('Lead Season', fontsize=10)
ax3.legend(fontsize=7, ncol=2, loc='upper right')
for sp in ['top','right']: ax3.spines[sp].set_visible(False)

plt.tight_layout()
out = f'{FIGDIR}/Fig_NASST_SIC_EAJI_LeadCorr.png'
plt.savefig(out, dpi=150, bbox_inches='tight')
plt.close()
print(f'  Saved: {out}', flush=True)

# ============================================================
# 7. Summary: best correlations
# ============================================================
print('\n===== Best Correlations Summary =====')
for s in season_labels:
    r, p = pearsonr_safe(na_dt[s],  eaji_dt); print(f'NA SST ({s}) -> EAJI:  r={r:+.3f} p={p:.4f}{"★" if p<0.05 else ""}')
print()
for s in season_labels:
    r, p = pearsonr_safe(wnp_dt[s], eaji_dt); print(f'WNP SST ({s}) -> EAJI: r={r:+.3f} p={p:.4f}{"★" if p<0.05 else ""}')
print()
for rname in SIC_REGIONS:
    for si, s in enumerate(season_labels):
        r, p = r_sic[rname][si], p_sic[rname][si]
        if np.isfinite(p) and p < 0.05:
            print(f'SIC {rname.replace(chr(10)," ")} ({s}) -> EAJI: r={r:+.3f} p={p:.4f} ★')

print('\nAll done.', flush=True)
