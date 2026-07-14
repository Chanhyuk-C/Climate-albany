"""
Comprehensive lead-time analysis: spring predictors -> EA Jet Latitude (JA)
New predictors not yet tested for Jet Lat:
  1. TP SAT (2m, 27-40N, 70-105E, land)
  2. NW Atlantic SST (40-65N, 40-70W) -- Jeong et al. 2025 TEHD source
  3. Barents-Kara SIC (spring seasons)
  4. Sahel precipitation (10-20N, 15W-35E) -- Jeong et al. 2025 TEHD source
  5. North Atlantic SST (40-60N, 60W-0) -- broader box

Already confirmed significant:
  IO_BW (AMJ/MJ/J) -> Jet Lat: r=-0.31~-0.36 (from prior run)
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

# ============================================================
BASE    = '/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought'
FIGDIR  = (f'{BASE}/004.Teleconnection/figure01/EastAsia/'
           'true_vertical_overlap/FINAL_QUALITY')
U_DIR   = ('/data1/ERA5/pressure_level/monthly_1.0/000.priors/v2/'
           '000.u_component_of_wind.priors')
GPH_DIR = '/data1/ERA5/pressure_level/monthly_1.0/geopotential/dataset'
SST_DIR = '/data1/ERA5/single_level/monthly_1.0/sea_surface_temperature'
SIC_DIR = '/data1/ERA5/single_level/monthly_1.0/sea_ice_cover'
PRC_DIR = '/data1/ERA5/single_level/monthly_1.0/total_precipitation'
T2M_GRIB= '/data1/ERA5/single_level/monthly_1.0/2m_temperature/ERA5m_194001-202602.grib'
LSM_DIR = '/data1/ERA5/single_level/monthly_1.0/land_sea_mask'

YEARS = np.arange(1982, 2025)
N     = len(YEARS)

SEASONS = {
    'FM' : [2, 3],
    'MAM': [3, 4, 5],
    'AMJ': [4, 5, 6],
    'MJ' : [5, 6],
    'J'  : [6],
}
SL = list(SEASONS.keys())

def detrend_1d(yr, v):
    m = np.isfinite(v)
    sl, ic, *_ = stats.linregress(yr[m], v[m])
    dt = v.copy().astype(float)
    dt[m] = v[m] - (sl * yr + ic)[m]
    return dt

def lwm(data2d, lat1d):
    w  = np.cos(np.deg2rad(lat1d))[:, None] * np.ones(data2d.shape[1])
    ok = np.isfinite(data2d)
    dw = np.where(ok, w, 0.0); tw = dw.sum()
    return np.nan if tw == 0 else (np.where(ok, data2d*w, 0.0)).sum() / tw

def pr(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 5: return np.nan, np.nan
    return stats.pearsonr(x[m], y[m])

def seasonal(raw_mo, months):
    out = np.full(N, np.nan)
    for ki, y in enumerate(YEARS):
        v = [raw_mo[(y, mo)] for mo in months if (y, mo) in raw_mo]
        if v: out[ki] = np.nanmean(v)
    return out

all_months = sorted({mo for mos in SEASONS.values() for mo in mos})

# ============================================================
# 1. Jet Latitude (JA, detrended)
# ============================================================
print('Computing Jet Latitude...', flush=True)
jet_lat = np.full(N, np.nan)
for ki, y in enumerate(YEARS):
    u_list = []
    for mo in [7, 8]:
        fp = f'{U_DIR}/ERA5m_{y}{mo:02d}.nc'
        if not os.path.exists(fp): continue
        ds   = xr.open_dataset(fp)
        u200 = ds['u'].sel(level=200).squeeze().load()
        lat_u = u200.latitude.values; lon_u = u200.longitude.values
        elon  = (lon_u >= 120) & (lon_u <= 150)
        u_list.append(u200.values[:, elon].mean(axis=1))
        ds.close()
    if u_list:
        um = np.mean(u_list, axis=0)
        rng = (lat_u >= 15) & (lat_u <= 70)
        jet_lat[ki] = lat_u[rng][np.argmax(um[rng])]
jl_dt = detrend_1d(YEARS.astype(float), jet_lat)
print(f'  JetLat mean={np.nanmean(jet_lat):.1f}N', flush=True)

# ============================================================
# 2. TP SAT (27-40N, 70-105E, land) — new for Jet Lat
# ============================================================
print('Loading TP SAT...', flush=True)
ds_lsm  = xr.open_dataset(f'{LSM_DIR}/ERA5m_198201.nc')
lsm2d   = ds_lsm[[v for v in ds_lsm.data_vars][0]].squeeze().values
ds_lsm.close()

ds_t2m  = xr.open_dataset(T2M_GRIB, engine='cfgrib')
t2m_lat = ds_t2m['latitude'].values; t2m_lon = ds_t2m['longitude'].values
t2m_time= ds_t2m['time'].values
tp_li   = np.where((t2m_lat >= 27) & (t2m_lat <= 40))[0]
tp_loi  = np.where((t2m_lon >= 70) & (t2m_lon <= 105))[0]
tp_land = lsm2d[np.ix_(tp_li, tp_loi)] > 0.5

t2m_mo = {}
for i, t in enumerate(t2m_time):
    yr, mo = int(str(t)[:4]), int(str(t)[5:7])
    if yr < 1982 or yr > 2024 or mo not in all_months: continue
    slab = ds_t2m['t2m'].isel(time=i).values
    slab = np.where(tp_land, slab[np.ix_(tp_li, tp_loi)], np.nan)
    t2m_mo[(yr, mo)] = lwm(slab, t2m_lat[tp_li])
ds_t2m.close()
print(f'  TP SAT entries: {len(t2m_mo)}', flush=True)

# ============================================================
# 3. SST: NW Atlantic (40-65N, 40-70W=290-320E) + NA broad (40-60N, 300-360E)
# ============================================================
print('Loading SST...', flush=True)
ds0     = xr.open_dataset(f'{SST_DIR}/ERA5m_198201.nc')
sst_lat = ds0['latitude'].values; sst_lon = ds0['longitude'].values
ds0.close()

nwa_li  = np.where((sst_lat >= 40) & (sst_lat <= 65))[0]
nwa_loi = np.where((sst_lon >= 290) & (sst_lon <= 320))[0]   # 40-70W
io_li   = np.where((sst_lat >= -20) & (sst_lat <= 20))[0]
io_loi  = np.where((sst_lon >= 40)  & (sst_lon <= 110))[0]
# Philippine Sea (KMA 2018 report: warm WNP near Philippines -> WNPSH -> jet northward)
ph_li   = np.where((sst_lat >= 5)  & (sst_lat <= 20))[0]
ph_loi  = np.where((sst_lon >= 120) & (sst_lon <= 150))[0]

sst_mo = {}
for y in YEARS:
    for mo in all_months:
        fp = f'{SST_DIR}/ERA5m_{y}{mo:02d}.nc'
        if not os.path.exists(fp): continue
        ds  = xr.open_dataset(fp)
        sst = ds['sst'].squeeze().values; ds.close()
        sst_mo[(y, mo)] = {
            'nwa':  lwm(sst[np.ix_(nwa_li, nwa_loi)], sst_lat[nwa_li]),
            'iobw': lwm(sst[np.ix_(io_li, io_loi)],   sst_lat[io_li]),
            'phil': lwm(sst[np.ix_(ph_li, ph_loi)],   sst_lat[ph_li]),
        }
print(f'  SST entries: {len(sst_mo)}', flush=True)

def sst_seasonal(key):
    raw = {}
    for (y, mo), d in sst_mo.items():
        raw[(y, mo)] = d[key]
    return {s: detrend_1d(YEARS.astype(float), seasonal(raw, ms)) for s, ms in SEASONS.items()}

nwa_dt  = sst_seasonal('nwa')
iobw_dt = sst_seasonal('iobw')
phil_dt = sst_seasonal('phil')

# ============================================================
# 4. Barents-Kara SIC (70-85N, 15-100E)
# ============================================================
print('Loading Barents-Kara SIC...', flush=True)
ds0    = xr.open_dataset(f'{SIC_DIR}/ERA5m_198203.nc')
si_lat = ds0['siconc'].squeeze().latitude.values
si_lon = ds0['siconc'].squeeze().longitude.values
ds0.close()

bk_li  = np.where((si_lat >= 70) & (si_lat <= 85))[0]
bk_loi = np.where((si_lon >= 15) & (si_lon <= 100))[0]

sic_mo = {}
for y in YEARS:
    for mo in all_months:
        fp = f'{SIC_DIR}/ERA5m_{y}{mo:02d}.nc'
        if not os.path.exists(fp): continue
        ds  = xr.open_dataset(fp)
        sic = ds['siconc'].squeeze().values.astype('float32')
        ds.close()
        slab = sic[np.ix_(bk_li, bk_loi)].astype(float)
        slab[slab > 1.01] = np.nan
        sic_mo[(y, mo)] = lwm(slab, si_lat[bk_li])

bk_dt = {s: detrend_1d(YEARS.astype(float), seasonal(sic_mo, ms))
         for s, ms in SEASONS.items()}

# ============================================================
# 5. Sahel precipitation (10-20N, 15W-35E = 345-35E)
# ============================================================
print('Loading Sahel precipitation...', flush=True)
prc_mo = {}
ds0 = None
for y in YEARS:
    for mo in all_months:
        fp = f'{PRC_DIR}/ERA5m_{y}{mo:02d}.nc'
        if not os.path.exists(fp): continue
        ds  = xr.open_dataset(fp)
        if ds0 is None:
            pv = [v for v in ds.data_vars][0]
            p_lat = ds[pv].squeeze().latitude.values
            p_lon = ds[pv].squeeze().longitude.values
            # Sahel: 10-20N, 15W-35E → lon 345-360 | 0-35
            sa_li  = np.where((p_lat >= 10) & (p_lat <= 20))[0]
            sa_loi = np.where((p_lon >= 345) | (p_lon <= 35))[0]
        prc = ds[pv].squeeze().values
        ds.close()
        slab = prc[np.ix_(sa_li, sa_loi)]
        prc_mo[(y, mo)] = lwm(slab, p_lat[sa_li])

sahel_dt = {s: detrend_1d(YEARS.astype(float), seasonal(prc_mo, ms))
            for s, ms in SEASONS.items()}
print(f'  Sahel precip entries: {len(prc_mo)}', flush=True)

# ============================================================
# 6. TP SAT seasonal
# ============================================================
tp_dt = {s: detrend_1d(YEARS.astype(float), seasonal(t2m_mo, ms))
         for s, ms in SEASONS.items()}

# ============================================================
# 7. Correlations
# ============================================================
predictors = {
    'TP SAT':       tp_dt,
    'NW Atl SST':   nwa_dt,
    'IO_BW SST':    iobw_dt,
    'Barents-Kara': bk_dt,
    'Sahel Precip': sahel_dt,
    'Phil Sea SST': phil_dt,
}

print('\n===== Lead-time Correlation -> Jet Latitude (JA, detrended) =====\n')
print(f"{'Predictor':15s}  " + "  ".join(f"{s:>8s}" for s in SL))
print(f"{'':15s}  " + "  ".join(['r     p  '] * len(SL)))

results = {}
for pname, pdict in predictors.items():
    row = f'{pname:15s}  '
    results[pname] = {}
    for s in SL:
        r, p = pr(pdict[s], jl_dt)
        results[pname][s] = (r, p)
        sig = '*' if np.isfinite(p) and p < 0.05 else ' '
        row += f'{r:+.3f}{sig} {p:.3f}  '
    print(row)

# ============================================================
# 8. Plot
# ============================================================
print('\nPlotting...', flush=True)
fig, axes = plt.subplots(3, 3, figsize=(16, 13), sharey=True)
fig.suptitle('Lead-time Correlations → EA Jet Latitude (JA, detrended)',
             fontsize=13, fontweight='bold')
axes = axes.flatten()

colors = {'TP SAT': 'darkorange', 'NW Atl SST': 'navy',
          'IO_BW SST': 'steelblue', 'Barents-Kara': 'seagreen',
          'Sahel Precip': 'crimson', 'Phil Sea SST': 'darkorchid'}

for ai, (pname, color) in enumerate(colors.items()):
    ax = axes[ai]
    r_arr = np.array([results[pname][s][0] for s in SL])
    p_arr = np.array([results[pname][s][1] for s in SL])
    bars  = ax.bar(SL, r_arr, color=color, alpha=0.75, edgecolor='k', lw=0.8)
    for bi, (r, p) in enumerate(zip(r_arr, p_arr)):
        if np.isfinite(p) and p < 0.05:
            ax.text(bi, r + 0.03*np.sign(r), '★', ha='center',
                    va='bottom' if r >= 0 else 'top', fontsize=13, color='crimson')
        if np.isfinite(r):
            ax.text(bi, -0.62, f'{r:+.2f}', ha='center', va='bottom', fontsize=8)
    ax.axhline(0,      color='k',    lw=0.8)
    ax.axhline( 0.284, color='gray', lw=1.0, ls='--', label='p=0.05')
    ax.axhline(-0.284, color='gray', lw=1.0, ls='--')
    ax.set_ylim(-0.70, 0.70)
    ax.set_title(pname, fontsize=11, fontweight='bold')
    ax.set_xlabel('Lead Season', fontsize=9)
    ax.set_ylabel('Pearson r', fontsize=9)
    ax.legend(fontsize=8)
    for sp in ['top', 'right']: ax.spines[sp].set_visible(False)

# Summary panel (ax7, after 6 predictor panels)
ax5 = axes[7]
x   = np.arange(len(SL))
w   = 0.12
clrs = list(colors.values())
for pi, (pname, color) in enumerate(colors.items()):
    r_arr = np.array([results[pname][s][0] for s in SL])
    p_arr = np.array([results[pname][s][1] for s in SL])
    offset = (pi - 2.5) * w
    ax5.bar(x + offset, r_arr, width=w, color=color, alpha=0.8,
            edgecolor='k', lw=0.5, label=pname)
    for bi, (r, p) in enumerate(zip(r_arr, p_arr)):
        if np.isfinite(p) and p < 0.05:
            ax5.text(bi + offset, r + 0.03*np.sign(r), '★', ha='center',
                     va='bottom' if r >= 0 else 'top', fontsize=8, color='crimson')
ax5.axhline( 0.284, color='gray', lw=1.0, ls='--')
ax5.axhline(-0.284, color='gray', lw=1.0, ls='--')
ax5.axhline(0, color='k', lw=0.8)
ax5.set_xticks(x); ax5.set_xticklabels(SL, fontsize=9)
ax5.set_ylim(-0.70, 0.70)
ax5.set_title('All Predictors Summary', fontsize=11, fontweight='bold')
ax5.legend(fontsize=6, ncol=2, loc='lower right')
for sp in ['top', 'right']: ax5.spines[sp].set_visible(False)

axes[6].set_visible(False)
axes[8].set_visible(False)

plt.tight_layout()
out = f'{FIGDIR}/Fig_JetLat_Lead_Comprehensive.png'
plt.savefig(out, dpi=150, bbox_inches='tight')
plt.close()
print(f'  Saved: {out}', flush=True)

# ============================================================
# 9. Best combinations — MLR
# ============================================================
from statsmodels.api import OLS, add_constant

print('\n===== MLR: Best predictors -> Jet Lat =====')
# Use MAM for all (most relevant spring season)
X_candidates = {
    'TP_SAT(MAM)':   tp_dt['MAM'],
    'IO_BW(AMJ)':    iobw_dt['AMJ'],
    'NWAtl(MAM)':    nwa_dt['MAM'],
    'BK_SIC(MAM)':   bk_dt['MAM'],
    'Sahel(FM)':     sahel_dt['FM'],
    'Phil_Sea(MAM)': phil_dt['MAM'],
    'Phil_Sea(FM)':  phil_dt['FM'],
}
# Print individual r first
print('\nIndividual (MAM unless noted):')
for xn, xv in X_candidates.items():
    r, p = pr(xv, jl_dt)
    print(f'  {xn:15s}: r={r:+.3f} p={p:.4f} {"★" if p<0.05 else ""}')

# Best combos
for label, vars_list in [
    ('TP_MAM + IO_AMJ',              [tp_dt['MAM'], iobw_dt['AMJ']]),
    ('TP_MAM + Phil_MAM',            [tp_dt['MAM'], phil_dt['MAM']]),
    ('TP_MAM + Sahel_FM',            [tp_dt['MAM'], sahel_dt['FM']]),
    ('TP_MAM + Phil_MAM + Sahel_FM', [tp_dt['MAM'], phil_dt['MAM'], sahel_dt['FM']]),
]:
    mask = np.ones(N, dtype=bool)
    for v in vars_list: mask &= np.isfinite(v)
    mask &= np.isfinite(jl_dt)
    Xm = add_constant(np.column_stack([v[mask] for v in vars_list]))
    m  = OLS(jl_dt[mask], Xm).fit()
    betas = '  '.join(f'β{i+1}={m.params[i+1]:+.3f}(p={m.pvalues[i+1]:.3f})'
                      for i in range(len(vars_list)))
    print(f'\nMLR ({label}):')
    print(f'  R²_adj={m.rsquared_adj:.3f}  p_F={m.f_pvalue:.4f}  {betas}')

print('\nAll done.', flush=True)
