"""
Dynamical chain verification: MAM Phil Sea SST -> JA circulation
1. Phil SST(MAM) vs WNPSH index (Z500 area mean 20-30N, 120-150E) scatter
2. Phil SST(MAM) vs JA Z500 correlation map
3. Phil SST(MAM) vs JA Z200 correlation map
4. Composite: JA 850hPa wind (high - low Phil SST years, top/bottom 10yr)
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
import cartopy.crs as ccrs
import cartopy.feature as cfeature

BASE    = '/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought'
FIGDIR  = (f'{BASE}/004.Teleconnection/figure01/EastAsia/'
           'true_vertical_overlap/FINAL_QUALITY')
SST_DIR = '/data1/ERA5/single_level/monthly_1.0/sea_surface_temperature'
GPH_DIR = '/data1/ERA5/pressure_level/monthly_1.0/geopotential/dataset'
U_DIR   = ('/data1/ERA5/pressure_level/monthly_1.0/000.priors/v2/'
           '000.u_component_of_wind.priors')
V_DIR   = ('/data1/ERA5/pressure_level/monthly_1.0/000.priors/v2/'
           '000.v_component_of_wind.priors')

YEARS  = np.arange(1982, 2025)
N      = len(YEARS)
YR     = YEARS.astype(float)
N_COMP = 10  # composite top/bottom years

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
    return np.nan if tw == 0 else (np.where(ok, data2d * w, 0.0)).sum() / tw

def corr_map_2d(pred, field3d):
    """Pearson r at each grid point. field3d shape: (N, nlat, nlon)."""
    nlat, nlon = field3d.shape[1], field3d.shape[2]
    r_out = np.full((nlat, nlon), np.nan)
    p_out = np.full((nlat, nlon), np.nan)
    vm = np.isfinite(pred)
    for j in range(nlat):
        for i in range(nlon):
            m = vm & np.isfinite(field3d[:, j, i])
            if m.sum() >= 15:
                r_out[j, i], p_out[j, i] = stats.pearsonr(pred[m], field3d[m, j, i])
    return r_out, p_out

# ============================================================
# 1. MAM Philippine Sea SST (5-20N, 120-150E)
# ============================================================
print('Loading Phil Sea SST (MAM)...', flush=True)
ds0     = xr.open_dataset(f'{SST_DIR}/ERA5m_198201.nc')
sst_lat = ds0['latitude'].values
sst_lon = ds0['longitude'].values
ds0.close()

ph_li  = np.where((sst_lat >=  5) & (sst_lat <=  20))[0]
ph_loi = np.where((sst_lon >= 120) & (sst_lon <= 150))[0]

phil_mam = np.full(N, np.nan)
for ki, y in enumerate(YEARS):
    vals = []
    for mo in [3, 4, 5]:
        fp = f'{SST_DIR}/ERA5m_{y}{mo:02d}.nc'
        if not os.path.exists(fp): continue
        ds  = xr.open_dataset(fp)
        sst = ds['sst'].squeeze().values.astype(float); ds.close()
        sst[sst > 400] = np.nan
        vals.append(lwm(sst[np.ix_(ph_li, ph_loi)], sst_lat[ph_li]))
    if vals:
        phil_mam[ki] = np.nanmean(vals)

phil_dt = detrend_1d(YR, phil_mam)
print(f'  valid={np.sum(np.isfinite(phil_dt))}', flush=True)

# ============================================================
# 2. JA GPH Z500 / Z200 (Asia-Pacific domain)
# ============================================================
print('Loading JA GPH fields...', flush=True)
ds0   = xr.open_dataset(f'{GPH_DIR}/ERA5m_198207.nc')
z_lat = ds0['z'].squeeze().latitude.values
z_lon = ds0['z'].squeeze().longitude.values
ds0.close()

map_lai = np.where((z_lat >= -10) & (z_lat <= 80))[0]
map_loi = np.where((z_lon >=  40) & (z_lon <= 175))[0]
mlat    = z_lat[map_lai]
mlon    = z_lon[map_loi]

z500_ja = np.full((N, len(map_lai), len(map_loi)), np.nan)
z200_ja = np.full((N, len(map_lai), len(map_loi)), np.nan)

for ki, y in enumerate(YEARS):
    s5, s2 = [], []
    for mo in [7, 8]:
        fp = f'{GPH_DIR}/ERA5m_{y}{mo:02d}.nc'
        if not os.path.exists(fp): continue
        ds = xr.open_dataset(fp)
        z  = ds['z'].squeeze()
        s5.append(z.sel(level=500).values[np.ix_(map_lai, map_loi)] / 9.80665)
        s2.append(z.sel(level=200).values[np.ix_(map_lai, map_loi)] / 9.80665)
        ds.close()
    if s5:
        z500_ja[ki] = np.mean(s5, axis=0)
        z200_ja[ki] = np.mean(s2, axis=0)

print('  GPH done', flush=True)

# ============================================================
# 3. JA U850 / V850
# ============================================================
print('Loading JA 850hPa wind...', flush=True)
ds0   = xr.open_dataset(f'{U_DIR}/ERA5m_198207.nc')
u_lat = ds0['u'].squeeze().latitude.values
u_lon = ds0['u'].squeeze().longitude.values
ds0.close()

wu_lai = np.where((u_lat >= -10) & (u_lat <= 80))[0]
wu_loi = np.where((u_lon >=  40) & (u_lon <= 175))[0]
wlat   = u_lat[wu_lai]
wlon   = u_lon[wu_loi]

u850_ja = np.full((N, len(wu_lai), len(wu_loi)), np.nan)
v850_ja = np.full((N, len(wu_lai), len(wu_loi)), np.nan)
has_v   = os.path.exists(f'{V_DIR}/ERA5m_198207.nc')
print(f'  V dir exists: {has_v}', flush=True)

for ki, y in enumerate(YEARS):
    us, vs = [], []
    for mo in [7, 8]:
        fp_u = f'{U_DIR}/ERA5m_{y}{mo:02d}.nc'
        if not os.path.exists(fp_u): continue
        ds_u = xr.open_dataset(fp_u)
        us.append(ds_u['u'].sel(level=850).squeeze().values[np.ix_(wu_lai, wu_loi)])
        ds_u.close()
        if has_v:
            fp_v = f'{V_DIR}/ERA5m_{y}{mo:02d}.nc'
            if os.path.exists(fp_v):
                ds_v = xr.open_dataset(fp_v)
                vs.append(ds_v['v'].sel(level=850).squeeze().values[np.ix_(wu_lai, wu_loi)])
                ds_v.close()
    if us:
        u850_ja[ki] = np.mean(us, axis=0)
        if vs: v850_ja[ki] = np.mean(vs, axis=0)

print('  Wind done', flush=True)

# ============================================================
# 4. Computations
# ============================================================
# WNPSH index: Z500 area mean (20-30N, 120-150E)
wn_lai = np.where((mlat >= 20) & (mlat <= 30))[0]
wn_loi = np.where((mlon >= 120) & (mlon <= 150))[0]

wnpsh_raw = np.array([
    lwm(z500_ja[ki][np.ix_(wn_lai, wn_loi)], mlat[wn_lai])
    if not np.all(np.isnan(z500_ja[ki])) else np.nan
    for ki in range(N)
])
wnpsh_dt = detrend_1d(YR, wnpsh_raw)

m_sc     = np.isfinite(phil_dt) & np.isfinite(wnpsh_dt)
r_wn, p_wn = stats.pearsonr(phil_dt[m_sc], wnpsh_dt[m_sc])
print(f'\n  Phil(MAM) vs WNPSH(JA Z500 20-30N 120-150E): r={r_wn:+.3f} p={p_wn:.4f}', flush=True)

# Detrend 3D fields
print('  Detrending 3D fields...', flush=True)
z500_dt = np.full_like(z500_ja, np.nan)
z200_dt = np.full_like(z200_ja, np.nan)
for j in range(len(map_lai)):
    for i in range(len(map_loi)):
        if np.sum(np.isfinite(z500_ja[:, j, i])) > 20:
            z500_dt[:, j, i] = detrend_1d(YR, z500_ja[:, j, i])
        if np.sum(np.isfinite(z200_ja[:, j, i])) > 20:
            z200_dt[:, j, i] = detrend_1d(YR, z200_ja[:, j, i])

# Correlation maps
print('  Computing correlation maps...', flush=True)
corr_z500, pval_z500 = corr_map_2d(phil_dt, z500_dt)
corr_z200, pval_z200 = corr_map_2d(phil_dt, z200_dt)
print('  Maps done', flush=True)

# Composite: top/bottom N_COMP years of MAM Phil SST
valid_i  = np.where(np.isfinite(phil_dt))[0]
sorted_i = valid_i[np.argsort(phil_dt[valid_i])]
low_i    = sorted_i[:N_COMP]
high_i   = sorted_i[-N_COMP:]

u_diff = np.nanmean(u850_ja[high_i], axis=0) - np.nanmean(u850_ja[low_i], axis=0)
v_diff = np.nanmean(v850_ja[high_i], axis=0) - np.nanmean(v850_ja[low_i], axis=0)

# Two-sample t-test for significance
t_pval = np.full((len(wu_lai), len(wu_loi)), np.nan)
for j in range(len(wu_lai)):
    for i in range(len(wu_loi)):
        uh = u850_ja[high_i, j, i]; ul = u850_ja[low_i, j, i]
        if np.isfinite(uh).all() and np.isfinite(ul).all():
            _, t_pval[j, i] = stats.ttest_ind(uh, ul)

print(f'  High Phil SST yrs: {YEARS[high_i]}')
print(f'  Low  Phil SST yrs: {YEARS[low_i]}')

# ============================================================
# 5. Plot
# ============================================================
proj = ccrs.PlateCarree()
fig  = plt.figure(figsize=(18, 13))
fig.suptitle('MAM Philippine Sea SST → JA Atmospheric Circulation (Dynamical Chain)',
             fontsize=13, fontweight='bold', y=0.995)

gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.38, wspace=0.28,
                       height_ratios=[1, 1.1])

# ----- Panel 1: Scatter Phil SST vs WNPSH -----
ax1 = fig.add_subplot(gs[0, 0])
ax1.scatter(phil_dt[m_sc], wnpsh_dt[m_sc], c='steelblue', s=45, alpha=0.7,
            edgecolors='k', lw=0.5, zorder=3)
for y, col in [(2018, 'red'), (1994, 'darkorange'), (2010, 'purple'), (2022, 'green')]:
    ki = list(YEARS).index(y)
    if np.isfinite(phil_dt[ki]) and np.isfinite(wnpsh_dt[ki]):
        ax1.scatter(phil_dt[ki], wnpsh_dt[ki], c=col, s=90, zorder=5,
                    edgecolors='k', lw=1)
        ax1.annotate(str(y), (phil_dt[ki], wnpsh_dt[ki]), fontsize=8,
                     color=col, xytext=(4, 3), textcoords='offset points')
xp   = np.linspace(phil_dt[m_sc].min(), phil_dt[m_sc].max(), 60)
sl0, ic0 = np.polyfit(phil_dt[m_sc], wnpsh_dt[m_sc], 1)
ax1.plot(xp, sl0 * xp + ic0, 'k--', lw=1.8)
ax1.axhline(0, color='gray', lw=0.7)
ax1.axvline(0, color='gray', lw=0.7)
ax1.set_xlabel('MAM Phil Sea SST anomaly (K)', fontsize=9)
ax1.set_ylabel('JA WNPSH (Z500 m, 20-30N 120-150E)', fontsize=8)
sig_str = '★' if p_wn < 0.05 else ''
ax1.set_title(f'Phil SST(MAM) vs WNPSH(JA Z500)\nr={r_wn:+.3f}  p={p_wn:.4f}  {sig_str}',
              fontsize=10, fontweight='bold')
for sp in ['top', 'right']: ax1.spines[sp].set_visible(False)

# Shared map helpers
map_ext     = [40, 175, -10, 80]
levels_corr = np.linspace(-0.6, 0.6, 13)
lon2d, lat2d = np.meshgrid(mlon, mlat)

def setup_map(ax):
    ax.set_extent(map_ext, crs=proj)
    ax.add_feature(cfeature.COASTLINE, lw=0.5)
    ax.add_feature(cfeature.BORDERS, lw=0.3, linestyle=':')
    gl = ax.gridlines(draw_labels=True, lw=0.3, color='gray',
                      alpha=0.5, linestyle='--')
    gl.top_labels = gl.right_labels = False
    gl.xlabel_style = {'size': 7}; gl.ylabel_style = {'size': 7}

def draw_boxes(ax):
    ax.plot([120, 150, 150, 120, 120], [5, 5, 20, 20, 5],
            'lime', lw=2.2, transform=proj, label='Phil Sea (5-20N)')
    ax.plot([120, 150, 150, 120, 120], [20, 20, 30, 30, 20],
            color='gold', lw=2.2, ls='--', transform=proj, label='WNPSH (20-30N)')

def add_stipple(ax, pval, lon2d, lat2d, thresh=0.05):
    sig   = pval < thresh
    slons = lon2d[sig]; slats = lat2d[sig]
    step  = max(1, len(slons) // 250)
    ax.scatter(slons[::step], slats[::step], s=2.5, c='k',
               transform=proj, alpha=0.55, marker='.', zorder=4)

def add_corr_cbar(fig, ax, cf):
    cb = plt.colorbar(cf, ax=ax, orientation='horizontal', pad=0.06,
                      shrink=0.9, label='Pearson r',
                      ticks=[-0.6, -0.4, -0.2, 0, 0.2, 0.4, 0.6])
    cb.ax.tick_params(labelsize=7)

# ----- Panel 2: Z500 correlation map -----
ax2 = fig.add_subplot(gs[0, 1], projection=proj)
setup_map(ax2)
cf2 = ax2.contourf(mlon, mlat, corr_z500, levels=levels_corr, cmap='RdBu_r',
                   transform=proj, extend='both')
add_stipple(ax2, pval_z500, lon2d, lat2d)
draw_boxes(ax2)
add_corr_cbar(fig, ax2, cf2)
ax2.set_title('Phil SST(MAM) vs JA Z500 (r)', fontsize=10, fontweight='bold')
ax2.legend(loc='lower left', fontsize=7, framealpha=0.8)

# ----- Panel 3: Z200 correlation map -----
ax3 = fig.add_subplot(gs[0, 2], projection=proj)
setup_map(ax3)
cf3 = ax3.contourf(mlon, mlat, corr_z200, levels=levels_corr, cmap='RdBu_r',
                   transform=proj, extend='both')
add_stipple(ax3, pval_z200, lon2d, lat2d)
draw_boxes(ax3)
add_corr_cbar(fig, ax3, cf3)
ax3.set_title('Phil SST(MAM) vs JA Z200 (r)', fontsize=10, fontweight='bold')

# ----- Panel 4 (bottom full width): 850hPa wind composite -----
ax4 = fig.add_subplot(gs[1, :], projection=proj)
ax4.set_extent([40, 175, 0, 70], crs=proj)
ax4.add_feature(cfeature.COASTLINE, lw=0.5)
ax4.add_feature(cfeature.LAND, facecolor='lightgray', alpha=0.25)
gl4 = ax4.gridlines(draw_labels=True, lw=0.3, color='gray',
                    alpha=0.5, linestyle='--')
gl4.top_labels = gl4.right_labels = False
gl4.xlabel_style = {'size': 7}; gl4.ylabel_style = {'size': 7}

# Shading: wind speed difference magnitude
spd_diff = np.sqrt(u_diff**2 + v_diff**2)
cf4 = ax4.contourf(wlon, wlat, spd_diff,
                   levels=np.linspace(0, 3, 13), cmap='YlOrRd',
                   transform=proj, alpha=0.8, extend='max')

# Contour lines of U_diff
cu = ax4.contour(wlon, wlat, u_diff,
                 levels=[-3, -2, -1, 1, 2, 3],
                 colors='navy', linewidths=0.9,
                 linestyles=['--','--','--','-','-','-'],
                 transform=proj, alpha=0.8)
ax4.clabel(cu, fmt='%+.0f m/s', fontsize=7)

# Quiver (wind vector composite difference)
skip  = 4
lon_q = wlon[::skip]; lat_q = wlat[::skip]
Ud    = u_diff[::skip, ::skip]
Vd    = v_diff[::skip, ::skip] if (has_v and not np.all(np.isnan(v_diff))) \
        else np.zeros_like(Ud)
ax4.quiver(lon_q, lat_q, Ud, Vd, transform=proj,
           scale=25, width=0.003, headwidth=4,
           color='k', alpha=0.85, zorder=5)

# Stipple: p < 0.1 (t-test for U850 difference)
wlon2d, wlat2d = np.meshgrid(wlon, wlat)
add_stipple(ax4, t_pval, wlon2d, wlat2d, thresh=0.1)

plt.colorbar(cf4, ax=ax4, orientation='vertical', shrink=0.65,
             label='|ΔV| (m/s)', pad=0.02).ax.tick_params(labelsize=8)

high_str = ', '.join(map(str, YEARS[high_i]))
low_str  = ', '.join(map(str, YEARS[low_i]))
ax4.set_title(
    f'JA 850hPa Wind Composite: High − Low MAM Phil Sea SST (top/bottom {N_COMP} yr)\n'
    f'High: {high_str}\nLow:  {low_str}',
    fontsize=9, fontweight='bold')

fig.text(0.01, 0.005,
         f'Phil SST(MAM) vs WNPSH(JA): r={r_wn:+.3f}  p={p_wn:.4f}  '
         f'{"★ significant" if p_wn<0.05 else "n.s."}   |   '
         f'Stipple: p<0.05 (corr maps), p<0.10 (wind composite)',
         fontsize=8, va='bottom', ha='left', color='dimgray')

out = f'{FIGDIR}/Fig_PhilSST_Dynamical_Chain.png'
plt.savefig(out, dpi=150, bbox_inches='tight')
plt.close()
print(f'\nSaved: {out}', flush=True)
print('All done.', flush=True)
