import os
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'

import numpy as np
import xarray as xr
from scipy import stats
from scipy.stats import zscore
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import warnings
warnings.filterwarnings('ignore')

# ── paths ─────────────────────────────────────────────────────────────────────
BASE    = '/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought'
GPH_DIR = '/data1/ERA5/pressure_level/monthly_1.0/geopotential/dataset'
SST_DIR = '/data1/ERA5/single_level/monthly_1.0/sea_surface_temperature'
U_DIR   = '/data1/ERA5/pressure_level/monthly_1.0/000.priors/v2/000.u_component_of_wind.priors'
V_DIR   = '/data1/ERA5/pressure_level/monthly_1.0/000.priors/v2/000.v_component_of_wind.priors'
_FQ     = f'{BASE}/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY'
FIG_DIR = _FQ

YEARS     = np.arange(1979, 2024)
N_COMP    = 10
CLIM_MASK = (YEARS >= 1990) & (YEARS <= 2020)

# ── helpers ───────────────────────────────────────────────────────────────────
def detrend_1d(yr, v):
    sl, ic = np.polyfit(yr, v, 1)
    return v - (sl * yr + ic)

def lwm_box(data3d, lat1d, lon1d, lat_s, lat_n, lon_w, lon_e):
    lm  = (lat1d >= lat_s) & (lat1d <= lat_n)
    om  = (lon1d >= lon_w) & (lon1d <= lon_e)
    sub = data3d[:, lm, :][:, :, om]
    w   = np.cos(np.deg2rad(lat1d[lm]))
    nt  = sub.shape[0]
    out = np.full(nt, np.nan)
    for t in range(nt):
        s  = sub[t]
        wt = np.broadcast_to(w[:, None], s.shape).copy().astype(float)
        wt[np.isnan(s)] = 0.0
        tw = wt.sum()
        if tw > 0:
            out[t] = np.nansum(s * wt) / tw
    return out

def corr_map_2d(pred_1d, field_3d):
    nt, nlat, nlon = field_3d.shape
    r_map = np.full((nlat, nlon), np.nan)
    p_map = np.full((nlat, nlon), np.nan)
    ok0   = np.isfinite(pred_1d)
    for i in range(nlat):
        for j in range(nlon):
            v  = field_3d[:, i, j]
            ok = ok0 & np.isfinite(v)
            if ok.sum() < 5:
                continue
            r, p = stats.pearsonr(pred_1d[ok], v[ok])
            r_map[i, j] = r
            p_map[i, j] = p
    return r_map, p_map

def add_stipple(ax, pmap, lons, lats, pthresh=0.10, density=2):
    lo2, la2 = np.meshgrid(lons, lats)
    mask = pmap < pthresh
    ax.scatter(lo2[mask][::density], la2[mask][::density],
               transform=ccrs.PlateCarree(), s=1.2, c='k',
               marker='.', alpha=.5, zorder=5)

def star(p):
    return '***' if p < .001 else '**' if p < .01 else '*' if p < .05 else ''

# ── load SST (MAM) ────────────────────────────────────────────────────────────
print('Loading SST MAM …')
sst_mam = []
lat_s = lon_s = None

for yr in YEARS:
    sl = []
    for mo in [3, 4, 5]:
        ds = xr.open_dataset(f'{SST_DIR}/ERA5m_{yr}{mo:02d}.nc')
        s  = ds['sst'].squeeze()
        if lat_s is None:
            lat_s = s.latitude.values
            lon_s = s.longitude.values
        sl.append(s.values)
        ds.close()
    sst_mam.append(np.nanmean(sl, axis=0))

sst_mam  = np.array(sst_mam)
phil_raw = lwm_box(sst_mam, lat_s, lon_s, 5, 20, 120, 150)
phil_dt  = detrend_1d(YEARS, phil_raw)

# ── load GPH 500 hPa (JA) ────────────────────────────────────────────────────
print('Loading GPH 500 hPa …')
gph500_JA = []
lat_g = lon_g = None

for yr in YEARS:
    sl = []
    for mo in [7, 8]:
        ds = xr.open_dataset(f'{GPH_DIR}/ERA5m_{yr}{mo:02d}.nc')
        z  = ds['z'].squeeze()
        if lat_g is None:
            lat_g = z.latitude.values
            lon_g = z.longitude.values
        lv = 'level' if 'level' in z.dims else 'pressure_level'
        sl.append(z.sel({lv: 500}).values / 9.80665)
        ds.close()
    gph500_JA.append(np.mean(sl, axis=0))

gph500_JA = np.array(gph500_JA)
clim_z500 = np.mean(gph500_JA[CLIM_MASK], axis=0)

gph500_dt = np.empty_like(gph500_JA)
for _i in range(gph500_JA.shape[1]):
    for _j in range(gph500_JA.shape[2]):
        gph500_dt[:, _i, _j] = detrend_1d(YEARS, gph500_JA[:, _i, _j])

r_z500, p_z500 = corr_map_2d(phil_dt, gph500_dt)

# ── load U200 (JA) → EAJI ─────────────────────────────────────────────────────
print('Loading U200 for EAJI …')
u200_JA = []
lat_u = lon_u = None

for yr in YEARS:
    sl = []
    for mo in [7, 8]:
        ds = xr.open_dataset(f'{U_DIR}/ERA5m_{yr}{mo:02d}.nc')
        u  = ds['u'].squeeze()
        if lat_u is None:
            lat_u = u.latitude.values
            lon_u = u.longitude.values
        lv = 'level' if 'level' in u.dims else 'pressure_level'
        sl.append(u.sel({lv: 200}).values)
        ds.close()
    u200_JA.append(np.mean(sl, axis=0))

u200_JA = np.array(u200_JA)

# EAJI = U200(40-50N) - U200(30-40N), 90-150E, cos(lat) weighted
def eaji_from_u200(u3d, lat1d, lon1d):
    lon_m = (lon1d >= 90) & (lon1d <= 150)
    lat_n = (lat1d >= 40) & (lat1d <= 50)
    lat_s = (lat1d >= 30) & (lat1d <= 40)
    w_n   = np.cos(np.deg2rad(lat1d[lat_n]))
    w_s   = np.cos(np.deg2rad(lat1d[lat_s]))
    un    = u3d[:, lat_n, :][:, :, lon_m]
    us    = u3d[:, lat_s, :][:, :, lon_m]
    north = np.average(un.mean(axis=2), weights=w_n, axis=1)
    south = np.average(us.mean(axis=2), weights=w_s, axis=1)
    return north - south

eaji_raw = eaji_from_u200(u200_JA, lat_u, lon_u)
eaji_dt  = detrend_1d(YEARS, eaji_raw)
r_pe, p_pe = stats.pearsonr(phil_dt, eaji_dt)

# ── load UV850 (JA) → wind composite ─────────────────────────────────────────
print('Loading UV850 …')
u850_JA, v850_JA = [], []
lat_w = lon_w_arr = None

for yr in YEARS:
    su, sv = [], []
    for mo in [7, 8]:
        dsu = xr.open_dataset(f'{U_DIR}/ERA5m_{yr}{mo:02d}.nc')
        dsv = xr.open_dataset(f'{V_DIR}/ERA5m_{yr}{mo:02d}.nc')
        u   = dsu['u'].squeeze(); v = dsv['v'].squeeze()
        if lat_w is None:
            lat_w = u.latitude.values
            lon_w_arr = u.longitude.values
        lv = 'level' if 'level' in u.dims else 'pressure_level'
        su.append(u.sel({lv: 850}).values)
        sv.append(v.sel({lv: 850}).values)
        dsu.close(); dsv.close()
    u850_JA.append(np.mean(su, axis=0))
    v850_JA.append(np.mean(sv, axis=0))

u850_JA = np.array(u850_JA)
v850_JA = np.array(v850_JA)

idx_sort = np.argsort(phil_dt)
idx_hi   = idx_sort[-N_COMP:]
idx_lo   = idx_sort[:N_COMP]
du = np.mean(u850_JA[idx_hi], axis=0) - np.mean(u850_JA[idx_lo], axis=0)
dv = np.mean(v850_JA[idx_hi], axis=0) - np.mean(v850_JA[idx_lo], axis=0)
dspd = np.sqrt(du**2 + dv**2)

p_wind = np.zeros(du.shape)
for i in range(du.shape[0]):
    for j in range(du.shape[1]):
        _, pu = stats.ttest_ind(u850_JA[idx_hi, i, j], u850_JA[idx_lo, i, j])
        _, pv = stats.ttest_ind(v850_JA[idx_hi, i, j], v850_JA[idx_lo, i, j])
        p_wind[i, j] = min(pu, pv)

# ── figure style ──────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 11,
    'axes.titlesize': 12, 'axes.labelsize': 11,
    'xtick.labelsize': 10, 'ytick.labelsize': 10,
    'legend.fontsize': 10, 'figure.dpi': 150,
})

fig = plt.figure(figsize=(14, 9.0))
gs  = gridspec.GridSpec(2, 2, figure=fig,
                         top=.955, bottom=.07,
                         left=.04, right=.97,
                         hspace=.30, wspace=.14)
proj    = ccrs.PlateCarree()
feat_kw = dict(linewidth=.5, edgecolor='#444444')

# ── (a) Phil SST(MAM) × JA Z500 correlation ──────────────────────────────────
ax_a = fig.add_subplot(gs[0, 0], projection=proj)
ax_a.set_extent([60, 180, 5, 70], crs=proj)
ax_a.add_feature(cfeature.COASTLINE, **feat_kw)
ax_a.add_feature(cfeature.BORDERS,   **feat_kw)

lv_a = np.arange(-0.7, 0.71, 0.1)
cf_a = ax_a.contourf(lon_g, lat_g, r_z500, levels=lv_a,
                      cmap='RdBu_r', extend='both', transform=proj)
add_stipple(ax_a, p_z500, lon_g, lat_g, pthresh=0.10)
cs_a = ax_a.contour(lon_g, lat_g, clim_z500,
                     levels=[5760, 5820, 5880],
                     colors='k', linewidths=.7,
                     linestyles=[':', '--', '-'], transform=proj)
ax_a.clabel(cs_a, fmt='%d', fontsize=7, inline=True)

# Phil Sea box
ax_a.add_patch(Rectangle((120, 5), 30, 15, lw=1.8,
                           edgecolor='#C62828', facecolor='none',
                           transform=proj, zorder=6))
ax_a.text(135, 22, 'Phil Sea', transform=proj, ha='center',
           fontsize=10, color='#C62828', fontweight='bold')

# WNPSH reference box
ax_a.add_patch(Rectangle((110, 20), 40, 15, lw=1.5,
                           edgecolor='#1565C0', facecolor='none',
                           linestyle='--', transform=proj, zorder=6))
ax_a.text(130, 37, 'WNPSH', transform=proj, ha='center',
           fontsize=9, color='#1565C0')

ax_a.set_title('(a) Phil SST(MAM) × JA Z500 correlation', fontweight='bold')
gl_a = ax_a.gridlines(draw_labels=True, lw=.4, color='#aaa', ls='--')
gl_a.top_labels = gl_a.right_labels = False
gl_a.xlabel_style = gl_a.ylabel_style = {'size': 9}

pos_a = ax_a.get_position()
cax_a = fig.add_axes([pos_a.x0 + .01, pos_a.y0 - .038,
                       pos_a.width - .02, .022])
cb_a  = fig.colorbar(cf_a, cax=cax_a, orientation='horizontal',
                      ticks=np.arange(-0.6, 0.7, 0.2))
cb_a.set_label('Pearson r', fontsize=9)
cb_a.ax.tick_params(labelsize=8)

# ── (b) 850 hPa wind composite High−Low Phil SST ─────────────────────────────
ax_b = fig.add_subplot(gs[0, 1], projection=proj)
ax_b.set_extent([60, 180, 5, 60], crs=proj)
ax_b.add_feature(cfeature.COASTLINE, **feat_kw)
ax_b.add_feature(cfeature.BORDERS,   **feat_kw)

lv_b = np.arange(0, 4.01, 0.5)
cf_b = ax_b.contourf(lon_w_arr, lat_w, dspd, levels=lv_b,
                      cmap='YlOrRd', extend='max', transform=proj)
add_stipple(ax_b, p_wind, lon_w_arr, lat_w, pthresh=0.10)

step = 4
lo2, la2 = np.meshgrid(lon_w_arr[::step], lat_w[::step])
ax_b.quiver(lo2, la2, du[::step, ::step], dv[::step, ::step],
             transform=proj, scale=30, width=.003, headwidth=4,
             color='#1A237E', zorder=5)

ax_b.add_patch(Rectangle((120, 5), 30, 15, lw=1.8,
                           edgecolor='#C62828', facecolor='none',
                           transform=proj, zorder=6))
ax_b.text(135, 22, 'Phil Sea', transform=proj, ha='center',
           fontsize=10, color='#C62828', fontweight='bold')

ax_b.set_title('(b) 850 hPa wind composite: High − Low Phil SST(MAM)',
               fontweight='bold')
gl_b = ax_b.gridlines(draw_labels=True, lw=.4, color='#aaa', ls='--')
gl_b.top_labels = gl_b.right_labels = False
gl_b.xlabel_style = gl_b.ylabel_style = {'size': 9}

pos_b = ax_b.get_position()
cax_b = fig.add_axes([pos_b.x0 + .01, pos_b.y0 - .038,
                       pos_b.width - .02, .022])
cb_b  = fig.colorbar(cf_b, cax=cax_b, orientation='horizontal')
cb_b.set_label('Wind speed difference (m s$^{-1}$)', fontsize=9)
cb_b.ax.tick_params(labelsize=8)

# ── (c) Phil SST vs EAJI scatter ─────────────────────────────────────────────
ax_c = fig.add_subplot(gs[1, 0])

cmap_yr = plt.cm.viridis
norm_yr = plt.Normalize(YEARS.min(), YEARS.max())
sl_c, ic_c = np.polyfit(phil_dt, eaji_dt, 1)
x_fit = np.linspace(phil_dt.min(), phil_dt.max(), 100)

sc = ax_c.scatter(phil_dt, eaji_dt, c=YEARS, cmap=cmap_yr, norm=norm_yr,
                   s=38, zorder=4, edgecolors='k', linewidths=.4)
ax_c.plot(x_fit, sl_c * x_fit + ic_c,
           color='#B71C1C', lw=1.8, ls='--', zorder=3)
ax_c.axhline(0, color='#888', lw=.7)
ax_c.axvline(0, color='#888', lw=.7)

for yi, (px, ey) in enumerate(zip(phil_dt, eaji_dt)):
    if YEARS[yi] in [1994, 2003, 2013, 2018, 2022]:
        ax_c.annotate(str(YEARS[yi]), (px, ey),
                       textcoords='offset points', xytext=(4, 4),
                       fontsize=8.5, color='#333')

cb_c = fig.colorbar(sc, ax=ax_c, pad=.02, shrink=.85)
cb_c.set_label('Year', fontsize=9)
cb_c.ax.tick_params(labelsize=8)

ax_c.text(.04, .96, f'r = {r_pe:+.2f}{star(p_pe)}',
           transform=ax_c.transAxes, va='top', fontsize=12,
           fontweight='bold', color='#B71C1C')
ax_c.set_xlabel('Phil SST anomaly (K, MAM, detrended)', fontsize=11)
ax_c.set_ylabel('EAJI (m s$^{-1}$, JA, detrended)', fontsize=11)
ax_c.set_title('(c) Phil SST(MAM) vs EAJI(JA)', fontweight='bold')
ax_c.spines[['top', 'right']].set_visible(False)

# ── (d) Phil SST & EAJI time series ──────────────────────────────────────────
ax_d = fig.add_subplot(gs[1, 1])

phil_z = zscore(phil_raw)
eaji_z = zscore(eaji_raw)

sl_p, ic_p, *_ = stats.linregress(YEARS, phil_z)
sl_e, ic_e, *_ = stats.linregress(YEARS, eaji_z)
_, p_tp = stats.pearsonr(YEARS, phil_z)
_, p_te = stats.pearsonr(YEARS, eaji_z)

ax_d.plot(YEARS, phil_z, color='#C62828', lw=1.5, marker='o', ms=3.0,
           label='Phil SST (MAM)')
ax_d.plot(YEARS, eaji_z, color='#2E7D32', lw=1.5, marker='s', ms=3.0,
           label='EAJI (JA)')
ax_d.plot(YEARS, sl_p * YEARS + ic_p, color='#C62828', lw=1.5, ls='--')
ax_d.plot(YEARS, sl_e * YEARS + ic_e, color='#2E7D32', lw=1.5, ls='--')
ax_d.axhline(0, color='#888', lw=.7, ls='--')

r_pe_raw, p_pe_raw = stats.pearsonr(phil_raw, eaji_raw)
ax_d.text(.03, .97,
           f'Phil SST trend: {sl_p*10:+.2f} σ/dec{star(p_tp)}\n'
           f'EAJI trend:     {sl_e*10:+.2f} σ/dec{star(p_te)}\n'
           f'r(Phil SST, EAJI) = {r_pe_raw:+.2f}{star(p_pe_raw)}',
           transform=ax_d.transAxes, va='top', fontsize=10,
           fontweight='bold',
           bbox=dict(fc='none', ec='none'))
ax_d.legend(frameon=False, ncol=2, loc='lower right')
ax_d.set_xlabel('Year', fontsize=11)
ax_d.set_ylabel('Standardized index (σ)', fontsize=11)
ax_d.set_title('(d) Phil SST(MAM) & EAJI(JA) time series', fontweight='bold')
ax_d.spines[['top', 'right']].set_visible(False)

# ── save ──────────────────────────────────────────────────────────────────────
os.makedirs(FIG_DIR, exist_ok=True)
out = f'{FIG_DIR}/Fig5_PhilSST_EAJI.png'
fig.savefig(out, dpi=200, bbox_inches='tight')
print(f'Saved → {out}')
plt.close()
