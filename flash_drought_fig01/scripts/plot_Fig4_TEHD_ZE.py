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
from matplotlib.patches import Rectangle
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.colors as mcolors
import warnings
warnings.filterwarnings('ignore')

# ── paths ─────────────────────────────────────────────────────────────────────
BASE    = '/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought'
GPH_DIR = '/data1/ERA5/pressure_level/monthly_1.0/geopotential/dataset'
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
    lm = (lat1d >= lat_s) & (lat1d <= lat_n)
    om = (lon1d >= lon_w) & (lon1d <= lon_e)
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
    ok0 = np.isfinite(pred_1d)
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

# ── load GPH 200/250/500 hPa (JA mean) ───────────────────────────────────────
print('Loading GPH …')
gph200_JA, gph250_JA, gph500_JA = [], [], []
lat_g = lon_g = None

for yr in YEARS:
    s200, s250, s500 = [], [], []
    for mo in [7, 8]:
        ds = xr.open_dataset(f'{GPH_DIR}/ERA5m_{yr}{mo:02d}.nc')
        z  = ds['z'].squeeze()
        if lat_g is None:
            lat_g = z.latitude.values
            lon_g = z.longitude.values
        lv = 'level' if 'level' in z.dims else 'pressure_level'
        s200.append(z.sel({lv: 200}).values / 9.80665)
        s250.append(z.sel({lv: 250}).values / 9.80665)
        s500.append(z.sel({lv: 500}).values / 9.80665)
        ds.close()
    gph200_JA.append(np.mean(s200, axis=0))
    gph250_JA.append(np.mean(s250, axis=0))
    gph500_JA.append(np.mean(s500, axis=0))

gph200_JA = np.array(gph200_JA)
gph250_JA = np.array(gph250_JA)
gph500_JA = np.array(gph500_JA)

# ── TEHD index (Jeong et al. 2025) ───────────────────────────────────────────
print('Computing TEHD …')
gph250_anom = gph250_JA - np.mean(gph250_JA, axis=0, keepdims=True)
er_raw  = lwm_box(gph250_anom, lat_g, lon_g, 50, 70, 30, 65)
nea_raw = lwm_box(gph250_anom, lat_g, lon_g, 30, 50, 85, 120)
base    = (YEARS >= 1979) & (YEARS <= 2022)
er_z    = (er_raw  - er_raw[base].mean())  / er_raw[base].std()
nea_z   = (nea_raw - nea_raw[base].mean()) / nea_raw[base].std()
tehd_raw = (er_z + nea_z) / 2.0
scale   = (np.polyfit(tehd_raw, er_raw, 1)[0] +
           np.polyfit(tehd_raw, nea_raw, 1)[0]) / 2.0
tehd    = tehd_raw * scale      # units: m

# ── ZE index ─────────────────────────────────────────────────────────────────
print('Computing ZE …')
def compute_ze(z200_3d, z500_3d, lat1d, lon1d):
    lat_m    = (lat1d >= 25) & (lat1d <= 35)
    lon_e100 = lon1d >= 100
    w        = np.cos(np.deg2rad(lat1d[lat_m]))
    nyear    = z200_3d.shape[0]
    ze       = np.full(nyear, np.nan)
    for i in range(nyear):
        sah_e, wnp_w = [], []
        for li, li_idx in enumerate(np.where(lat_m)[0]):
            row = z200_3d[i, li_idx, :]
            v   = np.where(row >= 12480)[0]
            sah_e.append((lon1d[v[-1]] if len(v) else lon1d[0], w[li]))
            row2 = z500_3d[i, li_idx, :].copy()
            row2[~lon_e100] = 0
            v2  = np.where(row2 >= 5880)[0]
            wnp_w.append((lon1d[v2[0]] if len(v2) else lon1d[-1], w[li]))
        ze[i] = (np.average([a for a, _ in sah_e], weights=[b for _, b in sah_e]) -
                 np.average([a for a, _ in wnp_w], weights=[b for _, b in wnp_w]))
    return ze

ze_raw = compute_ze(gph200_JA, gph500_JA, lat_g, lon_g)

# detrend
tehd_dt = detrend_1d(YEARS, tehd)
ze_dt   = detrend_1d(YEARS, ze_raw)
r_tz, p_tz = stats.pearsonr(tehd_dt, ze_dt)

# ── TEHD composite Z250 (High−Low) ───────────────────────────────────────────
idx_sort = np.argsort(tehd_dt)
idx_hi   = idx_sort[-N_COMP:]
idx_lo   = idx_sort[:N_COMP]
dz250    = np.mean(gph250_anom[idx_hi], axis=0) - np.mean(gph250_anom[idx_lo], axis=0)
p_z250   = np.zeros(dz250.shape)
for i in range(dz250.shape[0]):
    for j in range(dz250.shape[1]):
        _, p_z250[i, j] = stats.ttest_ind(gph250_anom[idx_hi, i, j],
                                            gph250_anom[idx_lo, i, j])
clim_z250 = np.mean(gph250_JA[CLIM_MASK], axis=0)

# ── TEHD × Z200 correlation map ───────────────────────────────────────────────
print('Correlating TEHD with Z200 …')
gph200_dt = np.empty_like(gph200_JA)
for _i in range(gph200_JA.shape[1]):
    for _j in range(gph200_JA.shape[2]):
        gph200_dt[:, _i, _j] = detrend_1d(YEARS, gph200_JA[:, _i, _j])

r_z200, p_z200 = corr_map_2d(tehd_dt, gph200_dt)
clim_z200 = np.mean(gph200_JA[CLIM_MASK], axis=0)

# ── figure ────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 13,
    'axes.titlesize': 14, 'axes.labelsize': 13,
    'xtick.labelsize': 11, 'ytick.labelsize': 11,
    'legend.fontsize': 12, 'figure.dpi': 150,
})

fig = plt.figure(figsize=(14, 8.5))
gs  = gridspec.GridSpec(2, 2, figure=fig,
                         top=.960, bottom=.07,
                         left=.04, right=.97,
                         hspace=.18, wspace=.14)
proj     = ccrs.PlateCarree()
feat_kw  = dict(linewidth=.5, edgecolor='#444444')

# ── (a) TEHD composite Z250 ───────────────────────────────────────────────────
ax_a = fig.add_subplot(gs[0, 0], projection=proj)
ax_a.set_extent([0, 160, 20, 85], crs=proj)
ax_a.add_feature(cfeature.COASTLINE, **feat_kw)
ax_a.add_feature(cfeature.BORDERS,   **feat_kw)

lv_a  = np.arange(-120, 121, 20)
norm_a = mcolors.TwoSlopeNorm(vmin=-120, vcenter=0, vmax=120)
cf_a  = ax_a.contourf(lon_g, lat_g, dz250, levels=lv_a,
                       cmap='RdBu_r', norm=norm_a,
                       extend='both', transform=proj)
add_stipple(ax_a, p_z250, lon_g, lat_g, pthresh=0.10)
cs_a = ax_a.contour(lon_g, lat_g, clim_z250,
                     levels=[10200, 10400, 10600, 10800, 11000],
                     colors='k', linewidths=.7, transform=proj)
ax_a.clabel(cs_a, fmt='%d', fontsize=7, inline=True)

for (x0, y0, w, h, lbl, col) in [
    (30, 50, 35, 20, 'ER',  '#6A0DAD'),
    (85, 30, 35, 20, 'NEA', '#6A0DAD'),
]:
    ax_a.add_patch(Rectangle((x0, y0), w, h, lw=1.8,
                               edgecolor=col, facecolor='none',
                               transform=proj, zorder=6))
    ax_a.text(x0 + w/2, y0 + h + 2, lbl,
              transform=proj, ha='center', fontsize=10,
              color=col, fontweight='bold')

ax_a.set_title('(a) Z250 composite: High − Low TEHD', fontweight='bold')
gl = ax_a.gridlines(draw_labels=True, lw=.4, color='#aaa', ls='--')
gl.top_labels = gl.right_labels = False
gl.xlabel_style = gl.ylabel_style = {'size': 11}

pos_a = ax_a.get_position()
cax_a = fig.add_axes([pos_a.x0 + .01, pos_a.y0 - .040,
                       pos_a.width - .02, .022])
cb_a  = fig.colorbar(cf_a, cax=cax_a, orientation='horizontal')
cb_a.set_label('Z250 anomaly difference (m)', fontsize=11)
cb_a.ax.tick_params(labelsize=10)

# ── (b) TEHD × Z200 correlation map ──────────────────────────────────────────
ax_b = fig.add_subplot(gs[0, 1], projection=proj)
ax_b.set_extent([20, 160, 10, 60], crs=proj)
ax_b.add_feature(cfeature.COASTLINE, **feat_kw)
ax_b.add_feature(cfeature.BORDERS,   **feat_kw)

lv_b   = np.arange(-0.7, 0.71, 0.1)
norm_b = mcolors.TwoSlopeNorm(vmin=-0.7, vcenter=0, vmax=0.7)
cf_b   = ax_b.contourf(lon_g, lat_g, r_z200, levels=lv_b,
                        cmap='RdBu_r', norm=norm_b,
                        extend='both', transform=proj)
add_stipple(ax_b, p_z200, lon_g, lat_g, pthresh=0.10)
cs_b = ax_b.contour(lon_g, lat_g, clim_z200,
                     levels=[12480, 12520],
                     colors='k', linewidths=[1.2, .7], transform=proj)
ax_b.clabel(cs_b, fmt='%d', fontsize=7, inline=True)

# SAH box (25-35N, 40-100E approximate)
ax_b.add_patch(Rectangle((40, 25), 60, 10, lw=1.8,
                           edgecolor='#1565C0', facecolor='none',
                           linestyle='--', transform=proj, zorder=6))
ax_b.text(70, 36.5, 'SAH core', transform=proj, ha='center',
           fontsize=11, color='#1565C0')

ax_b.set_title('(b) TEHD × Z200 correlation (JA)', fontweight='bold')
gl_b = ax_b.gridlines(draw_labels=True, lw=.4, color='#aaa', ls='--')
gl_b.top_labels = gl_b.right_labels = False
gl_b.xlabel_style = gl_b.ylabel_style = {'size': 11}

pos_b = ax_b.get_position()
cax_b = fig.add_axes([pos_b.x0 + .01, pos_b.y0 - .040,
                       pos_b.width - .02, .022])
cb_b  = fig.colorbar(cf_b, cax=cax_b, orientation='horizontal',
                      ticks=np.arange(-0.6, 0.7, 0.2))
cb_b.set_label('Pearson r', fontsize=11)
cb_b.ax.tick_params(labelsize=10)

# ── (c) TEHD vs ZE scatter ────────────────────────────────────────────────────
ax_c = fig.add_subplot(gs[1, 0])

yr_mid   = int(np.median(YEARS))          # ~2001
cmap_yr  = plt.cm.RdBu_r
norm_yr  = mcolors.TwoSlopeNorm(vmin=YEARS.min(), vcenter=yr_mid, vmax=YEARS.max())
sl_c, ic_c = np.polyfit(tehd_dt, ze_dt, 1)
x_fit = np.linspace(tehd_dt.min(), tehd_dt.max(), 100)

sc = ax_c.scatter(tehd_dt, ze_dt, c=YEARS, cmap=cmap_yr, norm=norm_yr,
                   s=45, zorder=4, edgecolors='k', linewidths=.4)
ax_c.plot(x_fit, sl_c * x_fit + ic_c,
           color='#B71C1C', lw=1.8, ls='--', zorder=3)
ax_c.axhline(0, color='#888', lw=.7)
ax_c.axvline(0, color='#888', lw=.7)

for yi, (t, z) in enumerate(zip(tehd_dt, ze_dt)):
    if YEARS[yi] in [1994, 2003, 2013, 2018, 2022]:
        ax_c.annotate(str(YEARS[yi]), (t, z),
                       textcoords='offset points', xytext=(4, 4),
                       fontsize=8.5, color='#333')

cb_c = fig.colorbar(sc, ax=ax_c, pad=.02, shrink=.85,
                    ticks=[YEARS.min(), yr_mid, YEARS.max()])
cb_c.set_label('Year', fontsize=11)
cb_c.ax.tick_params(labelsize=10)

ax_c.text(.04, .96, f'r = {r_tz:+.2f}{star(p_tz)}',
           transform=ax_c.transAxes, va='top', fontsize=13,
           fontweight='bold', color='#B71C1C')
ax_c.set_xlabel('TEHD (detrended, m)', fontsize=13)
ax_c.set_ylabel('ZE (detrended, °lon)', fontsize=13)
ax_c.set_title('(c) TEHD vs ZE', fontweight='bold')
ax_c.spines[['top', 'right']].set_visible(False)

# ── (d) TEHD & ZE time series ─────────────────────────────────────────────────
ax_d = fig.add_subplot(gs[1, 1])

from scipy.stats import zscore
tehd_z = zscore(tehd)
ze_z   = zscore(ze_raw)

sl_t, ic_t, *_ = stats.linregress(YEARS, tehd_z)
sl_z, ic_z, *_ = stats.linregress(YEARS, ze_z)
_, p_t = stats.pearsonr(YEARS, tehd_z)
_, p_z = stats.pearsonr(YEARS, ze_z)

ax_d.plot(YEARS, tehd_z, color='#6A0DAD', lw=1.5, marker='o', ms=3.0,
           label='TEHD')
ax_d.plot(YEARS, ze_z,   color='#E65100', lw=1.5, marker='s', ms=3.0,
           label='ZE')
ax_d.plot(YEARS, sl_t * YEARS + ic_t, color='#6A0DAD', lw=1.5, ls='--')
ax_d.plot(YEARS, sl_z * YEARS + ic_z, color='#E65100', lw=1.5, ls='--')
ax_d.axhline(0, color='#888', lw=.7, ls='--')

ax_d.text(.03, .97,
           f'TEHD trend: {sl_t*10:+.2f} σ/dec{star(p_t)}\n'
           f'ZE trend:   {sl_z*10:+.2f} σ/dec{star(p_z)}',
           transform=ax_d.transAxes, va='top', fontsize=12,
           fontweight='bold',
           bbox=dict(fc='none', ec='none'))
ax_d.legend(frameon=False, ncol=2, loc='lower right')
ax_d.set_xlabel('Year', fontsize=13)
ax_d.set_ylabel('Standardized index (σ)', fontsize=13)
ax_d.set_title('(d) TEHD & ZE time series', fontweight='bold')
ax_d.spines[['top', 'right']].set_visible(False)

# ── save ──────────────────────────────────────────────────────────────────────
os.makedirs(FIG_DIR, exist_ok=True)
out = f'{FIG_DIR}/Fig4_TEHD_ZE.png'
fig.savefig(out, dpi=200, bbox_inches='tight')
print(f'Saved → {out}')
plt.close()
