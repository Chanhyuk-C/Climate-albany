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
from matplotlib.lines import Line2D
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import glob, warnings
warnings.filterwarnings('ignore')

# ── paths ────────────────────────────────────────────────────────────────────
BASE    = '/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought'
GPH_DIR = '/data1/ERA5/pressure_level/monthly_1.0/geopotential/dataset'
SST_DIR = '/data1/ERA5/single_level/monthly_1.0/sea_surface_temperature'
U_DIR   = '/data1/ERA5/pressure_level/monthly_1.0/000.priors/v2/000.u_component_of_wind.priors'
V_DIR   = '/data1/ERA5/pressure_level/monthly_1.0/000.priors/v2/000.v_component_of_wind.priors'
_FQ     = f'{BASE}/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY'
FIG_DIR = _FQ

YEARS     = np.arange(1979, 2024)
N_COMP    = 10      # composite top/bottom N years
CLIM_MASK = (YEARS >= 1990) & (YEARS <= 2020)

# ── helpers ──────────────────────────────────────────────────────────────────
def detrend_1d(yr, v):
    sl, ic = np.polyfit(yr, v, 1)
    return v - (sl * yr + ic)

def lwm(data2d, lat1d):
    """latitude-weighted mean over 2-D array (lat, lon)"""
    w = np.cos(np.deg2rad(lat1d))
    return np.average(data2d, weights=w[:, None], axis=0).mean()

def lwm_box(data3d, lat1d, lon1d, lat_s, lat_n, lon_w, lon_e):
    """NaN-safe lat-weighted box-mean of 3-D (time, lat, lon)"""
    lm = (lat1d >= lat_s) & (lat1d <= lat_n)
    om = (lon1d >= lon_w) & (lon1d <= lon_e)
    sub = data3d[:, lm, :][:, :, om]   # (time, nlat_box, nlon_box)
    w   = np.cos(np.deg2rad(lat1d[lm]))  # (nlat_box,)
    nt  = sub.shape[0]
    out = np.full(nt, np.nan)
    for t in range(nt):
        s = sub[t]                          # (nlat_box, nlon_box)
        wt = np.broadcast_to(w[:, None], s.shape).copy().astype(float)
        wt[np.isnan(s)] = 0.0
        total_w = wt.sum()
        if total_w > 0:
            out[t] = np.nansum(s * wt) / total_w
    return out

def corr_map_2d(pred_1d, field_3d):
    """Pearson r between 1-D predictor and 3-D (time,lat,lon) field"""
    nt, nlat, nlon = field_3d.shape
    r_map = np.full((nlat, nlon), np.nan)
    p_map = np.full((nlat, nlon), np.nan)
    pred_ok = np.isfinite(pred_1d)
    if pred_ok.sum() < 5:
        return r_map, p_map
    for i in range(nlat):
        for j in range(nlon):
            v = field_3d[:, i, j]
            ok = pred_ok & np.isfinite(v)
            if ok.sum() < 5:
                continue
            r, p = stats.pearsonr(pred_1d[ok], v[ok])
            r_map[i, j] = r
            p_map[i, j] = p
    return r_map, p_map

def add_stipple(ax, pmap, lons, lats, pthresh=0.10, density=2):
    lons2, lats2 = np.meshgrid(lons, lats)
    mask = pmap < pthresh
    ax.scatter(lons2[mask][::density], lats2[mask][::density],
               transform=ccrs.PlateCarree(), s=1.2, c='k',
               marker='.', alpha=.5, zorder=5)

def star(p):
    return '***' if p < .001 else '**' if p < .01 else '*' if p < .05 else ''

# ── load monthly GPH ─────────────────────────────────────────────────────────
print('Loading GPH 200/250/500 hPa monthly …')
gph200_JA = []
gph250_JA = []
gph500_JA = []
lat_g = lon_g = None

for yr in YEARS:
    slices200, slices250, slices500 = [], [], []
    for mo in [7, 8]:  # JA
        f = f'{GPH_DIR}/ERA5m_{yr}{mo:02d}.nc'
        ds = xr.open_dataset(f)
        z  = ds['z'].squeeze()
        if lat_g is None:
            lat_g = z.latitude.values
            lon_g = z.longitude.values
        lv_name = 'level' if 'level' in z.dims else 'pressure_level'
        slices200.append(z.sel({lv_name: 200}).values / 9.80665)
        slices250.append(z.sel({lv_name: 250}).values / 9.80665)
        slices500.append(z.sel({lv_name: 500}).values / 9.80665)
        ds.close()
    gph200_JA.append(np.mean(slices200, axis=0))
    gph250_JA.append(np.mean(slices250, axis=0))
    gph500_JA.append(np.mean(slices500, axis=0))

gph200_JA = np.array(gph200_JA)   # (nyear, nlat, nlon)
gph250_JA = np.array(gph250_JA)
gph500_JA = np.array(gph500_JA)

# ── TEHD index (Jeong et al. 2025, Sci.Adv.) ─────────────────────────────────
# 1) GPH250 JA anomalies (remove all-year mean)
# 2) Box-mean over ER(30-65E,50-70N) & NEA(85-120E,30-50N)
# 3) Z-score each (1979-2022 base: first 44 years)
# 4) Average → raw TEHD
# 5) Scale by mean regression coef of raw TEHD vs GPH250 anom over core boxes
print('Computing TEHD (Jeong et al. 2025) …')
gph250_anom = gph250_JA - np.mean(gph250_JA, axis=0, keepdims=True)

er_raw  = lwm_box(gph250_anom, lat_g, lon_g, 50, 70, 30, 65)
nea_raw = lwm_box(gph250_anom, lat_g, lon_g, 30, 50, 85, 120)

# z-score over 1979-2022 base period (first 44 years if YEARS starts at 1979)
base = (YEARS >= 1979) & (YEARS <= 2022)
er_z   = (er_raw  - er_raw[base].mean())  / er_raw[base].std()
nea_z  = (nea_raw - nea_raw[base].mean()) / nea_raw[base].std()
tehd_raw = (er_z + nea_z) / 2.0

# scaling: mean regression coef of tehd_raw → GPH250 anom in ER & NEA boxes
reg_er,  _ = np.polyfit(tehd_raw, er_raw,  1), None
reg_nea, _ = np.polyfit(tehd_raw, nea_raw, 1), None
scale = (np.polyfit(tehd_raw, er_raw, 1)[0] +
         np.polyfit(tehd_raw, nea_raw, 1)[0]) / 2.0
tehd = tehd_raw * scale   # units: m (GPH250 anomaly equivalent)

# ── ZE from GPH (SAH east edge - WNPSH west edge, 25-35N) ────────────────────
print('Computing ZE from GPH …')
def compute_ze(z200_3d, z500_3d, lat1d, lon1d):
    """ZE = SAH east edge (z200>=12480) - WNPSH west edge (z500>=5880), 25-35N"""
    lat_m = (lat1d >= 25) & (lat1d <= 35)
    lon_e100 = lon1d >= 100
    w = np.cos(np.deg2rad(lat1d[lat_m]))
    nyear = z200_3d.shape[0]
    ze = np.full(nyear, np.nan)
    for i in range(nyear):
        # SAH east edge per lat
        sah_east_lons = []
        for li, lat_idx in enumerate(np.where(lat_m)[0]):
            row = z200_3d[i, lat_idx, :]
            valid = np.where(row >= 12480)[0]
            if len(valid):
                sah_east_lons.append((lon1d[valid[-1]], w[li]))
            else:
                sah_east_lons.append((lon1d[0], w[li]))  # fallback: west boundary
        sah_e = np.average([v for v, _ in sah_east_lons],
                           weights=[ww for _, ww in sah_east_lons])
        # WNPSH west edge per lat (lon>=100E)
        wnp_west_lons = []
        for li, lat_idx in enumerate(np.where(lat_m)[0]):
            row = z500_3d[i, lat_idx, :]
            row_e = row.copy(); row_e[~lon_e100] = 0  # mask west of 100E
            valid = np.where(row_e >= 5880)[0]
            if len(valid):
                wnp_west_lons.append((lon1d[valid[0]], w[li]))
            else:
                wnp_west_lons.append((lon1d[-1], w[li]))  # fallback: east boundary
        wnp_w = np.average([v for v, _ in wnp_west_lons],
                            weights=[ww for _, ww in wnp_west_lons])
        ze[i] = sah_e - wnp_w
    return ze

ze_raw = compute_ze(gph200_JA, gph500_JA, lat_g, lon_g)

# detrend both
tehd_dt = detrend_1d(YEARS, tehd)
ze_dt   = detrend_1d(YEARS, ze_raw)

# ── Phil Sea SST (MAM) ───────────────────────────────────────────────────────
print('Loading SST MAM …')
sst_mam = []
lat_s = lon_s = None

for yr in YEARS:
    sl = []
    for mo in [3, 4, 5]:
        f = f'{SST_DIR}/ERA5m_{yr}{mo:02d}.nc'
        ds = xr.open_dataset(f)
        s  = ds['sst'].squeeze()
        if lat_s is None:
            lat_s = s.latitude.values
            lon_s = s.longitude.values
        sl.append(s.values)
        ds.close()
    sst_mam.append(np.nanmean(sl, axis=0))

sst_mam = np.array(sst_mam)

# Phil Sea index: 5-20N, 120-150E
phil_raw = lwm_box(sst_mam, lat_s, lon_s, 5, 20, 120, 150)
phil_dt  = detrend_1d(YEARS, phil_raw)

# ── Phil SST × JA Z500 correlation map ───────────────────────────────────────
print('Correlating Phil SST with Z500 …')
nyear, nlat_g, nlon_g = gph500_JA.shape
gph500_dt = np.empty_like(gph500_JA)
for _i in range(nlat_g):
    for _j in range(nlon_g):
        gph500_dt[:, _i, _j] = detrend_1d(YEARS, gph500_JA[:, _i, _j])

r_z500, p_z500 = corr_map_2d(phil_dt, gph500_dt)

# ── 850 hPa wind composite (High−Low Phil SST) ───────────────────────────────
print('Loading UV850 …')
u850_JA, v850_JA = [], []
lat_w = lon_w = None

for yr in YEARS:
    us, vs = [], []
    for mo in [7, 8]:
        fu = f'{U_DIR}/ERA5m_{yr}{mo:02d}.nc'
        fv = f'{V_DIR}/ERA5m_{yr}{mo:02d}.nc'
        dsu = xr.open_dataset(fu); dsv = xr.open_dataset(fv)
        u = dsu['u'].squeeze(); v = dsv['v'].squeeze()
        if lat_w is None:
            lat_w = u.latitude.values; lon_w = u.longitude.values
        lv_name = 'level' if 'level' in u.dims else 'pressure_level'
        us.append(u.sel({lv_name: 850}).values)
        vs.append(v.sel({lv_name: 850}).values)
        dsu.close(); dsv.close()
    u850_JA.append(np.mean(us, axis=0))
    v850_JA.append(np.mean(vs, axis=0))

u850_JA = np.array(u850_JA)
v850_JA = np.array(v850_JA)

# composite
idx_sort  = np.argsort(phil_dt)
idx_hi    = idx_sort[-N_COMP:]
idx_lo    = idx_sort[:N_COMP]

du = np.mean(u850_JA[idx_hi], axis=0) - np.mean(u850_JA[idx_lo], axis=0)
dv = np.mean(v850_JA[idx_hi], axis=0) - np.mean(v850_JA[idx_lo], axis=0)
dspd = np.sqrt(du**2 + dv**2)

# t-test for stipple
p_wind = np.zeros(du.shape)
for i in range(du.shape[0]):
    for j in range(du.shape[1]):
        _, pu = stats.ttest_ind(u850_JA[idx_hi, i, j], u850_JA[idx_lo, i, j])
        _, pv = stats.ttest_ind(v850_JA[idx_hi, i, j], v850_JA[idx_lo, i, j])
        p_wind[i, j] = min(pu, pv)

# ── TEHD composite Z200 ───────────────────────────────────────────────────────
idx_t = np.argsort(tehd_dt)
idx_t_hi = idx_t[-N_COMP:]
idx_t_lo = idx_t[:N_COMP]

dz250 = np.mean(gph250_anom[idx_t_hi], axis=0) - np.mean(gph250_anom[idx_t_lo], axis=0)

# t-test
p_z250 = np.zeros(dz250.shape)
for i in range(dz250.shape[0]):
    for j in range(dz250.shape[1]):
        _, p_z250[i, j] = stats.ttest_ind(gph250_anom[idx_t_hi, i, j],
                                            gph250_anom[idx_t_lo, i, j])

clim_z250 = np.mean(gph250_JA[CLIM_MASK], axis=0)

# ── figure style (Fig1 basis) ─────────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 11,
    'axes.titlesize': 12,
    'axes.labelsize': 11,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi': 150,
})

# ── layout ────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(14, 9.0))
gs  = gridspec.GridSpec(2, 2, figure=fig,
                         top=.955, bottom=.07,
                         left=.04, right=.97,
                         hspace=.28, wspace=.14)

proj = ccrs.PlateCarree()
feat_kw = dict(linewidth=.5, edgecolor='#444444')

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# (a) TEHD composite Z200
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ax_a = fig.add_subplot(gs[0, 0], projection=proj)
ax_a.set_extent([0, 150, 15, 80], crs=proj)
ax_a.add_feature(cfeature.COASTLINE, **feat_kw)
ax_a.add_feature(cfeature.BORDERS, **feat_kw)

lv_a = np.arange(-120, 121, 20)
cf_a = ax_a.contourf(lon_g, lat_g, dz250, levels=lv_a,
                      cmap='RdBu_r', extend='both', transform=proj)
add_stipple(ax_a, p_z250, lon_g, lat_g, pthresh=0.10)

# climatology contour (GPH250)
cs_a = ax_a.contour(lon_g, lat_g, clim_z250,
                     levels=[10200, 10400, 10600, 10800, 11000],
                     colors='k', linewidths=.7, transform=proj)
ax_a.clabel(cs_a, fmt='%d', fontsize=7, inline=True)

# TEHD boxes
for (x0, y0, w, h, label) in [
    (30, 50, 35, 20, 'ER'), (85, 30, 35, 20, 'NEA')
]:
    ax_a.add_patch(Rectangle((x0, y0), w, h,
                               lw=1.8, edgecolor='#6A0DAD',
                               facecolor='none', transform=proj, zorder=6))
    ax_a.text(x0 + w/2, y0 + h + 1.5, label,
              transform=proj, ha='center', va='bottom',
              fontsize=10, color='#6A0DAD', fontweight='bold')

ax_a.set_title('(a) Z250 composite: High − Low TEHD', fontweight='bold')
gl_a = ax_a.gridlines(draw_labels=True, lw=.4, color='#aaa', ls='--')
gl_a.top_labels = gl_a.right_labels = False
gl_a.xlabel_style = gl_a.ylabel_style = {'size': 9}

# colorbar (a)
pos_a = ax_a.get_position()
cax_a = fig.add_axes([pos_a.x0 + .01, pos_a.y0 - .038,
                       pos_a.width - .02, .022])
cb_a  = fig.colorbar(cf_a, cax=cax_a, orientation='horizontal')
cb_a.set_label('Z250 anomaly difference (m)', fontsize=9)
cb_a.ax.tick_params(labelsize=8)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# (b) Phil SST(MAM) × JA Z500 correlation map
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ax_b = fig.add_subplot(gs[0, 1], projection=proj)
ax_b.set_extent([60, 180, 5, 70], crs=proj)
ax_b.add_feature(cfeature.COASTLINE, **feat_kw)
ax_b.add_feature(cfeature.BORDERS, **feat_kw)

lv_b = np.arange(-0.7, 0.71, 0.1)
cf_b = ax_b.contourf(lon_g, lat_g, r_z500, levels=lv_b,
                      cmap='RdBu_r', extend='both', transform=proj)
add_stipple(ax_b, p_z500, lon_g, lat_g, pthresh=0.10)

# climatology Z500
clim_z500 = np.mean(gph500_JA[CLIM_MASK], axis=0)
cs_b = ax_b.contour(lon_g, lat_g, clim_z500,
                     levels=[5760, 5820, 5880],
                     colors='k', linewidths=.7, linestyles=[':', '--', '-'],
                     transform=proj)
ax_b.clabel(cs_b, fmt='%d', fontsize=7, inline=True)

# Phil Sea box (predictor) and WNPSH reference box
ax_b.add_patch(Rectangle((120, 5), 30, 15,
                           lw=1.8, edgecolor='#C62828',
                           facecolor='none', transform=proj, zorder=6))
ax_b.text(135, 21.5, 'Phil Sea', transform=proj, ha='center',
           fontsize=10, color='#C62828', fontweight='bold')

ax_b.add_patch(Rectangle((110, 20), 40, 15,
                           lw=1.5, edgecolor='#1565C0', linestyle='--',
                           facecolor='none', transform=proj, zorder=6))
ax_b.text(130, 36.5, 'WNPSH box', transform=proj, ha='center',
           fontsize=9, color='#1565C0')

ax_b.set_title('(b) Phil SST(MAM) × JA Z500 correlation', fontweight='bold')
gl_b = ax_b.gridlines(draw_labels=True, lw=.4, color='#aaa', ls='--')
gl_b.top_labels = gl_b.right_labels = False
gl_b.xlabel_style = gl_b.ylabel_style = {'size': 9}

pos_b = ax_b.get_position()
cax_b = fig.add_axes([pos_b.x0 + .01, pos_b.y0 - .038,
                       pos_b.width - .02, .022])
cb_b  = fig.colorbar(cf_b, cax=cax_b, orientation='horizontal',
                      ticks=np.arange(-0.6, 0.7, 0.2))
cb_b.set_label('Pearson r', fontsize=9)
cb_b.ax.tick_params(labelsize=8)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# (c) TEHD vs ZE scatter
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ax_c = fig.add_subplot(gs[1, 0])

r_c, p_c = stats.pearsonr(tehd_dt, ze_dt)
sl_c, ic_c = np.polyfit(tehd_dt, ze_dt, 1)
x_fit = np.linspace(tehd_dt.min(), tehd_dt.max(), 100)

cmap_yr = plt.cm.viridis
norm_yr = plt.Normalize(YEARS.min(), YEARS.max())
sc = ax_c.scatter(tehd_dt, ze_dt, c=YEARS, cmap=cmap_yr, norm=norm_yr,
                   s=38, zorder=4, edgecolors='k', linewidths=.4)
ax_c.plot(x_fit, sl_c * x_fit + ic_c,
           color='#B71C1C', lw=1.8, ls='--', zorder=3)
ax_c.axhline(0, color='#888', lw=.7); ax_c.axvline(0, color='#888', lw=.7)

# label key years
key_yrs = [1994, 2003, 2013, 2018, 2022]
for yi, (t, z) in enumerate(zip(tehd_dt, ze_dt)):
    yr = YEARS[yi]
    if yr in key_yrs:
        ax_c.annotate(str(yr), (t, z), textcoords='offset points',
                       xytext=(4, 4), fontsize=8.5, color='#333')

cbar_c = fig.colorbar(sc, ax=ax_c, pad=.02, shrink=.85)
cbar_c.set_label('Year', fontsize=9)
cbar_c.ax.tick_params(labelsize=8)

ax_c.text(.04, .96, f'r = {r_c:+.2f}{star(p_c)}',
           transform=ax_c.transAxes, va='top', fontsize=11,
           fontweight='bold', color='#B71C1C')
ax_c.set_xlabel('TEHD (detrended)', fontsize=11)
ax_c.set_ylabel('ZE (detrended, °lon)', fontsize=11)
ax_c.set_title('(c) TEHD vs ZE', fontweight='bold')
ax_c.spines[['top', 'right']].set_visible(False)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# (d) 850 hPa wind composite (High−Low Phil SST)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ax_d = fig.add_subplot(gs[1, 1], projection=proj)
ax_d.set_extent([60, 180, 5, 60], crs=proj)
ax_d.add_feature(cfeature.COASTLINE, **feat_kw)
ax_d.add_feature(cfeature.BORDERS, **feat_kw)

lv_d = np.arange(0, 4.01, 0.5)
cf_d = ax_d.contourf(lon_w, lat_w, dspd, levels=lv_d,
                      cmap='YlOrRd', extend='max', transform=proj)
add_stipple(ax_d, p_wind, lon_w, lat_w, pthresh=0.10)

# quiver (subsample)
step = 4
lo2, la2 = np.meshgrid(lon_w[::step], lat_w[::step])
qu = du[::step, ::step]
qv = dv[::step, ::step]
ax_d.quiver(lo2, la2, qu, qv, transform=proj,
             scale=30, width=.003, headwidth=4,
             color='#1A237E', zorder=5)

# Phil Sea box
ax_d.add_patch(Rectangle((120, 5), 30, 15,
                           lw=1.8, edgecolor='#C62828',
                           facecolor='none', transform=proj, zorder=6))
ax_d.text(135, 21.5, 'Phil Sea', transform=proj, ha='center',
           fontsize=10, color='#C62828', fontweight='bold')

ax_d.set_title(f'(d) 850 hPa wind composite: High − Low Phil SST(MAM)',
               fontweight='bold')
gl_d = ax_d.gridlines(draw_labels=True, lw=.4, color='#aaa', ls='--')
gl_d.top_labels = gl_d.right_labels = False
gl_d.xlabel_style = gl_d.ylabel_style = {'size': 9}

pos_d = ax_d.get_position()
cax_d = fig.add_axes([pos_d.x0 + .01, pos_d.y0 - .038,
                       pos_d.width - .02, .022])
cb_d  = fig.colorbar(cf_d, cax=cax_d, orientation='horizontal')
cb_d.set_label('Wind speed difference (m s$^{-1}$)', fontsize=9)
cb_d.ax.tick_params(labelsize=8)

# ── save ──────────────────────────────────────────────────────────────────────
os.makedirs(FIG_DIR, exist_ok=True)
out = f'{FIG_DIR}/Fig4_Driver_Mechanism.png'
fig.savefig(out, dpi=200, bbox_inches='tight')
print(f'Saved → {out}')
plt.close()
