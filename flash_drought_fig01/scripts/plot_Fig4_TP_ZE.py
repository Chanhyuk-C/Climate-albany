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
import matplotlib.colors as mcolors
from matplotlib.patches import Rectangle, FancyArrowPatch
import matplotlib.ticker as mticker
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import warnings
warnings.filterwarnings('ignore')

# ── paths ──────────────────────────────────────────────────────────────────────
BASE    = '/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought'
GPH_DIR = '/data1/ERA5/pressure_level/monthly_1.0/geopotential/dataset'
UWD_DIR = '/data1/ERA5/pressure_level/monthly_1.0/u_component_of_wind/dataset'
VWD_DIR = '/data1/ERA5/pressure_level/monthly_1.0/v_component_of_wind/dataset'
SP_DIR  = '/data1/ERA5/single_level/monthly_1.0/surface_pressure'
_FQ     = f'{BASE}/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY'
FIG_DIR = _FQ

YEARS     = np.arange(1979, 2024)
N_COMP    = 10
CLIM_MASK = (YEARS >= 1990) & (YEARS <= 2020)

# TP east domain
TP_LAT_S, TP_LAT_N = 28, 38
TP_LON_W, TP_LON_E = 90, 105

# Pressure levels to load for vertical cross-section (subset of available 37 levels)
XSEC_LEVS = [100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925]

# ── helpers ────────────────────────────────────────────────────────────────────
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

def make_composite(field3d, idx_hi, idx_lo):
    diff  = np.mean(field3d[idx_hi], axis=0) - np.mean(field3d[idx_lo], axis=0)
    pmap  = np.zeros(diff.shape)
    for i in range(diff.shape[0]):
        for j in range(diff.shape[1]):
            _, pmap[i, j] = stats.ttest_ind(field3d[idx_hi, i, j],
                                             field3d[idx_lo, i, j])
    return diff, pmap

def add_tibet(ax, sp_lat, sp_lon, sp_mean):
    ax.contourf(sp_lon, sp_lat, sp_mean,
                levels=[0, 70000],
                colors=['#9E9E9E'], alpha=0.35,
                transform=ccrs.PlateCarree(), zorder=3)
    ax.contour(sp_lon, sp_lat, sp_mean,
               levels=[70000],
               colors=['#424242'], linewidths=1.8,
               transform=ccrs.PlateCarree(), zorder=4)

def add_stipple(ax, pmap, lons, lats, pthresh=0.10, density=2):
    lo2, la2 = np.meshgrid(lons, lats)
    mask = pmap < pthresh
    ax.scatter(lo2[mask][::density], la2[mask][::density],
               transform=ccrs.PlateCarree(), s=1.2, c='k',
               marker='.', alpha=.5, zorder=5)

def add_tp_box(ax):
    ax.add_patch(Rectangle((TP_LON_W, TP_LAT_S),
                             TP_LON_E - TP_LON_W, TP_LAT_N - TP_LAT_S,
                             lw=2.0, edgecolor='#C62828', facecolor='none',
                             transform=ccrs.PlateCarree(), zorder=6))
    ax.text((TP_LON_W + TP_LON_E)/2, TP_LAT_S - 3, 'TP east',
            transform=ccrs.PlateCarree(), ha='center', fontsize=10,
            color='#C62828', fontweight='bold')

def star(p):
    return '***' if p < .001 else '**' if p < .01 else '*' if p < .05 else ''

# ── load surface pressure climatology (TP outline for maps) ──────────────────
print('Loading surface pressure climatology …')
sp_slices, sp_lat, sp_lon = [], None, None
for yr in [2000, 2005, 2010, 2015, 2020]:
    for mo in range(1, 13):
        ds = xr.open_dataset(f'{SP_DIR}/ERA5m_{yr}{mo:02d}.nc')
        sp = ds['sp'].squeeze()
        if sp_lat is None:
            sp_lat = sp.latitude.values
            sp_lon = sp.longitude.values
        sp_slices.append(sp.values)
        ds.close()
sp_mean = np.mean(sp_slices, axis=0)

# ── load JA GPH 200/500 and full vertical profile ────────────────────────────
print('Loading JA GPH (200/500 + cross-section levels) …')
gph200_JA, gph500_JA = [], []
# cross-section: shape (nyear, nlev, nlat, nlon) — averaged over lon 90-105E → (nyear, nlev, nlat)
gph_xsec_JA = []   # will be (nyear, nlev, nlat)
lat_g = lon_g = None
nlev_xs = len(XSEC_LEVS)

for yr in YEARS:
    s200, s500 = [], []
    sxs = []    # per-month cross-section slices at XSEC_LEVS
    for mo in [7, 8]:
        ds = xr.open_dataset(f'{GPH_DIR}/ERA5m_{yr}{mo:02d}.nc')
        z  = ds['z'].squeeze()
        if lat_g is None:
            lat_g = z.latitude.values
            lon_g = z.longitude.values
        lv = 'level' if 'level' in z.dims else 'pressure_level'
        s200.append(z.sel({lv: 200}).values / 9.80665)
        s500.append(z.sel({lv: 500}).values / 9.80665)
        # full vertical profile for cross-section
        z_xsec = z.sel({lv: XSEC_LEVS}).values / 9.80665   # (nlev, nlat, nlon)
        sxs.append(z_xsec)
        ds.close()
    gph200_JA.append(np.mean(s200, axis=0))
    gph500_JA.append(np.mean(s500, axis=0))
    # JA mean cross-section, then average over TP lon band (90-105E)
    z_xsec_JA = np.mean(sxs, axis=0)   # (nlev, nlat, nlon)
    lon_mask   = (lon_g >= 90) & (lon_g <= 105)
    gph_xsec_JA.append(np.mean(z_xsec_JA[:, :, lon_mask], axis=2))  # (nlev, nlat)

gph200_JA   = np.array(gph200_JA)    # (nyear, nlat, nlon)
gph500_JA   = np.array(gph500_JA)
gph_xsec_JA = np.array(gph_xsec_JA)  # (nyear, nlev, nlat)
clim_z200   = np.mean(gph200_JA[CLIM_MASK], axis=0)
clim_z500   = np.mean(gph500_JA[CLIM_MASK], axis=0)

# ── load JA U200 / V200 (for wind vectors on map) ────────────────────────────
print('Loading JA U200/V200 …')
u200_JA, v200_JA = [], []
for yr in YEARS:
    su, sv = [], []
    for mo in [7, 8]:
        dsu = xr.open_dataset(f'{UWD_DIR}/ERA5m_{yr}{mo:02d}.nc')
        dsv = xr.open_dataset(f'{VWD_DIR}/ERA5m_{yr}{mo:02d}.nc')
        u   = dsu['u'].squeeze()
        v   = dsv['v'].squeeze()
        lv  = 'level' if 'level' in u.dims else 'pressure_level'
        su.append(u.sel({lv: 200}).values)
        sv.append(v.sel({lv: 200}).values)
        dsu.close(); dsv.close()
    u200_JA.append(np.mean(su, axis=0))
    v200_JA.append(np.mean(sv, axis=0))
u200_JA = np.array(u200_JA)
v200_JA = np.array(v200_JA)

# ── load AMJ GPH500 ────────────────────────────────────────────────────────────
print('Loading AMJ GPH500 …')
gph500_AMJ = []
for yr in YEARS:
    sl = []
    for mo in [4, 5, 6]:
        ds = xr.open_dataset(f'{GPH_DIR}/ERA5m_{yr}{mo:02d}.nc')
        z  = ds['z'].squeeze()
        lv = 'level' if 'level' in z.dims else 'pressure_level'
        sl.append(z.sel({lv: 500}).values / 9.80665)
        ds.close()
    gph500_AMJ.append(np.mean(sl, axis=0))
gph500_AMJ    = np.array(gph500_AMJ)
clim_z500_AMJ = np.mean(gph500_AMJ[CLIM_MASK], axis=0)

# ── TP index and ZE ────────────────────────────────────────────────────────────
print('Computing TP index and ZE …')
tp_raw = lwm_box(gph500_AMJ, lat_g, lon_g,
                  TP_LAT_S, TP_LAT_N, TP_LON_W, TP_LON_E)
tp_dt  = detrend_1d(YEARS, tp_raw)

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
            row2 = z500_3d[i, li_idx, :].copy(); row2[~lon_e100] = 0
            v2   = np.where(row2 >= 5880)[0]
            wnp_w.append((lon1d[v2[0]] if len(v2) else lon1d[-1], w[li]))
        ze[i] = (np.average([a for a, _ in sah_e], weights=[b for _, b in sah_e]) -
                 np.average([a for a, _ in wnp_w], weights=[b for _, b in wnp_w]))
    return ze

ze_raw = compute_ze(gph200_JA, gph500_JA, lat_g, lon_g)
ze_dt  = detrend_1d(YEARS, ze_raw)
r_tz, p_tz = stats.pearsonr(tp_dt, ze_dt)

# ── composites (High − Low TP AMJ, top/bottom N_COMP) ─────────────────────────
print('Building composites …')
idx_sort = np.argsort(tp_dt)
idx_hi   = idx_sort[-N_COMP:]
idx_lo   = idx_sort[:N_COMP]

# (a) AMJ GPH500 composite
dz500_AMJ, p_dz500_AMJ = make_composite(gph500_AMJ, idx_hi, idx_lo)

# (b) Vertical cross-section: JA GPH at XSEC_LEVS, averaged 90-105E
# gph_xsec_JA shape: (nyear, nlev, nlat) → composite gives (nlev, nlat)
dz_xsec, p_xsec = make_composite(gph_xsec_JA, idx_hi, idx_lo)

# (c) JA Z200 composite + wind vectors
dz200_JA, p_dz200_JA = make_composite(gph200_JA, idx_hi, idx_lo)
du200_JA = np.mean(u200_JA[idx_hi], axis=0) - np.mean(u200_JA[idx_lo], axis=0)
dv200_JA = np.mean(v200_JA[idx_hi], axis=0) - np.mean(v200_JA[idx_lo], axis=0)

# ── figure ─────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 13,
    'axes.titlesize': 13, 'axes.labelsize': 12,
    'xtick.labelsize': 10, 'ytick.labelsize': 10,
    'legend.fontsize': 11, 'figure.dpi': 150,
})

fig = plt.figure(figsize=(14, 10))
gs  = gridspec.GridSpec(2, 2, figure=fig,
                         top=.955, bottom=.065,
                         left=.05, right=.97,
                         hspace=.28, wspace=.13)
proj    = ccrs.PlateCarree()
feat_kw = dict(linewidth=.5, edgecolor='#444444')
MAP_EXT = [25, 155, 10, 65]

def setup_map_ax(ax, title):
    ax.set_extent(MAP_EXT, crs=proj)
    ax.add_feature(cfeature.COASTLINE, **feat_kw)
    ax.add_feature(cfeature.BORDERS,   **feat_kw)
    ax.set_title(title, fontweight='bold', pad=4)
    gl = ax.gridlines(draw_labels=True, lw=.4, color='#aaa', ls='--')
    gl.top_labels = gl.right_labels = False
    gl.xlocator = mticker.FixedLocator([40, 60, 80, 100, 120, 140])
    gl.ylocator = mticker.FixedLocator([10, 20, 30, 40, 50, 60])
    gl.xlabel_style = gl.ylabel_style = {'size': 10}
    return gl

def add_colorbar_below(fig, ax, cf, label, ticks=None):
    pos = ax.get_position()
    cax = fig.add_axes([pos.x0 + .01, pos.y0 - .043,
                        pos.width - .02, .020])
    cb  = fig.colorbar(cf, cax=cax, orientation='horizontal', ticks=ticks)
    cb.set_label(label, fontsize=10)
    cb.ax.tick_params(labelsize=9)
    return cb

# ── (a) AMJ GPH500 composite: High − Low TP AMJ ───────────────────────────────
ax_a = fig.add_subplot(gs[0, 0], projection=proj)
setup_map_ax(ax_a, '(a) AMJ Z500: High\u2212Low TP(AMJ)')

lv_a   = np.arange(-70, 71, 10)
norm_a = mcolors.TwoSlopeNorm(vmin=-70, vcenter=0, vmax=70)
cf_a   = ax_a.contourf(lon_g, lat_g, dz500_AMJ, levels=lv_a,
                        cmap='RdBu_r', norm=norm_a,
                        extend='both', transform=proj)
add_stipple(ax_a, p_dz500_AMJ, lon_g, lat_g, pthresh=0.10)
add_tibet(ax_a, sp_lat, sp_lon, sp_mean)

# AMJ Z500 climatology (1990-2020)
cs_a = ax_a.contour(lon_g, lat_g, clim_z500_AMJ,
                     levels=[5700, 5750, 5800, 5850, 5880, 5900],
                     colors='k', linewidths=0.7, transform=proj)
ax_a.clabel(cs_a, fmt='%d', fontsize=8, inline=True)
add_tp_box(ax_a)

# Mark TP longitude band on map (cross-section averaging region)
ax_a.add_patch(Rectangle((90, 10), 15, 55,
                           lw=1.5, edgecolor='#C62828', facecolor='none',
                           linestyle=':', transform=ccrs.PlateCarree(), zorder=6))

add_colorbar_below(fig, ax_a, cf_a, 'Z500 anomaly (m)',
                   ticks=np.arange(-60, 61, 20))

# ── (b) JA longitude-pressure cross-section (25-35N avg): GPH composite ───────
ax_b = fig.add_subplot(gs[0, 1])

# latitude range for display
lat_mask_xs = (lat_g >= 10) & (lat_g <= 65)
lat_xs      = lat_g[lat_mask_xs]
dz_xs_show  = dz_xsec[:, lat_mask_xs]   # (nlev, nlat_sub)
p_xs_show   = p_xsec[:, lat_mask_xs]

lv_b   = np.arange(-80, 81, 10)
norm_b = mcolors.TwoSlopeNorm(vmin=-80, vcenter=0, vmax=80)
levs_plot = np.array(XSEC_LEVS)

cf_b = ax_b.contourf(lat_xs, levs_plot, dz_xs_show,
                      levels=lv_b, cmap='RdBu_r', norm=norm_b, extend='both')

# contour lines (significant regions)
cs_b = ax_b.contour(lat_xs, levs_plot, dz_xs_show,
                     levels=[-60, -30, 30, 60],
                     colors='k', linewidths=0.7)
ax_b.clabel(cs_b, fmt='%d', fontsize=8, inline=True)

# stipple p < 0.10
lo2d, lv2d = np.meshgrid(lat_xs, levs_plot)
pmask_b = p_xs_show < 0.10
ax_b.scatter(lo2d[pmask_b], lv2d[pmask_b],
             s=1.5, c='k', marker='.', alpha=.5, zorder=5)

# TP surface shading: mark where TP surface ~>3000m (lat 28-38N, below ~700hPa = surface)
ax_b.fill_betweenx([700, 1050], 28, 38, color='#9E9E9E', alpha=0.5, zorder=3,
                    label='TP (>3000 m)')
ax_b.axvline(28, color='#424242', lw=1.2, ls='--', zorder=4)
ax_b.axvline(38, color='#424242', lw=1.2, ls='--', zorder=4)

# TP east domain band
for _y in [TP_LAT_S, TP_LAT_N]:
    ax_b.axvline(_y, color='#C62828', lw=1.5, ls='-', zorder=5,
                 alpha=0.8)
ax_b.fill_betweenx([100, 1050], TP_LAT_S, TP_LAT_N,
                    color='#C62828', alpha=0.07, zorder=2)

# 200 hPa and 500 hPa reference lines
ax_b.axhline(200, color='#555', lw=0.8, ls=':', zorder=3)
ax_b.axhline(500, color='#555', lw=0.8, ls=':', zorder=3)
ax_b.text(lat_xs[-1]+0.5, 200, '200', va='center', fontsize=8, color='#555')
ax_b.text(lat_xs[-1]+0.5, 500, '500', va='center', fontsize=8, color='#555')

ax_b.set_yscale('log')
ax_b.set_ylim([950, 100])
ax_b.set_xlim([lat_xs[0], lat_xs[-1]])
ax_b.yaxis.set_major_formatter(mticker.ScalarFormatter())
ax_b.set_yticks([100, 200, 300, 500, 700, 850, 925])
ax_b.set_yticklabels([100, 200, 300, 500, 700, 850, 925], fontsize=9)
ax_b.set_xlabel('Latitude (°N)', fontsize=11)
ax_b.set_ylabel('Pressure (hPa)', fontsize=11)
ax_b.set_title('(b) JA Z: High\u2212Low TP(AMJ) [90\u2013105°E avg]',
               fontweight='bold', pad=4)
ax_b.legend(loc='upper right', fontsize=9, frameon=False)
ax_b.text(TP_LAT_S + 0.5, 130, 'TP\neast', color='#C62828',
           fontsize=9, fontweight='bold', va='top')

pos_b = ax_b.get_position()
cax_b = fig.add_axes([pos_b.x0 + .01, pos_b.y0 - .043,
                       pos_b.width - .02, .020])
cb_b  = fig.colorbar(cf_b, cax=cax_b, orientation='horizontal',
                      ticks=np.arange(-80, 81, 20))
cb_b.set_label('GPH anomaly (m)', fontsize=10)
cb_b.ax.tick_params(labelsize=9)

# ── (c) JA Z200 composite + 200hPa wind vectors ───────────────────────────────
ax_c = fig.add_subplot(gs[1, 0], projection=proj)
setup_map_ax(ax_c, '(c) JA Z200: High\u2212Low TP(AMJ)  [+ 200hPa wind]')

lv_c   = np.arange(-130, 131, 20)
norm_c = mcolors.TwoSlopeNorm(vmin=-130, vcenter=0, vmax=130)
cf_c   = ax_c.contourf(lon_g, lat_g, dz200_JA, levels=lv_c,
                        cmap='RdBu_r', norm=norm_c,
                        extend='both', transform=proj)
add_stipple(ax_c, p_dz200_JA, lon_g, lat_g, pthresh=0.10)
add_tibet(ax_c, sp_lat, sp_lon, sp_mean)

# JA Z200 climatology (SAH outline)
cs_c = ax_c.contour(lon_g, lat_g, clim_z200,
                     levels=[12480, 12520, 12560],
                     colors='k', linewidths=[1.3, 0.8, 0.5], transform=proj)
ax_c.clabel(cs_c, fmt='%d', fontsize=8, inline=True)

# 200hPa wind anomaly vectors
step  = 5
qlat  = lat_g[::step]
qlon  = lon_g[::step]
qu    = du200_JA[::step, ::step]
qv    = dv200_JA[::step, ::step]
qlo2d, qla2d = np.meshgrid(qlon, qlat)
Q = ax_c.quiver(qlo2d, qla2d, qu, qv,
                transform=proj, zorder=5,
                scale=75, width=0.003, headwidth=3.5,
                color='#1A237E', alpha=0.85)
ax_c.quiverkey(Q, X=0.90, Y=0.07, U=5, label='5 m s⁻¹',
               labelpos='E', fontproperties={'size': 9})
add_tp_box(ax_c)

add_colorbar_below(fig, ax_c, cf_c, 'Z200 anomaly (m)',
                   ticks=np.arange(-120, 121, 40))

# ── (d) TP GPH500(AMJ) vs ZE(JA) scatter ─────────────────────────────────────
ax_d = fig.add_subplot(gs[1, 1])

yr_mid  = 2001
cmap_yr = plt.cm.RdBu_r
norm_yr = mcolors.TwoSlopeNorm(vmin=YEARS.min(), vcenter=yr_mid, vmax=YEARS.max())
sl_d, ic_d = np.polyfit(tp_dt, ze_dt, 1)
x_fit = np.linspace(tp_dt.min(), tp_dt.max(), 100)

sc = ax_d.scatter(tp_dt, ze_dt, c=YEARS, cmap=cmap_yr, norm=norm_yr,
                   s=50, zorder=4, edgecolors='k', linewidths=.4)
ax_d.plot(x_fit, sl_d * x_fit + ic_d,
           color='#B71C1C', lw=1.8, ls='--', zorder=3)
ax_d.axhline(0, color='#888', lw=.7)
ax_d.axvline(0, color='#888', lw=.7)

for yi, (t, z) in enumerate(zip(tp_dt, ze_dt)):
    if YEARS[yi] in [1994, 2003, 2010, 2018, 2022]:
        ax_d.annotate(str(YEARS[yi]), (t, z),
                       textcoords='offset points', xytext=(4, 4),
                       fontsize=9, color='#333')

cb_d = fig.colorbar(sc, ax=ax_d, pad=.02, shrink=.85,
                    ticks=[1979, 2001, 2023])
cb_d.set_label('Year', fontsize=10)
cb_d.ax.tick_params(labelsize=9)
cb_d.ax.set_yticklabels(['1979\n(past)', '2001', '2023\n(recent)'], fontsize=9)

ax_d.text(.04, .96, f'r = {r_tz:+.2f}{star(p_tz)}',
           transform=ax_d.transAxes, va='top', fontsize=14,
           fontweight='bold', color='#B71C1C')
ax_d.set_xlabel('TP east GPH500 (AMJ, detrended, m)', fontsize=11)
ax_d.set_ylabel('ZE (JA, detrended, °lon)', fontsize=11)
ax_d.set_title('(d) TP east GPH500(AMJ) vs ZE(JA)', fontweight='bold', pad=4)
ax_d.spines[['top', 'right']].set_visible(False)

# ── save ───────────────────────────────────────────────────────────────────────
os.makedirs(FIG_DIR, exist_ok=True)
out = f'{FIG_DIR}/Fig4_TP_ZE.png'
fig.savefig(out, dpi=200, bbox_inches='tight')
print(f'Saved → {out}')
plt.close()
