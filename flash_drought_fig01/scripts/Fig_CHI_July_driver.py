import os
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'

"""
KJ HFD 강도(CHI) 외부 드라이버: JULY가 결정적

핵심 발견:
  July SW radiation     r=+0.502 ***  ← 가장 강한 신호
  July Omega500         r=+0.486 **
  July Precipitation(-) r=+0.442 **
  August SW             r=+0.047 n.s. ← August는 무관
  June SW               r=-0.042 n.s. ← June도 무관

물리 메커니즘:
  July 고기압 → 청명한 하늘(↑SW) + 강수 차단(↓Rain) + 하강기류(↑omega)
  → SM 급속 건조 + VPD 급증 → 높은 CHI

Figure (3×2):
  (a) Monthly breakdown bar: SW, Omega, Precip for Jun/Jul/Aug/JA
  (b) Scatter: July SW vs CHI
  (c) Scatter: July Omega500 vs CHI
  (d) Composite map: July SW anomaly (top-7 vs bot-7 CHI years)
  (e) Composite map: July Precip anomaly
  (f) Scatter: July Precip(-) vs CHI
"""

import numpy as np
import pandas as pd
import netCDF4 as nc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from pathlib import Path
from scipy import stats
import calendar
import warnings
warnings.filterwarnings('ignore')

SL   = Path("/data1/ERA5/single_level/monthly_1.0")
PL   = Path("/data1/ERA5/pressure_level/monthly_1.0")
QUAL = Path("/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/"
            "Flash_drought/004.Teleconnection/figure01/EastAsia/"
            "true_vertical_overlap/FINAL_QUALITY")
CHI_CSV = QUAL / "chi_unprecedented_events.csv"
OUT_FIG = QUAL / "Fig_CHI_July_driver.png"
OUT_PDF = QUAL / "Fig_CHI_July_driver.pdf"

YEARS  = np.arange(1982, 2026); NY = len(YEARS)
KJ_LAT = (30, 45);   KJ_LON = (125, 145)
EA_LAT = (15, 65);   EA_LON = (60, 165)

# ── grid ──────────────────────────────────────────────────────────────────────
with nc.Dataset(SL / "skin_temperature/ERA5m_198201.nc") as d:
    lats_sl = np.array(d.variables['latitude'][:])   # 90→-90
    lons_sl = np.array(d.variables['longitude'][:])  # 0→359

iy_kj = np.where((lats_sl >= KJ_LAT[0]) & (lats_sl <= KJ_LAT[1]))[0]
ix_kj = np.where((lons_sl >= KJ_LON[0]) & (lons_sl <= KJ_LON[1]))[0]
iy_ea = np.where((lats_sl >= EA_LAT[0]) & (lats_sl <= EA_LAT[1]))[0]
ix_ea = np.where((lons_sl >= EA_LON[0]) & (lons_sl <= EA_LON[1]))[0]
w_kj  = np.cos(np.deg2rad(lats_sl[iy_kj]))[:, None]
lats_ea = lats_sl[iy_ea]; lons_ea = lons_sl[ix_ea]

with nc.Dataset(PL / "vertical_velocity/dataset/ERA5m_198201.nc") as d:
    lats_pl = np.array(d.variables['latitude'][:])
    lons_pl = np.array(d.variables['longitude'][:])
    levs_pl = np.array(d.variables['level'][:])
LV500 = int(np.where(levs_pl == 500)[0][0])
iy_kj_pl = np.where((lats_pl >= KJ_LAT[0]) & (lats_pl <= KJ_LAT[1]))[0]
ix_kj_pl = np.where((lons_pl >= KJ_LON[0]) & (lons_pl <= KJ_LON[1]))[0]
iy_ea_pl = np.where((lats_pl >= EA_LAT[0]) & (lats_pl <= EA_LAT[1]))[0]
ix_ea_pl = np.where((lons_pl >= EA_LON[0]) & (lons_pl <= EA_LON[1]))[0]
w_kj_pl  = np.cos(np.deg2rad(lats_pl[iy_kj_pl]))[:, None]
lats_ea_pl = lats_pl[iy_ea_pl]; lons_ea_pl = lons_pl[ix_ea_pl]


def aw_kj(arr2d, iy, ix, w):
    sub = arr2d[iy[0]:iy[-1]+1, ix[0]:ix[-1]+1]
    ww  = np.where(np.isfinite(sub), w, np.nan)
    return float(np.nansum(sub*ww) / np.nansum(ww))


def load_sl_kj(vdir, vname, yr, mo, sc=1.0):
    f = SL / f"{vdir}/ERA5m_{yr:04d}{mo:02d}.nc"
    if not f.exists(): return np.nan, None
    with nc.Dataset(f) as d:
        arr = np.array(d.variables[vname][0], dtype=np.float64) * sc
    arr = np.where(np.abs(arr) > 1e10, np.nan, arr)
    return aw_kj(arr, iy_kj, ix_kj, w_kj), arr


def load_omega_kj(yr, mo):
    f = PL / f"vertical_velocity/dataset/ERA5m_{yr:04d}{mo:02d}.nc"
    if not f.exists(): return np.nan, None
    with nc.Dataset(f) as d:
        arr = np.array(d.variables['w'][0, LV500], dtype=np.float64)
    arr = np.where(np.abs(arr) > 1e5, np.nan, arr)
    return aw_kj(arr, iy_kj_pl, ix_kj_pl, w_kj_pl), arr


def detrend_ts(x):
    x = np.asarray(x, dtype=float)
    valid = np.isfinite(x)
    if valid.sum() < 3: return x.copy()
    out = x.copy()
    out[valid] = x[valid] - np.polyval(np.polyfit(YEARS[valid], x[valid], 1), YEARS[valid])
    return out

def rp(x, y):
    v = np.isfinite(x) & np.isfinite(y)
    if v.sum() < 6: return np.nan, np.nan
    return stats.pearsonr(x[v], y[v])

def sig_str(p):
    if np.isnan(p): return ''
    return '***' if p<.001 else '**' if p<.01 else '*' if p<.05 else ('†' if p<.10 else 'n.s.')


# ── load data ─────────────────────────────────────────────────────────────────
print("Loading monthly data for KJ + EA spatial maps ...")

SW_DIR   = "mean_surface_downward_short_wave_radiation_flux"
PREC_DIR = "mean_total_precipitation_rate"

sw_mon   = {mo: np.full(NY, np.nan) for mo in [6,7,8]}   # W/m²
prec_mon = {mo: np.full(NY, np.nan) for mo in [6,7,8]}   # mm/month (negative → more CHI)
omega_mon = {mo: np.full(NY, np.nan) for mo in [6,7,8]}  # Pa/s (+= subsidence)

ea_sw_jul   = np.full((NY, len(iy_ea), len(ix_ea)), np.nan)
ea_prec_jul = np.full((NY, len(iy_ea), len(ix_ea)), np.nan)
ea_om_jul   = np.full((NY, len(iy_ea_pl), len(ix_ea_pl)), np.nan)

for yi, yr in enumerate(YEARS):
    for mo in [6, 7, 8]:
        ndays = calendar.monthrange(yr, mo)[1]
        # SW
        v, arr = load_sl_kj(SW_DIR, 'msdwswrf', yr, mo)
        sw_mon[mo][yi] = v
        # Precipitation → mm/month (flipped: more prec → lower CHI, so sign flipped later)
        v2, _ = load_sl_kj(PREC_DIR, "mtpr", yr, mo, 86400*ndays)
        prec_mon[mo][yi] = v2
        # Omega
        v3, arr3 = load_omega_kj(yr, mo)
        omega_mon[mo][yi] = v3

        if mo == 7:
            if arr is not None:
                ea_sw_jul[yi]   = arr[iy_ea[0]:iy_ea[-1]+1, ix_ea[0]:ix_ea[-1]+1]
            if arr3 is not None:
                ea_om_jul[yi]   = arr3[iy_ea_pl[0]:iy_ea_pl[-1]+1, ix_ea_pl[0]:ix_ea_pl[-1]+1]
            _, arr_p = load_sl_kj(PREC_DIR, "mtpr", yr, mo, 86400*ndays)
            if arr_p is not None:
                ea_prec_jul[yi] = arr_p[iy_ea[0]:iy_ea[-1]+1, ix_ea[0]:ix_ea[-1]+1]

print("  Done.")

# JA means
sw_ja    = np.nanmean([sw_mon[7],    sw_mon[8]],    axis=0)
prec_ja  = np.nanmean([prec_mon[7],  prec_mon[8]],  axis=0)
omega_ja = np.nanmean([omega_mon[7], omega_mon[8]], axis=0)


# ── CHI ───────────────────────────────────────────────────────────────────────
df_chi = pd.read_csv(CHI_CSV)
col_kj = [c for c in df_chi.columns if 'korea' in c.lower() or 'kj' in c.lower()][0]
chi_raw = df_chi.set_index('year')[col_kj].reindex(YEARS).values.astype(float)
chi_dt  = detrend_ts(chi_raw)


# ── correlations ──────────────────────────────────────────────────────────────
print("\n=== Monthly breakdown correlations vs KJ CHI ===")
results = {}
for varname, mon_dict, flip, label_base in [
    ('SW',    sw_mon,    +1, 'SW radiation (W/m²)'),
    ('Omega', omega_mon, +1, 'Omega500 (Pa/s, +↓)'),
    ('Prec',  prec_mon,  -1, '−Precipitation (mm)'),
]:
    for mo, moname in [(6,'Jun'), (7,'Jul'), (8,'Aug'), (0,'JA')]:
        if mo == 0:
            ts = {'SW': sw_ja, 'Omega': omega_ja, 'Prec': prec_ja}[varname]
        else:
            ts = mon_dict[mo]
        ts_plot = ts * flip
        r, p = rp(detrend_ts(ts_plot), chi_dt)
        key = f"{varname}_{moname}"
        results[key] = (ts, ts_plot, detrend_ts(ts_plot), r, p, flip, label_base)
        ss = sig_str(p)
        print(f"  {varname} {moname:3s}: r={r:+.3f} {ss:5s}")


# ── composites ────────────────────────────────────────────────────────────────
valid_i = np.where(np.isfinite(chi_raw))[0]
sorted_i = valid_i[np.argsort(chi_raw[valid_i])]
N_COMP = 7
top_i = sorted_i[-N_COMP:]; bot_i = sorted_i[:N_COMP]

ea_sw_clim   = np.nanmean(ea_sw_jul, axis=0)
ea_prec_clim = np.nanmean(ea_prec_jul, axis=0)
ea_om_clim   = np.nanmean(ea_om_jul, axis=0)

sw_top   = np.nanmean(ea_sw_jul[top_i], axis=0)   - ea_sw_clim
sw_bot   = np.nanmean(ea_sw_jul[bot_i], axis=0)   - ea_sw_clim
sw_diff  = sw_top - sw_bot

pr_top   = np.nanmean(ea_prec_jul[top_i], axis=0) - ea_prec_clim
pr_bot   = np.nanmean(ea_prec_jul[bot_i], axis=0) - ea_prec_clim
pr_diff  = pr_top - pr_bot

om_top   = np.nanmean(ea_om_jul[top_i], axis=0)   - ea_om_clim
om_bot   = np.nanmean(ea_om_jul[bot_i], axis=0)   - ea_om_clim
om_diff  = om_top - om_bot

# t-test for SW diff
from scipy.stats import ttest_ind
p_sw_map = np.full(sw_diff.shape, np.nan)
for ii in range(sw_diff.shape[0]):
    for jj in range(sw_diff.shape[1]):
        a = ea_sw_jul[top_i, ii, jj]; b = ea_sw_jul[bot_i, ii, jj]
        av = a[np.isfinite(a)]; bv = b[np.isfinite(b)]
        if len(av) >= 3 and len(bv) >= 3:
            _, pv = ttest_ind(av, bv)
            p_sw_map[ii, jj] = pv


# ── FIGURE ────────────────────────────────────────────────────────────────────
print("\nPlotting ...")
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9,
    'axes.labelsize': 9, 'axes.titlesize': 9,
    'xtick.labelsize': 8, 'ytick.labelsize': 8,
})

fig = plt.figure(figsize=(18, 13))
gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)
CMAP_YR = plt.cm.RdYlBu_r

# ── (a) Monthly breakdown bar ──────────────────────────────────────────────────
ax_a = fig.add_subplot(gs[0, :2])
months = ['Jun', 'Jul', 'Aug', 'JA']
var_colors = {'SW': '#E65100', 'Omega': '#6A1B9A', 'Prec': '#1565C0'}
var_labels  = {'SW': 'SW radiation', 'Omega': 'Omega500 (+↓)', 'Prec': '−Precipitation'}

n_vars = 3; bw = 0.22
x_pos = np.arange(len(months))
for vi, varname in enumerate(['SW', 'Omega', 'Prec']):
    r_vals = [results[f'{varname}_{m}'][3] for m in months]
    p_vals = [results[f'{varname}_{m}'][4] for m in months]
    col = var_colors[varname]
    offset = (vi - 1) * bw
    bars = ax_a.bar(x_pos + offset, r_vals, bw, color=col, alpha=0.82,
                    edgecolor='k', linewidth=0.6, label=var_labels[varname])
    for xi, (r, p) in enumerate(zip(r_vals, p_vals)):
        ss = sig_str(p)
        if ss and ss != 'n.s.':
            ax_a.text(xi + offset, r + (0.015 if r >= 0 else -0.04),
                      ss, ha='center', fontsize=9, fontweight='bold', color=col)

ax_a.axhline(0, color='k', lw=0.7)
from scipy.stats import t as tdist
r05 = np.sqrt(tdist.ppf(0.975, NY-2)**2 / (NY-2 + tdist.ppf(0.975, NY-2)**2))
r10 = np.sqrt(tdist.ppf(0.95,  NY-2)**2 / (NY-2 + tdist.ppf(0.95,  NY-2)**2))
ax_a.axhline(r05,  color='k',    lw=0.9, ls='--', alpha=0.5)
ax_a.axhline(r10,  color='gray', lw=0.7, ls=':',  alpha=0.5)
ax_a.axhline(-r05, color='k',    lw=0.9, ls='--', alpha=0.5)
ax_a.text(3.5, r05+0.015, 'p=0.05', fontsize=7, ha='right')
ax_a.set_xticks(x_pos); ax_a.set_xticklabels(months, fontsize=10)
ax_a.set_ylabel('Detrended r (vs KJ CHI)', fontsize=9)
ax_a.set_ylim(-0.30, 0.65)
ax_a.legend(fontsize=8, loc='upper left')
ax_a.set_title("(a) Which month matters? Monthly breakdown of external driver correlations vs KJ CHI\n"
               "JULY dominates — August is irrelevant",
               loc='left', fontweight='bold', fontsize=9)
# Highlight July
ax_a.axvspan(0.6, 1.4, alpha=0.08, color='red', zorder=0)
ax_a.text(1.0, 0.61, '← KEY MONTH', ha='center', fontsize=8, color='red', fontweight='bold')


# ── scatter helper ─────────────────────────────────────────────────────────────
def scatter_panel(ax, ts_dt, chi_dt, col, xlabel, r, p, panel_ltr):
    valid = np.isfinite(ts_dt) & np.isfinite(chi_dt)
    sc = ax.scatter(ts_dt[valid], chi_dt[valid], c=YEARS[valid],
                    cmap=CMAP_YR, s=38, alpha=0.78, zorder=3)
    plt.colorbar(sc, ax=ax, label='Year', fraction=0.05, pad=0.04)
    for yr in [1994, 2015, 2018, 2022, 2023, 2025]:
        idx = np.where(YEARS == yr)[0]
        if idx.size and valid[idx[0]]:
            ax.annotate(str(yr), (ts_dt[idx[0]], chi_dt[idx[0]]),
                        textcoords='offset points', xytext=(3, 2),
                        fontsize=7, fontweight='bold')
    if valid.sum() >= 3:
        m, b = np.polyfit(ts_dt[valid], chi_dt[valid], 1)
        xx = np.linspace(ts_dt[valid].min(), ts_dt[valid].max(), 50)
        ax.plot(xx, m*xx+b, '--', color=col, lw=2.0)
    ax.axhline(0, color='k', lw=0.4); ax.axvline(0, color='k', lw=0.4)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel('KJ CHI (detrended)', fontsize=8)
    ax.set_title(f"({panel_ltr}) {xlabel}\nr={r:.3f}{sig_str(p)}",
                 loc='left', fontweight='bold', fontsize=9)


# ── (b) July SW scatter ────────────────────────────────────────────────────────
ax_b = fig.add_subplot(gs[0, 2])
_, _, ts_sw_dt, r_sw, p_sw, _, _ = results['SW_Jul']
scatter_panel(ax_b, ts_sw_dt, chi_dt, '#E65100',
              'July SW radiation (W/m², detrended)', r_sw, p_sw, 'b')

# ── (c) July Omega500 scatter ─────────────────────────────────────────────────
ax_c = fig.add_subplot(gs[1, 0])
_, _, ts_om_dt, r_om, p_om, _, _ = results['Omega_Jul']
scatter_panel(ax_c, ts_om_dt, chi_dt, '#6A1B9A',
              'July Omega500 (Pa/s, detrended)', r_om, p_om, 'c')

# ── (d) July Precip(-) scatter ────────────────────────────────────────────────
ax_d = fig.add_subplot(gs[1, 1])
_, _, ts_pr_dt, r_pr, p_pr, _, _ = results['Prec_Jul']
scatter_panel(ax_d, ts_pr_dt, chi_dt, '#1565C0',
              '−July Precipitation (mm, detrended)', r_pr, p_pr, 'd')

# ── (e) July SW composite map ─────────────────────────────────────────────────
def map_panel(ax, data, lons, lats, pmap, title, cmap='RdBu_r', vmax=20):
    proj = ccrs.PlateCarree()
    ax.set_extent([EA_LON[0], EA_LON[1], EA_LAT[0], EA_LAT[1]], crs=proj)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.6)
    ax.add_feature(cfeature.BORDERS, linewidth=0.3, linestyle=':')
    ax.add_feature(cfeature.LAND, facecolor='#f5f5f5', zorder=0)
    lo2d, la2d = np.meshgrid(lons, lats)
    cf = ax.contourf(lo2d, la2d, data, levels=np.linspace(-vmax, vmax, 21),
                     cmap=cmap, extend='both', transform=proj)
    plt.colorbar(cf, ax=ax, orientation='horizontal', fraction=0.04,
                 pad=0.04, shrink=0.85, label='Anomaly')
    if pmap is not None:
        sig = pmap < 0.10
        ax.scatter(lo2d[sig], la2d[sig], color='k', s=2, alpha=0.5, transform=proj, zorder=4)
    from matplotlib.patches import Rectangle
    rect = Rectangle((KJ_LON[0], KJ_LAT[0]),
                     KJ_LON[1]-KJ_LON[0], KJ_LAT[1]-KJ_LAT[0],
                     lw=2, edgecolor='k', facecolor='none', transform=proj, zorder=5)
    ax.add_patch(rect)
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color='gray', alpha=0.4)
    gl.top_labels = False; gl.right_labels = False
    gl.xlabel_style = {'size': 6}; gl.ylabel_style = {'size': 6}
    ax.set_title(title, loc='left', fontweight='bold', fontsize=8.5)

ax_e = fig.add_subplot(gs[1, 2], projection=ccrs.PlateCarree())
map_panel(ax_e, sw_diff, lons_ea, lats_ea, p_sw_map,
          f"(e) July SW: Top-{N_COMP}−Bot-{N_COMP} CHI yrs\n(W/m², stipple p<0.10)",
          cmap='OrRd', vmax=20)

# ── (f) July Precip composite map ─────────────────────────────────────────────
ax_f = fig.add_subplot(gs[2, :2], projection=ccrs.PlateCarree())
map_panel(ax_f, pr_diff, lons_ea, lats_ea, None,
          f"(f) July Precip: Top-{N_COMP}−Bot-{N_COMP} CHI yrs\n"
          f"(mm; negative=less rain in high-CHI years → SM drying)",
          cmap='BrBG', vmax=40)

# ── (g) Mechanism summary text panel ─────────────────────────────────────────
ax_g = fig.add_subplot(gs[2, 2])
ax_g.set_xlim(0, 10); ax_g.set_ylim(0, 10); ax_g.set_axis_off()
ax_g.set_title("(g) Physical mechanism\n(July-centric)", loc='left', fontweight='bold', fontsize=9)

boxes = [
    (5.0, 8.5, "July\nAnticyclone\n(WNPSH)", '#BBDEFB'),
    (2.0, 5.5, "↑ SW\n(clear sky)", '#FFE0B2'),
    (5.0, 5.5, "↓ Precip\n(rain blocked)", '#B3E5FC'),
    (8.0, 5.5, "↑ Omega\n(subsidence)", '#E1BEE7'),
    (3.5, 2.5, "↑ T & VPD\n(VPD_z)", '#FFCDD2'),
    (6.5, 2.5, "↓ SM\n(SM_deficit_z)", '#F8BBD0'),
    (5.0, 0.5, "↑ CHI", '#EF9A9A'),
]
for bx, by, txt, col in boxes:
    rect = plt.Rectangle((bx-1.2, by-0.55), 2.4, 1.1,
                          facecolor=col, edgecolor='k', lw=1.2, zorder=3)
    ax_g.add_patch(rect)
    ax_g.text(bx, by, txt, ha='center', va='center', fontsize=7.5, fontweight='bold', zorder=4)

arrows = [
    (5.0,8.0, 2.0,6.1, r'+0.50***'), (5.0,8.0, 5.0,6.1, r'+0.44**'), (5.0,8.0, 8.0,6.1, r'+0.49**'),
    (2.0,5.0, 3.5,3.1, ''), (5.0,5.0, 3.5,3.1, ''), (5.0,5.0, 6.5,3.1, ''), (8.0,5.0, 6.5,3.1, ''),
    (3.5,2.0, 5.0,1.1, ''), (6.5,2.0, 5.0,1.1, ''),
]
for x0,y0,x1,y1,label in arrows:
    ax_g.annotate('', xy=(x1,y1), xytext=(x0,y0),
                  arrowprops=dict(arrowstyle='->', color='k', lw=1.3))
    if label:
        mx=(x0+x1)/2; my=(y0+y1)/2
        ax_g.text(mx-0.4, my, label, fontsize=6.5, ha='center', color='k',
                  bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', pad=1))

plt.suptitle(
    "KJ HFD 강도(CHI) 외부 드라이버: July 청명도·하강기류·강수 차단\n"
    "(ERA5 monthly 1982–2025 | KJ: 30-45°N, 125-145°E | all detrended)",
    fontsize=10.5, fontweight='bold', y=1.02)

plt.savefig(OUT_FIG, dpi=200, bbox_inches='tight')
plt.savefig(OUT_PDF, dpi=150, bbox_inches='tight')
plt.close()
print(f"\nSaved: {OUT_FIG}")
print("Done.")
