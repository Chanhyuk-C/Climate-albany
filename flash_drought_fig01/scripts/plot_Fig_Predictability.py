"""
Fig: Two-pathway mediated predictability
  Pathway 1: TP AMJ GPH500 → ZE(JA)   → SE China HFD
  Pathway 2: Phil SST MAM  → JetLat(JA) → Korea/Japan HFD

Layout (2 rows × 3 cols):
  (a) TP AMJ vs ZE         (b) ZE vs SE China HFD    (c) SE China HFD tercile bars
  (d) Phil SST vs Jet Lat  (e) Jet Lat vs KJ HFD      (f) Korea/Japan HFD tercile bars
"""
import os
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings('ignore')

# ── paths ──────────────────────────────────────────────────────────────────────
BASE    = '/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought'
GPH_DIR = '/data1/ERA5/pressure_level/monthly_1.0/geopotential/dataset'
UWD_DIR = '/data1/ERA5/pressure_level/monthly_1.0/u_component_of_wind/dataset'
SST_DIR = '/data1/ERA5/single_level/monthly_1.0/sea_surface_temperature'
_FQ     = f'{BASE}/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY'
FIG_DIR = _FQ

YEARS = np.arange(1979, 2024)

# ── helpers ───────────────────────────────────────────────────────────────────
def detrend_1d(yr, v):
    sl, ic = np.polyfit(yr, v, 1)
    return v - (sl * yr + ic)

def lwm_1d(d2, la, lo, la_s, la_n, lo_w, lo_e):
    lm  = (la >= la_s) & (la <= la_n)
    om  = (lo >= lo_w) & (lo <= lo_e)
    sub = d2[lm, :][:, om].astype(float)
    w   = np.cos(np.deg2rad(la[lm]))
    wt  = np.broadcast_to(w[:, None], sub.shape).copy()
    wt[np.isnan(sub)] = 0.0
    tw  = wt.sum()
    return np.nansum(sub * wt) / tw if tw > 0 else np.nan

def loyo(x, y):
    n    = len(x)
    pred = np.full(n, np.nan)
    for i in range(n):
        m       = np.ones(n, bool); m[i] = False
        sl2, ic = np.polyfit(x[m], y[m], 1)
        pred[i] = sl2 * x[i] + ic
    ok = np.isfinite(pred) & np.isfinite(y)
    return stats.pearsonr(pred[ok], y[ok]) if ok.sum() >= 3 else (np.nan, np.nan)

def star(p):
    return '***' if p < .001 else '**' if p < .01 else '*' if p < .05 else 'n.s.'

def get_tercile_means(pred, tgt):
    t33, t66 = np.percentile(pred, [33.3, 66.7])
    hi = pred >= t66
    mi = (pred > t33) & (pred < t66)
    lo = pred <= t33
    clim = tgt.mean()
    return {
        'hi': tgt[hi].mean(), 'mi': tgt[mi].mean(), 'lo': tgt[lo].mean(),
        'hi_a': (tgt[hi].mean() - clim) / clim * 100,
        'mi_a': (tgt[mi].mean() - clim) / clim * 100,
        'lo_a': (tgt[lo].mean() - clim) / clim * 100,
        'clim': clim,
        'hi_n': hi.sum(), 'mi_n': mi.sum(), 'lo_n': lo.sum(),
    }

# ── 1. Load HFD annual event frequency ────────────────────────────────────────
print('Loading HFD data …')
df_hfd = pd.read_csv(
    f'{BASE}/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/'
    'annual_HFD_event_metrics.csv')
HFD_SEC = df_hfd[df_hfd.region == 'SE China'].set_index('year')['hfd_onsets_per_grid']
HFD_KOR = df_hfd[df_hfd.region == 'Korea'].set_index('year')['hfd_onsets_per_grid']
HFD_JAP = df_hfd[df_hfd.region == 'Japan'].set_index('year')['hfd_onsets_per_grid']

# Korea+Japan combined (mean of both)
yrs_ov = np.array([y for y in YEARS if y in HFD_SEC.index and y <= 2023])
print(f'  Overlap: {yrs_ov[0]}-{yrs_ov[-1]}, N={len(yrs_ov)}')

# ── 2. Load ERA5 fields ───────────────────────────────────────────────────────
print('Loading ERA5 monthly fields …')
gph500_AMJ, gph200_JA, gph500_JA, u200_JA = [], [], [], []
lat_g = lon_g = None

for yr in YEARS:
    sl_amj = []
    for mo in [4, 5, 6]:
        ds = xr.open_dataset(f'{GPH_DIR}/ERA5m_{yr}{mo:02d}.nc')
        z  = ds['z'].squeeze()
        if lat_g is None:
            lat_g = z.latitude.values; lon_g = z.longitude.values
        lv = 'level' if 'level' in z.dims else 'pressure_level'
        sl_amj.append(z.sel({lv: 500}).values / 9.80665)
        ds.close()
    gph500_AMJ.append(np.mean(sl_amj, axis=0))

    sl_u, sl_z2, sl_z5 = [], [], []
    for mo in [7, 8]:
        dsu = xr.open_dataset(f'{UWD_DIR}/ERA5m_{yr}{mo:02d}.nc')
        dsg = xr.open_dataset(f'{GPH_DIR}/ERA5m_{yr}{mo:02d}.nc')
        u   = dsu['u'].squeeze()
        z   = dsg['z'].squeeze()
        lv  = 'level' if 'level' in u.dims else 'pressure_level'
        sl_u.append(u.sel({lv: 200}).values)
        sl_z2.append(z.sel({lv: 200}).values / 9.80665)
        sl_z5.append(z.sel({lv: 500}).values / 9.80665)
        dsu.close(); dsg.close()
    u200_JA.append(np.mean(sl_u, axis=0))
    gph200_JA.append(np.mean(sl_z2, axis=0))
    gph500_JA.append(np.mean(sl_z5, axis=0))

gph500_AMJ = np.array(gph500_AMJ)
u200_JA    = np.array(u200_JA)
gph200_JA  = np.array(gph200_JA)
gph500_JA  = np.array(gph500_JA)

# ── 3. Compute ZE ─────────────────────────────────────────────────────────────
print('Computing ZE …')
lat_m    = (lat_g >= 25) & (lat_g <= 35)
lon_e100 = lon_g >= 100
w_ze     = np.cos(np.deg2rad(lat_g[lat_m]))
ze_raw   = np.full(len(YEARS), np.nan)
for i in range(len(YEARS)):
    sah_e, wnp_w = [], []
    for li, li_idx in enumerate(np.where(lat_m)[0]):
        row = gph200_JA[i, li_idx, :]
        v   = np.where(row >= 12480)[0]
        sah_e.append((lon_g[v[-1]] if len(v) else lon_g[0], w_ze[li]))
        row2 = gph500_JA[i, li_idx, :].copy(); row2[~lon_e100] = 0
        v2   = np.where(row2 >= 5880)[0]
        wnp_w.append((lon_g[v2[0]] if len(v2) else lon_g[-1], w_ze[li]))
    ze_raw[i] = (np.average([a for a, _ in sah_e], weights=[b for _, b in sah_e]) -
                 np.average([a for a, _ in wnp_w], weights=[b for _, b in wnp_w]))
ze_dt = detrend_1d(YEARS, ze_raw)

# ── 4. Compute Jet Lat (200hPa U, 120-150E, 30-65N) ─────────────────────────
print('Computing Jet Latitude …')
lat_jet_band = (lat_g >= 30) & (lat_g <= 65)
lon_jet_band = (lon_g >= 120) & (lon_g <= 150)
lat_vals     = lat_g[lat_jet_band]

jetlat_raw = np.full(len(YEARS), np.nan)
for i in range(len(YEARS)):
    u_band = u200_JA[i][lat_jet_band, :][:, lon_jet_band]
    u_zonal_mean = u_band.mean(axis=1)   # (nlat,) — zonal mean
    idx_max = np.argmax(u_zonal_mean)
    # Parabolic interpolation for sub-grid accuracy
    if 0 < idx_max < len(lat_vals) - 1:
        y0, y1, y2 = u_zonal_mean[idx_max-1], u_zonal_mean[idx_max], u_zonal_mean[idx_max+1]
        denom = 2 * (2*y1 - y0 - y2)
        if denom != 0:
            delta = (y0 - y2) / denom
            jetlat_raw[i] = lat_vals[idx_max] + delta * (lat_vals[1] - lat_vals[0])
        else:
            jetlat_raw[i] = lat_vals[idx_max]
    else:
        jetlat_raw[i] = lat_vals[idx_max]

jetlat_dt = detrend_1d(YEARS, jetlat_raw)

# ── 5. TP AMJ predictor ───────────────────────────────────────────────────────
tp_raw = np.array([lwm_1d(gph500_AMJ[i], lat_g, lon_g, 28, 38, 90, 105)
                   for i in range(len(YEARS))])
tp_dt  = detrend_1d(YEARS, tp_raw)

# ── 6. Phil SST MAM predictor ────────────────────────────────────────────────
print('Loading Phil Sea SST (MAM) …')
phil_raw = []
for yr in YEARS:
    sl = []
    for mo in [3, 4, 5]:
        try:
            ds  = xr.open_dataset(f'{SST_DIR}/ERA5m_{yr}{mo:02d}.nc')
            sst = ds['sst'].squeeze()
            sl.append(lwm_1d(sst.values, sst.latitude.values,
                             sst.longitude.values, 5, 20, 120, 150))
            ds.close()
        except Exception:
            sl.append(np.nan)
    phil_raw.append(np.nanmean(sl))
phil_raw = np.array(phil_raw)
phil_dt  = detrend_1d(YEARS, phil_raw)

# ── 7. Subset to overlap years ────────────────────────────────────────────────
idx       = np.array([np.where(YEARS == y)[0][0] for y in yrs_ov])
ze_o      = ze_dt[idx]
ze_raw_o  = ze_raw[idx]
jl_o      = jetlat_dt[idx]
jl_raw_o  = jetlat_raw[idx]
tp_o      = tp_dt[idx]
phil_o    = phil_dt[idx]

hfd_sec_raw = np.array([HFD_SEC[y] for y in yrs_ov])
hfd_kor_raw = np.array([HFD_KOR[y] for y in yrs_ov])
hfd_jap_raw = np.array([HFD_JAP[y] for y in yrs_ov])
hfd_kj_raw  = (hfd_kor_raw + hfd_jap_raw) / 2

hfd_sec = detrend_1d(yrs_ov, hfd_sec_raw)
hfd_kor = detrend_1d(yrs_ov, hfd_kor_raw)
hfd_jap = detrend_1d(yrs_ov, hfd_jap_raw)
hfd_kj  = detrend_1d(yrs_ov, hfd_kj_raw)

# ── 8. Correlations ───────────────────────────────────────────────────────────
print('Computing correlations …')

# Stage 1
r_tp_ze,   p_tp_ze   = stats.pearsonr(tp_o,   ze_o)
r_ps_jl,   p_ps_jl   = stats.pearsonr(phil_o, jl_o)
r_loo_tp_ze,  _ = loyo(tp_o,   ze_o)
r_loo_ps_jl,  _ = loyo(phil_o, jl_o)

# Stage 2
r_ze_sec,  p_ze_sec  = stats.pearsonr(ze_o,  hfd_sec)
r_jl_kj,   p_jl_kj   = stats.pearsonr(jl_o,  hfd_kj)
r_jl_kor,  p_jl_kor  = stats.pearsonr(jl_o,  hfd_kor)
r_jl_jap,  p_jl_jap  = stats.pearsonr(jl_o,  hfd_jap)
r_loo_ze_sec, _ = loyo(ze_o,  hfd_sec)
r_loo_jl_kj,  _ = loyo(jl_o,  hfd_kj)

# Tercile composites
tc_tp_sec  = get_tercile_means(tp_o,   hfd_sec_raw)
tc_ze_sec  = get_tercile_means(ze_o,   hfd_sec_raw)
tc_ps_kj   = get_tercile_means(phil_o, hfd_kj_raw)
tc_jl_kj   = get_tercile_means(jl_o,   hfd_kj_raw)
tc_ps_kor  = get_tercile_means(phil_o, hfd_kor_raw)
tc_ps_jap  = get_tercile_means(phil_o, hfd_jap_raw)
tc_jl_kor  = get_tercile_means(jl_o,   hfd_kor_raw)
tc_jl_jap  = get_tercile_means(jl_o,   hfd_jap_raw)

print(f'\n  Stage1 TP→ZE:    r={r_tp_ze:+.3f}{star(p_tp_ze)}, LOYO={r_loo_tp_ze:+.3f}')
print(f'  Stage1 Phil→JL:  r={r_ps_jl:+.3f}{star(p_ps_jl)}, LOYO={r_loo_ps_jl:+.3f}')
print(f'  Stage2 ZE→SEC:   r={r_ze_sec:+.3f}{star(p_ze_sec)}, LOYO={r_loo_ze_sec:+.3f}')
print(f'  Stage2 JL→KJ:    r={r_jl_kj:+.3f}{star(p_jl_kj)}, LOYO={r_loo_jl_kj:+.3f}')
print(f'  Stage2 JL→Korea: r={r_jl_kor:+.3f}{star(p_jl_kor)}')
print(f'  Stage2 JL→Japan: r={r_jl_jap:+.3f}{star(p_jl_jap)}')

# ── 9. Figure ─────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 12,
    'axes.titlesize': 12, 'axes.labelsize': 11,
    'xtick.labelsize': 10, 'ytick.labelsize': 10,
    'legend.fontsize': 10, 'figure.dpi': 150,
})

# Color scheme
C1   = '#C62828'   # TP / ZE / pathway 1 accent
C2   = '#1565C0'   # Phil / Jet / pathway 2 accent
CBAR = ['#2166AC', '#D1E5F0', '#F7F7F7', '#FDDBC7', '#D6604D']

# Year colormap
yr_mid  = 2001
cmap_yr = plt.cm.RdBu_r
norm_yr = mcolors.TwoSlopeNorm(vmin=yrs_ov.min(), vcenter=yr_mid, vmax=yrs_ov.max())

fig = plt.figure(figsize=(15, 9.5))
gs  = gridspec.GridSpec(2, 3, figure=fig,
                         top=.955, bottom=.07,
                         left=.07, right=.97,
                         hspace=.38, wspace=.32)

# ── Helper: scatter + regression ─────────────────────────────────────────────
def scatter_regr(ax, x, y, r, p, xlabel, ylabel, title, color,
                 year_color=True, annotate_yrs=None):
    if year_color:
        sc = ax.scatter(x, y, c=yrs_ov, cmap=cmap_yr, norm=norm_yr,
                        s=40, zorder=4, edgecolors='k', linewidths=.35)
    else:
        sc = ax.scatter(x, y, color=color, s=40, zorder=4,
                        edgecolors='k', linewidths=.35, alpha=.8)
    # regression
    sl2, ic2 = np.polyfit(x, y, 1)
    xf = np.linspace(x.min(), x.max(), 100)
    ax.plot(xf, sl2 * xf + ic2, color=color, lw=1.8, ls='--', zorder=3)
    ax.axhline(0, color='#aaa', lw=.6)
    ax.axvline(0, color='#aaa', lw=.6)
    # r annotation
    ax.text(.05, .96, f'r = {r:+.2f}{star(p)}',
            transform=ax.transAxes, va='top', fontsize=12,
            fontweight='bold', color=color)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontweight='bold', pad=4)
    ax.spines[['top', 'right']].set_visible(False)
    if annotate_yrs:
        for yi, (xi, yi2) in enumerate(zip(x, y)):
            if yrs_ov[yi] in annotate_yrs:
                ax.annotate(str(yrs_ov[yi]), (xi, yi2),
                            textcoords='offset points', xytext=(4, 3),
                            fontsize=8, color='#444')
    return sc

# ── Helper: tercile bar plot ──────────────────────────────────────────────────
def tercile_bars(ax, tc_spring, tc_circ, region_label, pathway_color,
                 unit='events\ngrid⁻¹', clim_val=None):
    """
    Two paired bar groups:
      Left:  HFD anomaly by Spring predictor tercile (TP or Phil SST)
      Right: HFD anomaly by Circulation index tercile (ZE or Jet Lat)
    """
    cats    = ['High', 'Mid', 'Low']
    cats_r  = ['High', 'Mid', 'Low']
    xs      = np.array([0, 1, 2])
    width   = 0.35

    colors_hi = ['#D6604D', '#F7F7F7', '#4393C3']  # hi=red, mid=white, lo=blue

    vals_sp = [tc_spring['hi_a'], tc_spring['mi_a'], tc_spring['lo_a']]
    vals_ci = [tc_circ['hi_a'],   tc_circ['mi_a'],   tc_circ['lo_a']]

    bar_colors = [colors_hi[i] for i in range(3)]
    bars1 = ax.bar(xs - width/2, vals_sp, width,
                   color=bar_colors, edgecolor='k', linewidth=.7,
                   label='Spring predictor')
    bars2 = ax.bar(xs + width/2, vals_ci, width,
                   color=bar_colors, edgecolor='k', linewidth=.7,
                   hatch='///', label='Circulation index')

    ax.axhline(0, color='k', lw=.8)

    # value labels
    for b in bars1:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width()/2, h + (1 if h >= 0 else -2.5),
                f'{h:+.0f}%', ha='center', va='bottom' if h >= 0 else 'top',
                fontsize=9, fontweight='bold')
    for b in bars2:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width()/2, h + (1 if h >= 0 else -2.5),
                f'{h:+.0f}%', ha='center', va='bottom' if h >= 0 else 'top',
                fontsize=9, color='#555')

    ax.set_xticks(xs)
    ax.set_xticklabels(['High\n(top 1/3)', 'Mid\n(mid 1/3)', 'Low\n(bot 1/3)'],
                       fontsize=9)
    ax.set_ylabel(f'HFD anomaly (%)', fontsize=10)
    ax.set_title(f'HFD anomaly by predictor category\n({region_label})',
                 fontweight='bold', pad=4)
    ax.spines[['top', 'right']].set_visible(False)

    # legend
    p1 = mpatches.Patch(facecolor='#D1D1D1', edgecolor='k', lw=.7, label='Spring pred.')
    p2 = mpatches.Patch(facecolor='#D1D1D1', edgecolor='k', lw=.7,
                         hatch='///', label='Circ. index')
    ax.legend(handles=[p1, p2], frameon=False, fontsize=9, loc='lower center',
              ncol=2, bbox_to_anchor=(0.5, -0.02))

# ─── PATHWAY 1: TP AMJ → ZE → SE China HFD ───────────────────────────────────
# (a) TP AMJ vs ZE
ax_a = fig.add_subplot(gs[0, 0])
sc_a = scatter_regr(ax_a, tp_o, ze_o,
                    r_tp_ze, p_tp_ze,
                    xlabel='TP GPH500 (AMJ, detrended, m)',
                    ylabel='ZE (JA, detrended, °lon)',
                    title='(a) TP GPH500(AMJ) → ZE(JA)',
                    color=C1, year_color=True,
                    annotate_yrs=[1994, 2003, 2013, 2018, 2022])

# (b) ZE vs SE China HFD
ax_b = fig.add_subplot(gs[0, 1])
sc_b = scatter_regr(ax_b, ze_o, hfd_sec,
                    r_ze_sec, p_ze_sec,
                    xlabel='ZE (JA, detrended, °lon)',
                    ylabel='SE China HFD (detrended, events/grid)',
                    title='(b) ZE(JA) → SE China HFD',
                    color=C1, year_color=True,
                    annotate_yrs=[1994, 2003, 2013, 2022])

# (c) Tercile bars — SE China HFD
ax_c = fig.add_subplot(gs[0, 2])
tercile_bars(ax_c, tc_tp_sec, tc_ze_sec,
             region_label='SE China',
             pathway_color=C1)
# Add annotation for pathway 1
r_chain1 = r_tp_ze * r_ze_sec  # approximate path coefficient
ax_c.text(0.98, 0.98,
          f'TP AMJ → ZE:    r={r_tp_ze:+.2f}{star(p_tp_ze)}\n'
          f'ZE → SE China:  r={r_ze_sec:+.2f}{star(p_ze_sec)}\n'
          f'LOYO skill:     {r_loo_ze_sec:+.2f}',
          transform=ax_c.transAxes, va='top', ha='right',
          fontsize=8.5, color='#333',
          bbox=dict(fc='#FFF5F5', ec=C1, lw=.7, pad=3))

# ─── PATHWAY 2: Phil SST → Jet Lat → Korea/Japan HFD ────────────────────────
# (d) Phil SST vs Jet Lat
ax_d = fig.add_subplot(gs[1, 0])
sc_d = scatter_regr(ax_d, phil_o, jl_o,
                    r_ps_jl, p_ps_jl,
                    xlabel='Phil Sea SST (MAM, detrended, K)',
                    ylabel='Jet Latitude (JA, detrended, °N)',
                    title='(d) Phil SST(MAM) → Jet Lat(JA)',
                    color=C2, year_color=True,
                    annotate_yrs=[1994, 2010, 2018, 2022])

# (e) Jet Lat vs Korea+Japan HFD
ax_e = fig.add_subplot(gs[1, 1])
sc_e = scatter_regr(ax_e, jl_o, hfd_kj,
                    r_jl_kj, p_jl_kj,
                    xlabel='Jet Latitude (JA, detrended, °N)',
                    ylabel='Korea+Japan HFD (detrended, events/grid)',
                    title=f'(e) Jet Lat(JA) → Korea+Japan HFD',
                    color=C2, year_color=True,
                    annotate_yrs=[1994, 2010, 2018, 2022])

# Add Korea/Japan individual r in subplot
ax_e.text(.05, .82,
           f'Korea: r={r_jl_kor:+.2f}{star(p_jl_kor)}\n'
           f'Japan: r={r_jl_jap:+.2f}{star(p_jl_jap)}',
           transform=ax_e.transAxes, va='top', fontsize=9,
           color=C2, bbox=dict(fc='white', ec='none'))

# (f) Tercile bars — Korea+Japan HFD
ax_f = fig.add_subplot(gs[1, 2])
tercile_bars(ax_f, tc_ps_kj, tc_jl_kj,
             region_label='Korea + Japan',
             pathway_color=C2)
ax_f.text(0.98, 0.98,
          f'Phil SST → JL:  r={r_ps_jl:+.2f}{star(p_ps_jl)}\n'
          f'JL → K+J:      r={r_jl_kj:+.2f}{star(p_jl_kj)}\n'
          f'LOYO skill:     {r_loo_jl_kj:+.2f}',
          transform=ax_f.transAxes, va='top', ha='right',
          fontsize=8.5, color='#333',
          bbox=dict(fc='#F0F4FF', ec=C2, lw=.7, pad=3))

# ── Shared year colorbar ──────────────────────────────────────────────────────
cax = fig.add_axes([0.35, 0.02, 0.30, 0.018])
sm  = plt.cm.ScalarMappable(cmap=cmap_yr, norm=norm_yr)
sm.set_array([])
cb  = fig.colorbar(sm, cax=cax, orientation='horizontal',
                   ticks=[1979, 2001, 2023])
cb.ax.set_xticklabels(['1979', '2001', '2023'], fontsize=9)
cb.set_label('Year (blue=early, red=recent)', fontsize=9)

# ── Pathway labels ────────────────────────────────────────────────────────────
fig.text(0.01, 0.77, 'Pathway 1\n(TP heating\n→ ZE →\nSE China)',
         va='center', ha='left', fontsize=10, fontweight='bold', color=C1,
         rotation=0)
fig.text(0.01, 0.30, 'Pathway 2\n(Phil SST\n→ Jet →\nKorea/Japan)',
         va='center', ha='left', fontsize=10, fontweight='bold', color=C2,
         rotation=0)

# ── save ──────────────────────────────────────────────────────────────────────
os.makedirs(FIG_DIR, exist_ok=True)
out = f'{FIG_DIR}/Fig_Predictability_TP_ZE_PhilSST_JetLat.png'
fig.savefig(out, dpi=200, bbox_inches='tight')
print(f'Saved → {out}')
plt.close()
