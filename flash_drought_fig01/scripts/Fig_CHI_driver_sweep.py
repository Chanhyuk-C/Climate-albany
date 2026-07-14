import os
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'

"""
Comprehensive driver sweep: what causes strong KJ HFD intensity (CHI)?

Concurrent JA drivers:
  vpd_ja   : JA mean VPD = es(skt) - es(d2m) [hPa]
  tp_ja    : JA total precipitation [mm/month]
  sw_ja    : JA mean SW radiation downwelling [W/m²]
  omega_ja : JA mean omega at 500 hPa [Pa/s]  (+ = subsidence)
  sm_ja    : JA mean SM layer-1 [m³/m³]

Precursor drivers:
  sm_jun   : June SM [m³/m³]  (1-month lead)
  sm_may   : May SM [m³/m³]   (2-month lead)
  tp_amj   : Apr+May+Jun total precip [mm]  (pre-HFD season)

Output: Fig_CHI_driver_sweep.png / .pdf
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

G = 9.80665

# ── paths ─────────────────────────────────────────────────────────────────────
SL = Path("/data1/ERA5/single_level/monthly_1.0")
PL = Path("/data1/ERA5/pressure_level/monthly_1.0")
QUAL = Path("/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/"
            "Flash_drought/004.Teleconnection/figure01/EastAsia/"
            "true_vertical_overlap/FINAL_QUALITY")
CHI_CSV = QUAL / "chi_unprecedented_events.csv"
OUT_FIG = QUAL / "Fig_CHI_driver_sweep.png"
OUT_PDF = QUAL / "Fig_CHI_driver_sweep.pdf"

# ── domains ───────────────────────────────────────────────────────────────────
YEARS  = np.arange(1982, 2026)
NY     = len(YEARS)
KJ_LAT = (30, 45)
KJ_LON = (125, 145)
EA_LAT = (15, 65)
EA_LON = (60, 165)

def es_C(T_C):
    """Magnus formula, saturation vapour pressure (hPa), T in Celsius."""
    T_C = np.asarray(T_C, dtype=float)
    return 6.1078 * np.exp(17.27 * T_C / (T_C + 237.3))

def detrend_ts(x):
    x = np.asarray(x, dtype=float)
    valid = np.isfinite(x)
    if valid.sum() < 3:
        return x.copy()
    out = x.copy()
    out[valid] = x[valid] - np.polyval(np.polyfit(YEARS[valid], x[valid], 1), YEARS[valid])
    return out

def rp(x, y):
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 6:
        return np.nan, np.nan
    return stats.pearsonr(x[valid], y[valid])

def sig_str(p):
    if np.isnan(p): return ''
    return '***' if p<.001 else '**' if p<.01 else '*' if p<.05 else ('†' if p<.10 else 'n.s.')


# ── grid (from first file) ────────────────────────────────────────────────────
with nc.Dataset(SL / "skin_temperature/ERA5m_198201.nc") as d:
    lats_sl = np.array(d.variables['latitude'][:])   # 90→-90
    lons_sl = np.array(d.variables['longitude'][:])  # 0→359

iy_kj = np.where((lats_sl >= KJ_LAT[0]) & (lats_sl <= KJ_LAT[1]))[0]
ix_kj = np.where((lons_sl >= KJ_LON[0]) & (lons_sl <= KJ_LON[1]))[0]
iy_ea = np.where((lats_sl >= EA_LAT[0]) & (lats_sl <= EA_LAT[1]))[0]
ix_ea = np.where((lons_sl >= EA_LON[0]) & (lons_sl <= EA_LON[1]))[0]
lats_kj = lats_sl[iy_kj]
lats_ea = lats_sl[iy_ea]
lons_ea  = lons_sl[ix_ea]
w_kj    = np.cos(np.deg2rad(lats_kj))[:, None]

# omega grid (pressure level, lat also 90→-90)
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


def area_mean(arr2d, iy, ix, w):
    sub = arr2d[iy[0]:iy[-1]+1, ix[0]:ix[-1]+1]
    ww = np.where(np.isfinite(sub), w, np.nan)
    with np.errstate(invalid='ignore'):
        return float(np.nansum(sub * ww) / np.nansum(ww))


def load_sl(vdir, vname, yr, mo, iy, ix, w, scale=1.0, offset=0.0):
    """Load single-level ERA5 monthly, return KJ area mean."""
    f = SL / f"{vdir}/ERA5m_{yr:04d}{mo:02d}.nc"
    if not f.exists():
        return np.nan
    with nc.Dataset(f) as d:
        arr = np.array(d.variables[vname][0], dtype=np.float64)
    arr = np.where(np.abs(arr) > 1e10, np.nan, arr)
    arr = arr * scale + offset
    return area_mean(arr, iy, ix, w)


def load_pl_omega(yr, mo, iy, ix, w):
    """Load pressure level omega at 500 hPa, return KJ area mean."""
    f = PL / f"vertical_velocity/dataset/ERA5m_{yr:04d}{mo:02d}.nc"
    if not f.exists():
        return np.nan
    with nc.Dataset(f) as d:
        arr = np.array(d.variables['w'][0, LV500], dtype=np.float64)
    arr = np.where(np.abs(arr) > 1e5, np.nan, arr)
    return area_mean(arr, iy, ix, w)


# ── load all data ─────────────────────────────────────────────────────────────
print("Loading ERA5 monthly data for KJ domain ...")

# Initialize arrays
vpd_ja   = np.full(NY, np.nan)
tp_ja    = np.full(NY, np.nan)
sw_ja    = np.full(NY, np.nan)
omega_ja = np.full(NY, np.nan)
sm_ja    = np.full(NY, np.nan)
sm_may   = np.full(NY, np.nan)
sm_jun   = np.full(NY, np.nan)
tp_amj   = np.full(NY, np.nan)

# Also store EA spatial maps for composite
ea_tp_map  = np.full((NY, len(iy_ea), len(ix_ea)), np.nan)
ea_vpd_map = np.full((NY, len(iy_ea), len(ix_ea)), np.nan)


def load_sl_ea(vdir, vname, yr, mo, iy_ea, ix_ea, scale=1.0, offset=0.0):
    """Load single-level ERA5 monthly for EA domain."""
    f = SL / f"{vdir}/ERA5m_{yr:04d}{mo:02d}.nc"
    if not f.exists():
        return None
    with nc.Dataset(f) as d:
        arr = np.array(d.variables[vname][0,
                       iy_ea[0]:iy_ea[-1]+1,
                       ix_ea[0]:ix_ea[-1]+1], dtype=np.float64)
    arr = np.where(np.abs(arr) > 1e10, np.nan, arr)
    return arr * scale + offset


for yi, yr in enumerate(YEARS):
    # --- Concurrent JA (Jul+Aug) ---
    vpd_mo = []; tp_mo = []; sw_mo = []; omega_mo = []; sm_mo = []
    skt_ea_mo = []; d2m_ea_mo = []; tp_ea_mo = []
    tp_amj_list = []

    for mo in [7, 8]:
        ndays = calendar.monthrange(yr, mo)[1]
        # VPD: skt and d2m
        skt = load_sl('skin_temperature',       'skt',     yr, mo, iy_kj, ix_kj, w_kj,
                      offset=-273.15)
        d2m = load_sl('2m_dewpoint_temperature', 'd2m',    yr, mo, iy_kj, ix_kj, w_kj,
                      offset=-273.15)
        if np.isfinite(skt) and np.isfinite(d2m):
            vpd_mo.append(float(es_C(skt) - es_C(d2m)))

        # Precipitation: mtpr → mm/month
        mtp = load_sl('mean_total_precipitation_rate', 'mtpr', yr, mo,
                      iy_kj, ix_kj, w_kj, scale=86400*ndays)
        if np.isfinite(mtp):
            tp_mo.append(mtp)

        # SW radiation
        sw = load_sl('mean_surface_downward_short_wave_radiation_flux', 'msdwswrf',
                     yr, mo, iy_kj, ix_kj, w_kj)
        if np.isfinite(sw):
            sw_mo.append(sw)

        # Omega 500
        om = load_pl_omega(yr, mo, iy_kj_pl, ix_kj_pl, w_kj_pl)
        if np.isfinite(om):
            omega_mo.append(om)

        # SM
        sm = load_sl('volumetric_soil_water_layer_1', 'swvl1', yr, mo,
                     iy_kj, ix_kj, w_kj)
        if np.isfinite(sm) and sm > 0:
            sm_mo.append(sm)

        # EA maps
        skt_ea = load_sl_ea('skin_temperature', 'skt', yr, mo, iy_ea, ix_ea, offset=-273.15)
        d2m_ea = load_sl_ea('2m_dewpoint_temperature', 'd2m', yr, mo, iy_ea, ix_ea, offset=-273.15)
        if skt_ea is not None and d2m_ea is not None:
            skt_ea_mo.append(es_C(skt_ea) - es_C(d2m_ea))
        tp_ea = load_sl_ea('mean_total_precipitation_rate', 'mtpr', yr, mo,
                           iy_ea, ix_ea, scale=86400*ndays)
        if tp_ea is not None:
            tp_ea_mo.append(tp_ea)

    if vpd_mo:   vpd_ja[yi]   = np.nanmean(vpd_mo)
    if tp_mo:    tp_ja[yi]    = np.nansum(tp_mo)      # total JA precip
    if sw_mo:    sw_ja[yi]    = np.nanmean(sw_mo)
    if omega_mo: omega_ja[yi] = np.nanmean(omega_mo)
    if sm_mo:    sm_ja[yi]    = np.nanmean(sm_mo)
    if skt_ea_mo: ea_vpd_map[yi] = np.nanmean(skt_ea_mo, axis=0)
    if tp_ea_mo:  ea_tp_map[yi]  = np.nansum(tp_ea_mo, axis=0)

    # --- Precursor: May SM, June SM ---
    sm_may[yi] = load_sl('volumetric_soil_water_layer_1', 'swvl1', yr, 5,
                         iy_kj, ix_kj, w_kj)
    sm_jun_val = load_sl('volumetric_soil_water_layer_1', 'swvl1', yr, 6,
                         iy_kj, ix_kj, w_kj)
    if np.isfinite(sm_jun_val) and sm_jun_val > 0:
        sm_jun[yi] = sm_jun_val

    # --- Precursor: Apr+May+Jun total precipitation ---
    tp_amj_acc = 0.0
    for mo_pre in [4, 5, 6]:
        ndays = calendar.monthrange(yr, mo_pre)[1]
        v = load_sl('mean_total_precipitation_rate', 'mtpr', yr, mo_pre,
                    iy_kj, ix_kj, w_kj, scale=86400*ndays)
        if np.isfinite(v):
            tp_amj_acc += v
    tp_amj[yi] = tp_amj_acc if tp_amj_acc > 0 else np.nan

    if (yi + 1) % 11 == 0:
        print(f"  {yr} done ({yi+1}/{NY})")

print("Data loading complete.")
print(f"  Sample vpd_ja 2022: {vpd_ja[YEARS==2022][0]:.2f} hPa")
print(f"  Sample tp_ja 2022:  {tp_ja[YEARS==2022][0]:.1f} mm")


# ── CHI ───────────────────────────────────────────────────────────────────────
df_chi = pd.read_csv(CHI_CSV)
col_kj = [c for c in df_chi.columns if 'korea' in c.lower() or 'kj' in c.lower()][0]
chi_raw = df_chi.set_index('year')[col_kj].reindex(YEARS).values.astype(float)
chi_dt  = detrend_ts(chi_raw)


# ── correlations ──────────────────────────────────────────────────────────────
print("\n=== Detrended correlations vs KJ CHI ===")

drivers = {
    # (ts, label, sign_convention, color, category)
    'vpd_ja':   (vpd_ja,   'JA VPD\n(skt−d2m, hPa)',     +1, '#C62828', 'Concurrent'),
    'tp_ja':    (tp_ja,    'JA Precipitation\n(mm)',       -1, '#1565C0', 'Concurrent'),
    'sw_ja':    (sw_ja,    'JA SW Radiation\n(W/m²)',      +1, '#F57C00', 'Concurrent'),
    'omega_ja': (omega_ja, 'JA Omega500\n(Pa/s, +↓)',      +1, '#6A1B9A', 'Concurrent'),
    'sm_ja':    (sm_ja,    'JA Soil Moisture\n(m³/m³)',    -1, '#00838F', 'Concurrent'),
    'sm_jun':   (sm_jun,   'Jun SM\n(m³/m³)',              -1, '#558B2F', 'Precursor'),
    'sm_may':   (sm_may,   'May SM\n(m³/m³)',              -1, '#827717', 'Precursor'),
    'tp_amj':   (tp_amj,   'AMJ Precipitation\n(mm)',      -1, '#37474F', 'Precursor'),
}

results = {}
for key, (ts, label, sign, col, cat) in drivers.items():
    ts_dt = detrend_ts(ts)
    # sign convention: flip so positive r = "more extreme CHI"
    ts_plot = ts_dt * sign
    r, p = rp(ts_plot, chi_dt)
    r_raw, p_raw = rp(ts * sign, chi_raw)
    ss = sig_str(p)
    print(f"  {key:12s}: r={r:.3f} {ss:4s}  r_raw={r_raw:.3f}  [{cat}]")
    results[key] = (ts, ts_dt, ts_plot, label, sign, col, cat, r, p, r_raw, p_raw)


# ── composites ────────────────────────────────────────────────────────────────
valid_idx = np.where(np.isfinite(chi_raw))[0]
sorted_i  = valid_idx[np.argsort(chi_raw[valid_idx])]
N_COMP = 7
top_i = sorted_i[-N_COMP:]
bot_i = sorted_i[:N_COMP]
print(f"\nTop-{N_COMP} CHI years: {YEARS[top_i]}  CHI={chi_raw[top_i].round(2)}")
print(f"Bot-{N_COMP} CHI years: {YEARS[bot_i]}  CHI={chi_raw[bot_i].round(2)}")

# Climatology for composites
ea_tp_clim  = np.nanmean(ea_tp_map,  axis=0)
ea_vpd_clim = np.nanmean(ea_vpd_map, axis=0)
ea_tp_anom  = ea_tp_map  - ea_tp_clim[None]
ea_vpd_anom = ea_vpd_map - ea_vpd_clim[None]

comp_tp_diff  = np.nanmean(ea_tp_anom[top_i],  axis=0) - np.nanmean(ea_tp_anom[bot_i],  axis=0)
comp_vpd_diff = np.nanmean(ea_vpd_anom[top_i], axis=0) - np.nanmean(ea_vpd_anom[bot_i], axis=0)

# t-test for significance stippling (tp composite)
from scipy.stats import ttest_ind
p_tp_map = np.full(comp_tp_diff.shape, np.nan)
for ii in range(comp_tp_diff.shape[0]):
    for jj in range(comp_tp_diff.shape[1]):
        a = ea_tp_anom[top_i, ii, jj]; b = ea_tp_anom[bot_i, ii, jj]
        if np.isfinite(a).sum() >= 3 and np.isfinite(b).sum() >= 3:
            _, pv = ttest_ind(a[np.isfinite(a)], b[np.isfinite(b)])
            p_tp_map[ii, jj] = pv


# ── MLR (best combination) ────────────────────────────────────────────────────
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

best_keys = sorted(results.keys(),
                   key=lambda k: abs(results[k][7]), reverse=True)[:3]
print(f"\nTop-3 drivers: {best_keys}")
X_parts = []
for k in best_keys:
    ts, ts_dt, ts_plot, *_ = results[k]
    X_parts.append(ts_plot)

X = np.column_stack(X_parts)
y = chi_dt
valid_mlr = np.all(np.isfinite(X), axis=1) & np.isfinite(y)
if valid_mlr.sum() >= 10:
    from numpy.polynomial import polynomial as P
    # Simple OLS
    Xv = X[valid_mlr]; yv = y[valid_mlr]
    Xsc = (Xv - Xv.mean(axis=0)) / Xv.std(axis=0)
    from numpy.linalg import lstsq
    coef, _, _, _ = lstsq(np.c_[np.ones(Xsc.shape[0]), Xsc], yv, rcond=None)
    yhat = np.c_[np.ones(Xsc.shape[0]), Xsc] @ coef
    r_mlr, p_mlr = stats.pearsonr(yhat, yv)
    r2_mlr = r_mlr**2
    print(f"MLR (top-3): R={r_mlr:.3f}, R²={r2_mlr:.3f} {sig_str(p_mlr)}")
else:
    r_mlr, p_mlr, r2_mlr = np.nan, np.nan, np.nan


# ── FIGURE ────────────────────────────────────────────────────────────────────
print("\nPlotting ...")
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9,
    'axes.labelsize': 9, 'axes.titlesize': 9,
    'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'legend.fontsize': 7.5,
})

fig = plt.figure(figsize=(18, 13))
gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

CMAP_YR = plt.cm.RdYlBu_r

# ── (a) Ranked correlation bar chart ─────────────────────────────────────────
ax_a = fig.add_subplot(gs[0, :2])
sorted_keys = sorted(results.keys(), key=lambda k: results[k][7], reverse=True)
r_vals = [results[k][7]  for k in sorted_keys]
p_vals = [results[k][8]  for k in sorted_keys]
cols   = [results[k][5]  for k in sorted_keys]
cats   = [results[k][6]  for k in sorted_keys]
xlabels = [results[k][3] for k in sorted_keys]

x_pos = np.arange(len(r_vals))
hatch_list = ['' if c == 'Concurrent' else '//' for c in cats]
for xi, (r, p, col, ht) in enumerate(zip(r_vals, p_vals, cols, hatch_list)):
    ax_a.bar(xi, r, color=col, alpha=0.85, edgecolor='k', linewidth=0.7, hatch=ht,
             label=cats[xi] if xi in [0, sum(c=='Concurrent' for c in cats)] else '')
    ss = sig_str(p)
    if ss and ss != 'n.s.':
        ax_a.text(xi, r + (0.015 if r >= 0 else -0.03), ss,
                  ha='center', va='bottom', fontsize=9, fontweight='bold')

ax_a.axhline(0, color='k', lw=0.7)
from scipy.stats import t as tdist
r05 = np.sqrt(tdist.ppf(0.975, NY-2)**2 / (NY-2 + tdist.ppf(0.975, NY-2)**2))
r10 = np.sqrt(tdist.ppf(0.95,  NY-2)**2 / (NY-2 + tdist.ppf(0.95,  NY-2)**2))
ax_a.axhline( r05, color='k',    lw=0.9, ls='--', alpha=0.6)
ax_a.axhline(-r05, color='k',    lw=0.9, ls='--', alpha=0.6)
ax_a.axhline( r10, color='gray', lw=0.7, ls=':',  alpha=0.6)
ax_a.text(len(r_vals)-0.5, r05+0.015, 'p=0.05', fontsize=7.5, color='k', ha='right')
ax_a.text(len(r_vals)-0.5, r10+0.015, 'p=0.10', fontsize=7.5, color='gray', ha='right')

ax_a.set_xticks(x_pos)
ax_a.set_xticklabels([l.replace('\n', ' ') for l in xlabels], fontsize=8, rotation=20, ha='right')
ax_a.set_ylabel('Detrended r (vs KJ JA CHI)', fontsize=9)
ax_a.set_ylim(-0.75, 0.85)
ax_a.set_title(f"(a) Driver sweep: correlation with KJ HFD intensity (CHI)\n"
               f"Solid=concurrent JA, Hatched=precursor   [MLR top-3: R²={r2_mlr:.2f}{sig_str(p_mlr) if not np.isnan(p_mlr) else ''}]",
               loc='left', fontweight='bold', fontsize=9)
# Legend for hatching
from matplotlib.patches import Patch
handles = [Patch(facecolor='gray', label='Concurrent JA'),
           Patch(facecolor='gray', hatch='//', label='Precursor')]
ax_a.legend(handles=handles, fontsize=7.5, loc='lower right')


# ── (b) Best concurrent scatter ───────────────────────────────────────────────
best_conc = [k for k in sorted_keys if results[k][6] == 'Concurrent'][0]
ax_b = fig.add_subplot(gs[0, 2])
ts_bc, ts_dt_bc, ts_plot_bc, label_bc, sign_bc, col_bc, _, r_bc, p_bc, *_ = results[best_conc]
valid_b = np.isfinite(ts_plot_bc) & np.isfinite(chi_dt)
sc_b = ax_b.scatter(ts_plot_bc[valid_b], chi_dt[valid_b],
                    c=YEARS[valid_b], cmap=CMAP_YR, s=35, alpha=0.75, zorder=3)
plt.colorbar(sc_b, ax=ax_b, label='Year', fraction=0.05, pad=0.04)
for yr in [1994, 2015, 2018, 2022, 2023, 2025]:
    idx = np.where(YEARS == yr)[0]
    if idx.size and valid_b[idx[0]]:
        ax_b.annotate(str(yr), (ts_plot_bc[idx[0]], chi_dt[idx[0]]),
                      textcoords='offset points', xytext=(3,2),
                      fontsize=7, fontweight='bold')
if valid_b.sum() >= 3:
    m, b2 = np.polyfit(ts_plot_bc[valid_b], chi_dt[valid_b], 1)
    xx = np.linspace(ts_plot_bc[valid_b].min(), ts_plot_bc[valid_b].max(), 50)
    ax_b.plot(xx, m*xx+b2, '--', color=col_bc, lw=1.5)
ax_b.axhline(0, color='k', lw=0.4); ax_b.axvline(0, color='k', lw=0.4)
xlabel_bc = ('−' if sign_bc < 0 else '') + label_bc.replace('\n', ' ')
ax_b.set_xlabel(xlabel_bc, fontsize=8)
ax_b.set_ylabel('KJ CHI (detrended)', fontsize=8)
ax_b.set_title(f"(b) Best concurrent: {label_bc.split(chr(10))[0]}\nr={r_bc:.3f}{sig_str(p_bc)}",
               loc='left', fontweight='bold', fontsize=9)


# ── (c) Best precursor scatter ────────────────────────────────────────────────
best_prec = [k for k in sorted_keys if results[k][6] == 'Precursor'][0]
ax_c = fig.add_subplot(gs[1, 0])
ts_pc, ts_dt_pc, ts_plot_pc, label_pc, sign_pc, col_pc, _, r_pc, p_pc, *_ = results[best_prec]
valid_c = np.isfinite(ts_plot_pc) & np.isfinite(chi_dt)
sc_c = ax_c.scatter(ts_plot_pc[valid_c], chi_dt[valid_c],
                    c=YEARS[valid_c], cmap=CMAP_YR, s=35, alpha=0.75, zorder=3)
plt.colorbar(sc_c, ax=ax_c, label='Year', fraction=0.05, pad=0.04)
for yr in [1994, 2018, 2022, 2025]:
    idx = np.where(YEARS == yr)[0]
    if idx.size and valid_c[idx[0]]:
        ax_c.annotate(str(yr), (ts_plot_pc[idx[0]], chi_dt[idx[0]]),
                      textcoords='offset points', xytext=(3,2), fontsize=7, fontweight='bold')
if valid_c.sum() >= 3:
    m, b2 = np.polyfit(ts_plot_pc[valid_c], chi_dt[valid_c], 1)
    xx = np.linspace(ts_plot_pc[valid_c].min(), ts_plot_pc[valid_c].max(), 50)
    ax_c.plot(xx, m*xx+b2, '--', color=col_pc, lw=1.5)
ax_c.axhline(0, color='k', lw=0.4); ax_c.axvline(0, color='k', lw=0.4)
ax_c.set_xlabel(('−' if sign_pc < 0 else '') + label_pc.replace('\n', ' '), fontsize=8)
ax_c.set_ylabel('KJ CHI (detrended)', fontsize=8)
ax_c.set_title(f"(c) Best precursor: {label_pc.split(chr(10))[0]}\nr={r_pc:.3f}{sig_str(p_pc)}",
               loc='left', fontweight='bold', fontsize=9)


# ── (d) VPD time series ───────────────────────────────────────────────────────
ax_d = fig.add_subplot(gs[1, 1:])
ax_d2 = ax_d.twinx()
yr_valid = np.isfinite(vpd_ja) & np.isfinite(chi_raw)
ax_d.plot(YEARS[yr_valid], vpd_ja[yr_valid], color='#C62828', lw=1.5, label='JA VPD (hPa)')
ax_d.set_ylabel('JA KJ VPD (hPa)', color='#C62828', fontsize=8)
ax_d.tick_params(axis='y', labelcolor='#C62828', labelsize=7)
ax_d2.fill_between(YEARS[yr_valid], chi_raw[yr_valid], alpha=0.2, color='#1565C0')
ax_d2.plot(YEARS[yr_valid], chi_raw[yr_valid], color='#1565C0', lw=1.2, ls='--')
ax_d2.set_ylabel('KJ CHI', color='#1565C0', fontsize=8)
ax_d2.tick_params(axis='y', labelcolor='#1565C0', labelsize=7)
for yr in [1994, 2018, 2022, 2025]:
    if yr in YEARS[yr_valid]:
        idx = np.where(YEARS==yr)[0][0]
        ax_d.annotate(str(yr), (yr, vpd_ja[idx]), textcoords='offset points',
                      xytext=(0,4), fontsize=7, color='k', ha='center')
ax_d.set_title(f"(d) JA KJ VPD vs CHI  r={results['vpd_ja'][7]:.3f}{sig_str(results['vpd_ja'][8])}",
               loc='left', fontweight='bold', fontsize=9)
ax_d.set_xlim(1981, 2026)


# ── (e) Precipitation composite map (Top−Bot CHI) ────────────────────────────
def map_panel(ax, data, lons, lats, pmap, title, cmap='BrBG', vmax=50):
    proj = ccrs.PlateCarree()
    ax.set_extent([EA_LON[0], EA_LON[1], EA_LAT[0], EA_LAT[1]], crs=proj)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.6)
    ax.add_feature(cfeature.BORDERS, linewidth=0.3, linestyle=':')
    ax.add_feature(cfeature.LAND, facecolor='#f5f5f5', zorder=0)
    lo2d, la2d = np.meshgrid(lons, lats)
    cf = ax.contourf(lo2d, la2d, data, levels=np.linspace(-vmax, vmax, 21),
                     cmap=cmap, extend='both', transform=proj)
    plt.colorbar(cf, ax=ax, orientation='horizontal', fraction=0.04,
                 pad=0.04, shrink=0.85, label='mm (or hPa)')
    if pmap is not None:
        sig = pmap < 0.10
        ax.scatter(lo2d[sig], la2d[sig], color='k', s=1.5,
                   alpha=0.5, transform=proj, zorder=4)
    from matplotlib.patches import Rectangle
    rect = Rectangle((KJ_LON[0], KJ_LAT[0]),
                     KJ_LON[1]-KJ_LON[0], KJ_LAT[1]-KJ_LAT[0],
                     lw=2, edgecolor='k', facecolor='none',
                     transform=proj, zorder=5)
    ax.add_patch(rect)
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color='gray', alpha=0.4)
    gl.top_labels = False; gl.right_labels = False
    gl.xlabel_style = {'size': 6}; gl.ylabel_style = {'size': 6}
    ax.set_title(title, loc='left', fontweight='bold', fontsize=8.5)

ax_e = fig.add_subplot(gs[2, :2], projection=ccrs.PlateCarree())
map_panel(ax_e, comp_tp_diff, lons_ea, lats_ea, p_tp_map,
          f"(e) Precip anomaly: Top-{N_COMP} minus Bot-{N_COMP} CHI years\n"
          f"(+ve = more rain in high-CHI yrs;  stipple: p<0.10)",
          cmap='BrBG', vmax=60)

# ── (f) VPD composite map ────────────────────────────────────────────────────
ax_f = fig.add_subplot(gs[2, 2], projection=ccrs.PlateCarree())
map_panel(ax_f, comp_vpd_diff, lons_ea, lats_ea, None,
          f"(f) VPD anomaly: Top-{N_COMP} minus Bot-{N_COMP} CHI years",
          cmap='RdBu_r', vmax=4)

plt.suptitle(
    "KJ HFD 강도(CHI) 드라이버 탐색 — Concurrent JA vs Precursor\n"
    "(ERA5 monthly 1982–2025 | KJ: 30–45°N, 125–145°E | all detrended)",
    fontsize=10.5, fontweight='bold', y=1.02)

plt.savefig(OUT_FIG, dpi=200, bbox_inches='tight')
plt.savefig(OUT_PDF, dpi=150, bbox_inches='tight')
plt.close()
print(f"\nSaved: {OUT_FIG}")
print("Done.")
