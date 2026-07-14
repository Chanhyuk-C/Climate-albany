import os
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'

"""
External driver analysis: what forces high KJ HFD intensity (CHI)?

핵심 아이디어:
- SM/VPD는 CHI 정의에 포함 → 제외
- Tair, Rainf, SWdown은 진정한 외부 강제인자
- 전체 JA 기간 vs HFD 활성 펜타드 한정 비교
  → 이벤트 한정 신호가 더 강할 것으로 기대

데이터:
  ERA5_INPUT pentad: Tair[°C], Rainf[mm/d], SWdown, VPD [0.5°, 1980-2025]
  ERA5-land SM pentad: swvl1 [0.1°, 1982-2025]
    → P40 기반 HFD 활성 펜타드 마스크

Output: Fig_CHI_external_driver.png
"""

import numpy as np
import pandas as pd
import netCDF4 as nc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ── paths ─────────────────────────────────────────────────────────────────────
ERA5_INPUT = Path("/data1/backup/ChanhyukChoi/001.SPS_personal/00.OBS/"
                  "Daily_Soilmoisture/06.NoahMP/Make_pentad_for_DL/"
                  "ERA5_INPUT_pentad_19802025.nc")
SM_PENTAD  = Path("/data1/backup/ChanhyukChoi/001.SPS_personal/00.OBS/"
                  "Daily_Soilmoisture/02.ERA5_land/00.data/"
                  "ERA5-land_Easia_SMV_pentad_19822025.nc")
QUAL = Path("/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/"
            "Flash_drought/004.Teleconnection/figure01/EastAsia/"
            "true_vertical_overlap/FINAL_QUALITY")
CHI_CSV = QUAL / "chi_unprecedented_events.csv"
OUT_FIG = QUAL / "Fig_CHI_external_driver.png"
OUT_PDF = QUAL / "Fig_CHI_external_driver.pdf"

YEARS  = np.arange(1982, 2026)
NY     = len(YEARS)
KJ_LAT = (30, 45)
KJ_LON = (125, 145)

def detrend_ts(x):
    x = np.asarray(x, dtype=float)
    valid = np.isfinite(x)
    if valid.sum() < 3: return x.copy()
    out = x.copy()
    out[valid] = x[valid] - np.polyval(np.polyfit(YEARS[valid], x[valid], 1), YEARS[valid])
    return out

def rp(x, y):
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 6: return np.nan, np.nan
    return stats.pearsonr(x[valid], y[valid])

def sig_str(p):
    if np.isnan(p): return ''
    return '***' if p<.001 else '**' if p<.01 else '*' if p<.05 else ('†' if p<.10 else 'n.s.')


# ─────────────────────────────────────────────────────────────────────────────
# 1. Load ERA5_INPUT pentad (Tair, Rainf, SWdown) — KJ domain
# ─────────────────────────────────────────────────────────────────────────────
print("[1/3] Loading ERA5_INPUT pentad (Tair, Rainf, SWdown) ...")
with nc.Dataset(ERA5_INPUT) as d:
    lats_in = np.array(d.variables['lat'][:])    # -89.75→89.75 ascending
    lons_in = np.array(d.variables['lon'][:])    # -179.75→179.75
    t_in    = d.variables['time']
    t_arr_in = nc.num2date(t_in[:], t_in.units)
    t_dates_in = pd.DatetimeIndex([pd.Timestamp(t.year, t.month, t.day) for t in t_arr_in])

    # KJ indices in ERA5_INPUT
    iy_kj_in = np.where((lats_in >= KJ_LAT[0]) & (lats_in <= KJ_LAT[1]))[0]
    ix_kj_in = np.where((lons_in >= KJ_LON[0]) & (lons_in <= KJ_LON[1]))[0]
    lats_kj_in = lats_in[iy_kj_in]
    w_kj_in  = np.cos(np.deg2rad(lats_kj_in))[:, None]

    mask_ja_in = (t_dates_in.month == 7) | (t_dates_in.month == 8)
    ja_yr_in   = t_dates_in[mask_ja_in].year.values
    n_ja_in    = mask_ja_in.sum()

    print(f"  ERA5_INPUT: {len(t_arr_in)} total pentads, {n_ja_in} JA pentads")
    print(f"  KJ subset: {len(iy_kj_in)} lat × {len(ix_kj_in)} lon")

    def load_var_kj(varname):
        """Load JA pentads for KJ domain, return (n_ja_in, nly, nlx)."""
        arr = np.array(d.variables[varname][mask_ja_in,
                       iy_kj_in[0]:iy_kj_in[-1]+1,
                       ix_kj_in[0]:ix_kj_in[-1]+1], dtype=np.float32)
        # fill large fill values
        arr = np.where(np.abs(arr) > 1e10, np.nan, arr)
        return arr

    tair_kj = load_var_kj('Tair')    # °C
    rain_kj = load_var_kj('Rainf')   # mm/day
    sw_kj   = load_var_kj('SWdown')  # W/m² (units tag is N/A but confirmed W/m²)
    vpd_kj  = load_var_kj('VPD')     # hPa

# Area-weighted mean for each JA pentad
def aw_mean(arr3d):
    """Area-weighted mean over KJ. arr3d: (ntime, nlat, nlon)."""
    w = np.where(np.isfinite(arr3d), w_kj_in[None,:,:], np.nan)
    return np.nansum(arr3d * w, axis=(1,2)) / np.nansum(w, axis=(1,2))

tair_kj_ts = aw_mean(tair_kj)   # (n_ja_in,)
rain_kj_ts = aw_mean(rain_kj)
sw_kj_ts   = aw_mean(sw_kj)
vpd_kj_ts  = aw_mean(vpd_kj)

print(f"  Sample Tair Jul1982: {tair_kj_ts[ja_yr_in==1982][0]:.1f}°C")
print(f"  Sample Rainf Jul1982: {rain_kj_ts[ja_yr_in==1982][0]:.1f} mm/d")
print(f"  Sample SWdown Jul1982: {sw_kj_ts[ja_yr_in==1982][0]:.1f} W/m²")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Load SM pentad (0.1°) → P40 climatology → HFD active mask for KJ
# ─────────────────────────────────────────────────────────────────────────────
print("[2/3] Loading SM pentad (ERA5-land 0.1°) for KJ ...")
with nc.Dataset(SM_PENTAD) as d:
    lats_sm = np.array(d.variables['lat'][:])    # 10→59.9 ascending
    lons_sm = np.array(d.variables['lon'][:])    # 30→150
    t_sm    = d.variables['time']
    t_arr_sm = nc.num2date(t_sm[:], t_sm.units)
    t_dates_sm = pd.DatetimeIndex([pd.Timestamp(t.year, t.month, t.day) for t in t_arr_sm])

    iy_kj_sm = np.where((lats_sm >= KJ_LAT[0]) & (lats_sm <= KJ_LAT[1]))[0]
    ix_kj_sm = np.where((lons_sm >= KJ_LON[0]) & (lons_sm <= KJ_LON[1]))[0]

    mask_ja_sm = (t_dates_sm.month == 7) | (t_dates_sm.month == 8)
    ja_yr_sm   = t_dates_sm[mask_ja_sm].year.values
    n_ja_sm    = mask_ja_sm.sum()
    print(f"  SM pentad: {len(t_arr_sm)} total, {n_ja_sm} JA pentads")
    print(f"  SM KJ subset: {len(iy_kj_sm)} lat × {len(ix_kj_sm)} lon  (~0.1°)")

    # Load SM at KJ (all JA pentads)
    sm_kj_raw = np.array(d.variables['swvl1'][np.where(mask_ja_sm)[0],
                          iy_kj_sm[0]:iy_kj_sm[-1]+1,
                          ix_kj_sm[0]:ix_kj_sm[-1]+1], dtype=np.float32)

sm_kj_raw = np.where((sm_kj_raw < 0) | (sm_kj_raw > 1), np.nan, sm_kj_raw)
print(f"  SM loaded: shape={sm_kj_raw.shape}, sample={np.nanmean(sm_kj_raw[:5]):.3f}")

# Compute P40 climatology per grid point (JA pentads only)
p40_kj = np.nanpercentile(sm_kj_raw, 40, axis=0)  # shape (nlat_sm_kj, nlon_sm_kj)

# HFD active mask: fraction of KJ grid points where SM < P40
sm_below_p40 = sm_kj_raw < p40_kj[None, :, :]     # (n_ja_sm, nlat, nlon)
hfd_frac_ja  = np.nanmean(sm_below_p40, axis=(1,2)) # (n_ja_sm,) fraction of KJ below P40
# HFD "event" pentad = fraction ≥ 0.3 (at least 30% of KJ below P40)
HFD_THRESH = 0.3
hfd_active = hfd_frac_ja >= HFD_THRESH
print(f"  HFD active pentads: {hfd_active.sum()} / {n_ja_sm} "
      f"({100*hfd_active.mean():.1f}%)")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Annual metrics: whole-JA vs event-restricted
# ─────────────────────────────────────────────────────────────────────────────
# SM grid for ERA5_INPUT: 1982-2025; ERA5_INPUT: 1980-2025
# Align by year
tair_ja_full = np.full(NY, np.nan)   # whole-JA mean
rain_ja_full = np.full(NY, np.nan)
sw_ja_full   = np.full(NY, np.nan)
vpd_ja_full  = np.full(NY, np.nan)

tair_ev   = np.full(NY, np.nan)     # HFD-event-period mean
rain_ev   = np.full(NY, np.nan)
sw_ev     = np.full(NY, np.nan)
vpd_ev    = np.full(NY, np.nan)
n_ev_pent = np.full(NY, np.nan)     # number of event pentads per year

for yi, yr in enumerate(YEARS):
    # Whole-JA from ERA5_INPUT
    mask_yr_in = ja_yr_in == yr
    if mask_yr_in.sum() > 0:
        tair_ja_full[yi] = np.nanmean(tair_kj_ts[mask_yr_in])
        rain_ja_full[yi] = np.nanmean(rain_kj_ts[mask_yr_in])
        sw_ja_full[yi]   = np.nanmean(sw_kj_ts[mask_yr_in])
        vpd_ja_full[yi]  = np.nanmean(vpd_kj_ts[mask_yr_in])

    # Event-restricted from ERA5_INPUT, using HFD mask from SM pentad
    mask_yr_sm = ja_yr_sm == yr
    if mask_yr_sm.sum() == 0: continue
    ev_mask = hfd_active[mask_yr_sm]   # event pentads this year
    n_ev_pent[yi] = ev_mask.sum()

    if ev_mask.sum() >= 2:
        # ERA5_INPUT and SM have different time series lengths (IN: 1980-2025, SM: 1982-2025)
        # But ja_yr_in and ja_yr_sm should match for 1982-2025
        mask_yr_in2 = ja_yr_in == yr
        in_pentads = np.where(mask_yr_in2)[0]
        sm_pentads = np.where(mask_yr_sm)[0]
        # Number of JA pentads should be same (12-13 per year)
        n_match = min(len(in_pentads), ev_mask.sum() if False else len(in_pentads))
        # Map SM event mask to IN indices (same calendar position)
        ev_mask_aligned = ev_mask[:len(in_pentads)]
        if ev_mask_aligned.sum() >= 2:
            tair_ev[yi] = np.nanmean(tair_kj_ts[in_pentads[ev_mask_aligned]])
            rain_ev[yi] = np.nanmean(rain_kj_ts[in_pentads[ev_mask_aligned]])
            sw_ev[yi]   = np.nanmean(sw_kj_ts[in_pentads[ev_mask_aligned]])
            vpd_ev[yi]  = np.nanmean(vpd_kj_ts[in_pentads[ev_mask_aligned]])

print(f"  n_ev_pent range: {np.nanmin(n_ev_pent):.0f}–{np.nanmax(n_ev_pent):.0f} per year")
print(f"  Years with ev data: {np.sum(np.isfinite(tair_ev))}/{NY}")


# ─────────────────────────────────────────────────────────────────────────────
# 4. CHI and correlations
# ─────────────────────────────────────────────────────────────────────────────
df_chi = pd.read_csv(CHI_CSV)
col_kj = [c for c in df_chi.columns if 'korea' in c.lower() or 'kj' in c.lower()][0]
chi_raw = df_chi.set_index('year')[col_kj].reindex(YEARS).values.astype(float)
chi_dt  = detrend_ts(chi_raw)

print("\n=== Correlations: external atmospheric drivers vs KJ CHI ===")
print(f"{'Driver':<35} {'r_full':>8} {'sig':>5}  {'r_event':>8} {'sig':>5}")
print("-" * 70)

drivers_full  = {'Tair':  tair_ja_full, 'Rainf (−)': rain_ja_full,
                 'SWdown': sw_ja_full,  'VPD (ref)': vpd_ja_full}
drivers_event = {'Tair':  tair_ev,      'Rainf (−)': rain_ev,
                 'SWdown': sw_ev,       'VPD (ref)': vpd_ev}
signs = {'Tair': +1, 'Rainf (−)': -1, 'SWdown': +1, 'VPD (ref)': +1}

corr_results = {}
for key in ['Tair', 'Rainf (−)', 'SWdown', 'VPD (ref)']:
    ts_f = drivers_full[key] * signs[key]
    ts_e = drivers_event[key] * signs[key]
    ts_f_dt = detrend_ts(drivers_full[key]) * signs[key]
    ts_e_dt = detrend_ts(drivers_event[key]) * signs[key]

    r_f, p_f = rp(ts_f_dt, chi_dt)
    r_e, p_e = rp(ts_e_dt, chi_dt)
    print(f"  {key:<33}: r={r_f:+.3f} {sig_str(p_f):5s}    r_ev={r_e:+.3f} {sig_str(p_e):5s}")
    corr_results[key] = (ts_f, ts_e, ts_f_dt, ts_e_dt, r_f, p_f, r_e, p_e, signs[key])


# ─────────────────────────────────────────────────────────────────────────────
# 5. FIGURE
# ─────────────────────────────────────────────────────────────────────────────
print("\nPlotting ...")
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9,
    'axes.labelsize': 9, 'axes.titlesize': 9,
    'xtick.labelsize': 8, 'ytick.labelsize': 8,
})

fig = plt.figure(figsize=(17, 13))
gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.46, wspace=0.36)

CMAP_YR = plt.cm.RdYlBu_r
COLORS   = {'Tair': '#C62828', 'Rainf (−)': '#1565C0',
             'SWdown': '#E65100', 'VPD (ref)': '#6A1B9A'}
LABELS   = {'Tair': 'JA Tair (°C)',    'Rainf (−)': '− JA Rainf (mm/d)',
             'SWdown': 'JA SWdown (W/m²)', 'VPD (ref)': 'JA VPD (hPa)'}

# ── (a) Comparison bar: whole-JA vs event-restricted ────────────────────────
ax_a = fig.add_subplot(gs[0, :2])
keys_order = ['Tair', 'SWdown', 'Rainf (−)', 'VPD (ref)']
x_pos = np.arange(len(keys_order))
bw = 0.35
for xi, key in enumerate(keys_order):
    ts_f, ts_e, ts_f_dt, ts_e_dt, r_f, p_f, r_e, p_e, sgn = corr_results[key]
    col = COLORS[key]
    ax_a.bar(xi - bw/2, r_f, bw, color=col, alpha=0.55, edgecolor=col, linewidth=1.0,
             label='Whole JA' if xi==0 else '')
    ax_a.bar(xi + bw/2, r_e, bw, color=col, alpha=0.95, edgecolor='k', linewidth=0.8,
             label='Event pentads only' if xi==0 else '')
    for val, p, dx in [(r_f, p_f, -bw/2), (r_e, p_e, bw/2)]:
        ss = sig_str(p)
        if ss and ss != 'n.s.':
            ax_a.text(xi + dx, val + (0.015 if val >= 0 else -0.04),
                      ss, ha='center', fontsize=9, fontweight='bold', color=col if dx < 0 else 'k')

ax_a.axhline(0, color='k', lw=0.7)
from scipy.stats import t as tdist
r05 = np.sqrt(tdist.ppf(0.975, NY-2)**2 / (NY-2 + tdist.ppf(0.975, NY-2)**2))
r10 = np.sqrt(tdist.ppf(0.95,  NY-2)**2 / (NY-2 + tdist.ppf(0.95,  NY-2)**2))
ax_a.axhline(r05, color='k', lw=0.9, ls='--', alpha=0.5)
ax_a.axhline(r10, color='gray', lw=0.7, ls=':', alpha=0.5)
ax_a.text(len(keys_order)-0.1, r05+0.015, 'p=0.05', fontsize=7, ha='right')
ax_a.text(len(keys_order)-0.1, r10+0.015, 'p=0.10', fontsize=7, color='gray', ha='right')
ax_a.set_xticks(x_pos)
ax_a.set_xticklabels([LABELS[k].replace('\n',' ') for k in keys_order], fontsize=8.5)
ax_a.set_ylabel('Detrended r  (vs KJ CHI)', fontsize=9)
ax_a.set_ylim(-0.2, 0.95)
ax_a.legend(fontsize=8, loc='upper right')
ax_a.set_title('(a) External atmospheric drivers vs KJ CHI\n'
               '(faded=whole JA, solid=HFD event pentads only | VPD shown as reference)',
               loc='left', fontweight='bold', fontsize=9)


# ── scatter panels for 3 true external drivers ───────────────────────────────
def scatter_panel(ax, ts_dt, chi_dt, yrs, col, xlabel, r, p, panel_ltr, event=True):
    valid = np.isfinite(ts_dt) & np.isfinite(chi_dt)
    sc = ax.scatter(ts_dt[valid], chi_dt[valid], c=yrs[valid],
                    cmap=CMAP_YR, s=35, alpha=0.75, zorder=3)
    plt.colorbar(sc, ax=ax, label='Year', fraction=0.05, pad=0.04)
    for yr in [1994, 2015, 2018, 2022, 2023, 2025]:
        idx = np.where(yrs == yr)[0]
        if idx.size and valid[idx[0]]:
            ax.annotate(str(yr), (ts_dt[idx[0]], chi_dt[idx[0]]),
                        textcoords='offset points', xytext=(3,2),
                        fontsize=7, fontweight='bold')
    if valid.sum() >= 3:
        m, b = np.polyfit(ts_dt[valid], chi_dt[valid], 1)
        xx = np.linspace(ts_dt[valid].min(), ts_dt[valid].max(), 50)
        ax.plot(xx, m*xx+b, '--', color=col, lw=1.8)
    ax.axhline(0, color='k', lw=0.4); ax.axvline(0, color='k', lw=0.4)
    suffix = ' [event]' if event else ' [full JA]'
    ax.set_xlabel(xlabel + suffix, fontsize=8)
    ax.set_ylabel('KJ CHI (detrended)', fontsize=8)
    wt = 'bold' if p < 0.05 else 'normal'
    ax.set_title(f"({panel_ltr}) {xlabel}\nr={r:.3f}{sig_str(p)}",
                 loc='left', fontweight='bold', fontsize=9)


# (b) Tair [event]
ax_b = fig.add_subplot(gs[0, 2])
_, _, _, ts_tair_e_dt, _, _, r_e_t, p_e_t, _ = corr_results['Tair']
scatter_panel(ax_b, ts_tair_e_dt, chi_dt, YEARS,
              COLORS['Tair'], 'Tair (°C, detrended)', r_e_t, p_e_t, 'b')

# (c) SWdown [full JA] — best full-JA external
ax_c = fig.add_subplot(gs[1, 0])
_, _, ts_sw_f_dt, _, r_f_sw, p_f_sw, _, _, _ = corr_results['SWdown']
scatter_panel(ax_c, ts_sw_f_dt, chi_dt, YEARS,
              COLORS['SWdown'], 'SWdown (W/m², detrended)', r_f_sw, p_f_sw, 'c', event=False)

# (d) SWdown [event]
ax_d = fig.add_subplot(gs[1, 1])
_, _, _, ts_sw_e_dt, _, _, r_e_sw, p_e_sw, _ = corr_results['SWdown']
scatter_panel(ax_d, ts_sw_e_dt, chi_dt, YEARS,
              COLORS['SWdown'], 'SWdown (W/m², detrended)', r_e_sw, p_e_sw, 'd', event=True)

# (e) Rainf [event]
ax_e = fig.add_subplot(gs[1, 2])
_, _, _, ts_rain_e_dt, _, _, r_e_r, p_e_r, _ = corr_results['Rainf (−)']
scatter_panel(ax_e, -ts_rain_e_dt, chi_dt, YEARS,
              COLORS['Rainf (−)'], '− Rainf (mm/d, detrended)', r_e_r, p_e_r, 'e', event=True)

# ── (f) Time series: Tair anomaly + CHI ─────────────────────────────────────
ax_f = fig.add_subplot(gs[2, :2])
ax_f2 = ax_f.twinx()
tair_ev_dt = detrend_ts(tair_ev)
valid_t = np.isfinite(tair_ev) & np.isfinite(chi_raw)
ax_f.bar(YEARS[valid_t], tair_ev_dt[valid_t], color=np.where(tair_ev_dt[valid_t]>0,'#C62828','#1565C0'),
         alpha=0.7, width=0.8)
ax_f.axhline(0, color='k', lw=0.6)
ax_f.set_ylabel('Tair anomaly during HFD events (°C, detrended)', fontsize=8, color='#C62828')
ax_f.tick_params(axis='y', labelcolor='#C62828', labelsize=7)
ax_f2.plot(YEARS[valid_t], chi_raw[valid_t], 'ko-', lw=1.5, ms=3.5, alpha=0.8)
ax_f2.set_ylabel('KJ CHI (raw)', fontsize=8)
ax_f2.tick_params(axis='y', labelsize=7)
for yr in [1994, 2018, 2022, 2025]:
    if yr in YEARS[valid_t]:
        idx = np.where(YEARS == yr)[0][0]
        ax_f.annotate(str(yr), (yr, tair_ev_dt[idx]),
                      textcoords='offset points', xytext=(0, 5),
                      fontsize=7, ha='center', color='k')
r_t, p_t = rp(tair_ev_dt, chi_dt)
ax_f.set_title(f"(f) Tair during HFD events vs KJ CHI   r={r_t:.3f}{sig_str(p_t)}\n"
               f"(red bar=warmer than average during event, black line=CHI)",
               loc='left', fontweight='bold', fontsize=9)
ax_f.set_xlim(1981, 2027)

# ── (g) n_event_pentads vs CHI ───────────────────────────────────────────────
ax_g = fig.add_subplot(gs[2, 2])
nev_dt = detrend_ts(n_ev_pent)
valid_n = np.isfinite(nev_dt) & np.isfinite(chi_dt)
sc_g = ax_g.scatter(nev_dt[valid_n], chi_dt[valid_n],
                    c=YEARS[valid_n], cmap=CMAP_YR, s=35, alpha=0.75, zorder=3)
plt.colorbar(sc_g, ax=ax_g, label='Year', fraction=0.05, pad=0.04)
for yr in [1994, 2018, 2022, 2025]:
    idx = np.where(YEARS == yr)[0]
    if idx.size and valid_n[idx[0]]:
        ax_g.annotate(str(yr), (nev_dt[idx[0]], chi_dt[idx[0]]),
                      textcoords='offset points', xytext=(3,2), fontsize=7, fontweight='bold')
if valid_n.sum() >= 3:
    m, b = np.polyfit(nev_dt[valid_n], chi_dt[valid_n], 1)
    xx = np.linspace(nev_dt[valid_n].min(), nev_dt[valid_n].max(), 50)
    ax_g.plot(xx, m*xx+b, '--', color='#2E7D32', lw=1.8)
ax_g.axhline(0, color='k', lw=0.4); ax_g.axvline(0, color='k', lw=0.4)
r_n, p_n = rp(nev_dt, chi_dt)
ax_g.set_xlabel('N HFD event pentads (detrended)', fontsize=8)
ax_g.set_ylabel('KJ CHI (detrended)', fontsize=8)
ax_g.set_title(f"(g) HFD event duration vs CHI\nr={r_n:.3f}{sig_str(p_n)}",
               loc='left', fontweight='bold', fontsize=9)

plt.suptitle(
    "KJ HFD 강도(CHI) 외부 드라이버 분석 — ERA5_INPUT pentad 1982–2025\n"
    "SM/VPD 제외 순수 외부 강제인자: Tair, SWdown, Rainf  |  전체 JA vs HFD 이벤트 한정",
    fontsize=10.5, fontweight='bold', y=1.02)

plt.savefig(OUT_FIG, dpi=200, bbox_inches='tight')
plt.savefig(OUT_PDF, dpi=150, bbox_inches='tight')
plt.close()
print(f"\nSaved: {OUT_FIG}")
print("Done.")
