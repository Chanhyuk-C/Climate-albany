import os
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'

"""
Comprehensive precursor sweep: spring remote forcing → JA CHI intensity

Predictors (all detrended before correlation):
  SIC domains   : Barents-Kara, Laptev, E.Sib-Chukchi, Pan-Arctic
  Snow domains  : W.Siberia, E.Siberia, TP-East, TP-West, Full-Siberia
  Green-up proxy: GIMMS LAI spring ramp (Mar - Jan)  [1982-2020]
  All × seasons : DJF, FM, MAM

Response: JA CHI by region (Mongolia, S.China, Korea-Japan)

Output:
  Fig_CHI_precursor_sweep.png / .pdf   ← heatmap + top-5 time series
"""

import numpy as np
import pandas as pd
import netCDF4 as nc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pathlib import Path
from scipy import stats
from scipy.stats import theilslopes
import warnings
warnings.filterwarnings('ignore')


def nc_to_np(var):
    arr = var[:]
    if hasattr(arr, 'filled'):
        arr = arr.filled(np.nan)
    return np.asarray(arr, dtype=np.float32)


# ── paths ────────────────────────────────────────────────────────────────────
BASE = Path("/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought")
QUAL = BASE / "004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY"

SIC_DIR   = Path("/data1/ERA5/single_level/monthly_1.0/sea_ice_cover")
SNOW_DIR  = Path("/data1/ERA5/single_level/monthly_1.0/snow_depth")
GIMMS_FILE= Path("/data1/backup/ChanhyukChoi/000.SPS_home/JULES/06.flash_drought_by_Yuan_2023/"
                 "02.GLEAM_4.1_FD/new_calibrate/GIMMS_LAI4g_V1.2_19822020.nc")
CHI_CSV   = QUAL / "chi_unprecedented_events.csv"
OUT_FIG   = QUAL / "Fig_CHI_precursor_sweep.png"
OUT_PDF   = QUAL / "Fig_CHI_precursor_sweep.pdf"

YEARS    = np.arange(1982, 2026)  # SIC/snow 분석
YEARS_G  = np.arange(1982, 2021)  # GIMMS 1982-2020
NY       = len(YEARS)
NY_G     = len(YEARS_G)

# ── predictor domain definitions ─────────────────────────────────────────────
# (name, lat_s, lat_n, lon_w, lon_e, variable, description)
PRED_DOMAINS = [
    # Arctic SIC  (lon in 0-360)
    ("BK-SIC",   65, 80,  30,  90, "SIC",  "Barents-Kara SIC"),
    ("LA-SIC",   65, 80,  95, 145, "SIC",  "Laptev SIC"),
    ("ESC-SIC",  65, 80, 155, 215, "SIC",  "E.Sib-Chukchi SIC"),
    ("ARC-SIC",  60, 90,   0, 360, "SIC",  "Pan-Arctic SIC"),
    # Siberian snow (ERA5 single_level snow depth)
    ("WS-SNW",   50, 70,  60, 100, "SNOW", "W.Siberia Snow"),
    ("ES-SNW",   50, 70, 100, 140, "SNOW", "E.Siberia Snow"),
    ("SIB-SNW",  50, 70,  60, 140, "SNOW", "Full Siberia Snow"),
    # Tibetan Plateau snow
    ("TPE-SNW",  27, 37,  90, 105, "SNOW", "TP-East Snow"),
    ("TPW-SNW",  27, 37,  70,  90, "SNOW", "TP-West Snow"),
    # Growing season (GIMMS LAI; YEARS_G only)
    ("EA-SOS",   15, 65,  65, 150, "SOS",  "EA Spring Green-up\n(GIMMS Mar-Jan LAI)"),
    ("MG-SOS",   40, 55,  90, 120, "SOS",  "Mongolia Green-up\n(GIMMS)"),
    ("KJ-SOS",   30, 45, 125, 145, "SOS",  "Korea-Japan Green-up\n(GIMMS)"),
]

SEASONS = {
    "DJF": [12, 1, 2],
    "FM":  [2, 3],
    "MAM": [3, 4, 5],
}

CHI_REGIONS = {
    "Mongolia":    "Mongolia_CHI",
    "S.China":     "S. China_CHI",
    "Korea-Japan": "Korea-Japan_CHI",
}

# ── helpers ──────────────────────────────────────────────────────────────────
def area_mean_1deg(arr3d, lats, lons, lat_s, lat_n, lon_w, lon_e):
    """Cosine-lat weighted area mean of (ny, nlat, nlon) array."""
    # Handle lon wrap (e.g., ESC: 155-215°E includes dateline)
    if lon_e > 360:
        lon_e = 360
    if lon_w < 0:
        lon_w = 0
    iy = np.where((lats >= lat_s) & (lats <= lat_n))[0]
    # lon: handle 0-360 domain
    lons_360 = lons % 360
    if lon_w <= lon_e:
        ix = np.where((lons_360 >= lon_w) & (lons_360 <= lon_e))[0]
    else:   # crosses dateline
        ix = np.where((lons_360 >= lon_w) | (lons_360 <= lon_e))[0]
    if len(iy) == 0 or len(ix) == 0:
        return np.full(arr3d.shape[0], np.nan)
    sub = arr3d[:, iy[:, None], ix[None, :]]
    w   = np.cos(np.deg2rad(lats[iy]))[:, None]
    w   = np.where(np.isfinite(sub), w, np.nan)
    with np.errstate(invalid='ignore'):
        return np.nansum(sub * w, axis=(1, 2)) / np.nansum(w, axis=(1, 2))


def detrend(x, years):
    x = np.asarray(x, dtype=float)
    valid = np.isfinite(x)
    if valid.sum() < 3:
        return x.copy()
    trend = np.polyval(np.polyfit(years[valid], x[valid], 1), years)
    out = x.copy()
    out[valid] = x[valid] - trend[valid]
    return out


def pearson_rp(x, y):
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 8:
        return np.nan, np.nan
    return stats.pearsonr(x[valid], y[valid])


# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD CHI
# ─────────────────────────────────────────────────────────────────────────────
df_chi = pd.read_csv(CHI_CSV)
chi_ts = {}
for rname, col in CHI_REGIONS.items():
    if col in df_chi.columns:
        chi_ts[rname] = df_chi.set_index('year')[col].reindex(YEARS).values.astype(float)
    else:
        chi_ts[rname] = np.full(NY, np.nan)
        print(f"  WARNING: CHI column '{col}' not found")

# Detrended CHI (for SIC/SNOW period 1982-2025)
chi_dt = {r: detrend(ts, YEARS) for r, ts in chi_ts.items()}

# Also for GIMMS period (1982-2020), index 0:39
chi_ts_G  = {r: ts[:NY_G] for r, ts in chi_ts.items()}
chi_dt_G  = {r: detrend(ts, YEARS_G) for r, ts in chi_ts_G.items()}

# ─────────────────────────────────────────────────────────────────────────────
# 2. LOAD SIC (1°, ERA5 single level)
# ─────────────────────────────────────────────────────────────────────────────
print("[1/3] Loading ERA5 SIC + Snow ...")

# Read grid
with nc.Dataset(SIC_DIR / "ERA5m_198203.nc") as d:
    lats_sl = np.asarray(d.variables['latitude'][:])   # 90→-90
    lons_sl = np.asarray(d.variables['longitude'][:])  # 0→359

FILL_SIC = -999000000.0

def load_annual_season_1deg(directory, varname, years, seasons_dict,
                             lats, lons, domains, fill=None):
    """
    Returns dict: {(domain_name, season_name): np.array(NY,)}
    For DJF: December of year-1 + Jan,Feb of year.
    """
    months_needed = set()
    for mo_list in seasons_dict.values():
        months_needed.update(mo_list)
    # Need dec of prev year for DJF
    if 12 in months_needed:
        months_needed.add(12)

    # Load all needed monthly data into memory per year
    # For efficiency: load each file once
    print(f"  Loading files from {directory.name} ...")

    # Store monthly 2D arrays: {(yr,mo): arr}
    monthly = {}
    all_yrs_needed = list(years) + [years[0] - 1]  # prev year for DJF Dec
    for yr in sorted(all_yrs_needed):
        for mo in range(1, 13):
            fname = directory / f"ERA5m_{yr:04d}{mo:02d}.nc"
            if not fname.exists():
                continue
            with nc.Dataset(fname) as d:
                arr = nc_to_np(d.variables[varname])[0]
            if fill is not None:
                arr = np.where(arr == fill, np.nan, arr)
            arr = np.where((arr < 0) | (arr > 1e6), np.nan, arr)
            monthly[(yr, mo)] = arr

    # Build annual seasonal means per domain
    results = {(dn, sn): np.full(len(years), np.nan) for dn, *_ in domains
               for sn in seasons_dict}
    for ki, yr in enumerate(years):
        for sname, mo_list in seasons_dict.items():
            # DJF: Dec of prev year + Jan,Feb of current
            season_arrs = []
            for mo in mo_list:
                ref_yr = yr - 1 if mo == 12 else yr
                key = (ref_yr, mo)
                if key in monthly:
                    season_arrs.append(monthly[key])
            if not season_arrs:
                continue
            mean_arr = np.nanmean(season_arrs, axis=0)   # (nlat, nlon)

            for dom_tuple in domains:
                dn, lat_s, lat_n, lon_w, lon_e, vtype, _ = dom_tuple
                if vtype not in ("SIC", "SNOW"):
                    continue
                if vtype == "SIC" and varname != "siconc":
                    continue
                if vtype == "SNOW" and varname != "sd":
                    continue
                val = area_mean_1deg(mean_arr[np.newaxis], lats, lons,
                                     lat_s, lat_n, lon_w, lon_e)[0]
                results[(dn, sname)][ki] = val
    return results

sic_domains  = [d for d in PRED_DOMAINS if d[5] == "SIC"]
snow_domains = [d for d in PRED_DOMAINS if d[5] == "SNOW"]

sic_results  = load_annual_season_1deg(SIC_DIR, "siconc",
                                        YEARS, SEASONS, lats_sl, lons_sl,
                                        sic_domains, fill=FILL_SIC)
snow_results = load_annual_season_1deg(SNOW_DIR, "sd",
                                        YEARS, SEASONS, lats_sl, lons_sl,
                                        snow_domains, fill=None)

# ─────────────────────────────────────────────────────────────────────────────
# 3. LOAD GIMMS (green-up proxy: Mar LAI - Jan LAI)
# ─────────────────────────────────────────────────────────────────────────────
print("[2/3] Loading GIMMS LAI (spring ramp proxy) ...")

with nc.Dataset(GIMMS_FILE) as d:
    lats_g = np.asarray(d.variables['lat'][:])
    lons_g = np.asarray(d.variables['lon'][:])
    times_g_raw = nc.num2date(d.variables['time'][:], d.variables['time'].units)
    times_g = pd.DatetimeIndex([pd.Timestamp(t.year, t.month, t.day)
                                 for t in times_g_raw])
    lai_g = nc_to_np(d.variables['LAI'])
    lai_g = np.where((lai_g >= 0) & (lai_g <= 10), lai_g, np.nan)

sos_domains = [d for d in PRED_DOMAINS if d[5] == "SOS"]
sos_results = {}
for dom_tuple in sos_domains:
    dn, lat_s, lat_n, lon_w, lon_e, _, _ = dom_tuple
    # Mar LAI - Jan LAI per year (spring ramp rate = proxy for SOS)
    ramp = np.full(NY_G, np.nan)
    for ki, yr in enumerate(YEARS_G):
        idx_jan = np.where((times_g.year == yr) & (times_g.month == 1))[0]
        idx_mar = np.where((times_g.year == yr) & (times_g.month == 3))[0]
        if not idx_jan.size or not idx_mar.size:
            continue
        jan_arr = lai_g[idx_jan[0]]
        mar_arr = lai_g[idx_mar[0]]
        diff    = mar_arr - jan_arr
        ramp[ki] = float(area_mean_1deg(diff[np.newaxis], lats_g, lons_g,
                                         lat_s, lat_n, lon_w, lon_e)[0])
    sos_results[(dn, "ramp")] = ramp

# ─────────────────────────────────────────────────────────────────────────────
# 4. CORRELATIONS
# ─────────────────────────────────────────────────────────────────────────────
print("[3/3] Computing detrended correlations ...")

# Build a full results table
# rows: predictor (domain × season), cols: CHI region
records = []
for dom_tuple in PRED_DOMAINS:
    dn, *_, vtype, desc = dom_tuple
    if vtype in ("SIC", "SNOW"):
        for sname in SEASONS:
            key = (dn, sname)
            ts_raw = (sic_results if vtype == "SIC" else snow_results).get(key)
            if ts_raw is None:
                continue
            ts_dt = detrend(ts_raw, YEARS)
            row = {"predictor": f"{dn}\n{sname}", "pred_short": f"{dn}|{sname}",
                   "domain": dn, "season": sname, "desc": desc, "vtype": vtype}
            for rname in CHI_REGIONS:
                r, p = pearson_rp(ts_dt, chi_dt[rname])
                row[f"r_{rname}"]   = r
                row[f"p_{rname}"]   = p
            records.append(row)
            # print noteworthy
            for rname in CHI_REGIONS:
                p = row[f"p_{rname}"]; r = row[f"r_{rname}"]
                if np.isfinite(p) and p < 0.10:
                    sig = '***' if p<.001 else '**' if p<.01 else '*' if p<.05 else '†'
                    print(f"  *** {dn} {sname} → {rname}: r={r:.2f} {sig} (p={p:.3f})")
    elif vtype == "SOS":
        ts_raw = sos_results.get((dn, "ramp"))
        if ts_raw is None:
            continue
        ts_dt = detrend(ts_raw, YEARS_G)
        row = {"predictor": f"{dn}\nMAR-JAN", "pred_short": f"{dn}|MAR-JAN",
               "domain": dn, "season": "MAR-JAN", "desc": desc, "vtype": vtype}
        for rname in CHI_REGIONS:
            r, p = pearson_rp(ts_dt, chi_dt_G[rname])
            row[f"r_{rname}"] = r
            row[f"p_{rname}"] = p
        records.append(row)
        for rname in CHI_REGIONS:
            p = row[f"p_{rname}"]; r = row[f"r_{rname}"]
            if np.isfinite(p) and p < 0.10:
                sig = '***' if p<.001 else '**' if p<.01 else '*' if p<.05 else '†'
                print(f"  *** {dn} MAR-JAN → {rname}: r={r:.2f} {sig} (p={p:.3f})")

df = pd.DataFrame(records)

# ─────────────────────────────────────────────────────────────────────────────
# 5. FIGURE
# ─────────────────────────────────────────────────────────────────────────────
print("\nPlotting ...")

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9,
    'axes.labelsize': 9, 'axes.titlesize': 9,
    'xtick.labelsize': 8, 'ytick.labelsize': 7.5,
    'legend.fontsize': 7.5,
})

rnames  = list(CHI_REGIONS.keys())
fig     = plt.figure(figsize=(16, 13))

# ── Row 1-2: Heatmaps (one per CHI region) ──────────────────────────────────
for ki, rname in enumerate(rnames):
    ax = fig.add_subplot(3, 3, ki + 1)

    # Group by domain (rows) and season (cols)
    dom_order = [d[0] for d in PRED_DOMAINS]
    # unique domain × season combinations as rows
    r_vals = df[f"r_{rname}"].values
    p_vals = df[f"p_{rname}"].values
    labels = df["pred_short"].values

    # Build matrix: domains × seasons
    unique_doms  = list(dict.fromkeys(df["domain"].values))
    unique_seas  = list(dict.fromkeys(df["season"].values))
    mat_r = np.full((len(unique_doms), len(unique_seas)), np.nan)
    mat_p = np.full((len(unique_doms), len(unique_seas)), np.nan)

    for _, row in df.iterrows():
        di = unique_doms.index(row["domain"])
        si = unique_seas.index(row["season"])
        mat_r[di, si] = row[f"r_{rname}"]
        mat_p[di, si] = row[f"p_{rname}"]

    norm = mcolors.TwoSlopeNorm(vmin=-0.55, vcenter=0, vmax=0.55)
    im   = ax.imshow(mat_r, cmap='RdBu_r', norm=norm, aspect='auto')

    # Annotate cells
    for di in range(len(unique_doms)):
        for si in range(len(unique_seas)):
            r  = mat_r[di, si]
            p  = mat_p[di, si]
            if np.isnan(r):
                continue
            sig = '***' if p<.001 else '**' if p<.01 else '*' if p<.05 else ('†' if p<.10 else '')
            txt = f"{r:.2f}{sig}"
            color = 'white' if abs(r) > 0.35 else 'black'
            weight = 'bold' if p < 0.05 else 'normal'
            ax.text(si, di, txt, ha='center', va='center',
                    fontsize=7.5, color=color, fontweight=weight)

    ax.set_xticks(range(len(unique_seas)))
    ax.set_xticklabels(unique_seas, fontsize=8)
    ax.set_yticks(range(len(unique_doms)))

    # Y-axis labels: use short desc
    dom_descs = {d[0]: d[6].split('\n')[0] for d in PRED_DOMAINS}
    ylabels   = [dom_descs.get(d, d) for d in unique_doms]
    ax.set_yticklabels(ylabels, fontsize=7.5)

    # Horizontal dividers between variable types
    sic_count  = sum(1 for d in PRED_DOMAINS if d[5] == "SIC")
    snow_count = sum(1 for d in PRED_DOMAINS if d[5] == "SNOW")
    ax.axhline(sic_count - 0.5,              color='k', lw=1.2)
    ax.axhline(sic_count + snow_count - 0.5, color='k', lw=1.2)

    # Type labels on left
    ax.text(-0.32, (sic_count - 1) / 2,         "SIC",   ha='right', va='center',
            transform=ax.transAxes, fontsize=8, rotation=90, fontweight='bold', color='#1565C0')
    ax.text(-0.32, sic_count + (snow_count - 1) / 2, "Snow", ha='right', va='center',
            transform=ax.transAxes, fontsize=8, rotation=90, fontweight='bold', color='#6A1B9A')

    cb = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.03)
    cb.set_label('Pearson r (detrended)', fontsize=7.5)
    cb.ax.tick_params(labelsize=7)
    ltr = chr(97 + ki)
    ax.set_title(f"({ltr}) {rname} CHI", loc='left', fontweight='bold', fontsize=9)

# ── Row 3: Top significant pairs time series ─────────────────────────────────
# Find the top-3 most significant (lowest p) across all predictors × regions
sig_rows = []
for _, row in df.iterrows():
    for rname in rnames:
        p = row[f"p_{rname}"]
        r = row[f"r_{rname}"]
        if np.isfinite(p):
            sig_rows.append((p, abs(r), row["pred_short"], rname, row))
sig_rows.sort(key=lambda x: x[0])
top_pairs = []
seen_chi = set()
for p, absr, ps, rname, row in sig_rows:
    key = (ps, rname)
    if key not in seen_chi:
        top_pairs.append((p, ps, rname, row))
        seen_chi.add(key)
    if len(top_pairs) == 3:
        break

REG_COLORS = {"Mongolia": "#d62728", "S.China": "#ff7f0e", "Korea-Japan": "#1f77b4"}

for plot_idx, (p_val, pred_short, rname, row) in enumerate(top_pairs):
    ax = fig.add_subplot(3, 3, 7 + plot_idx)
    col = REG_COLORS[rname]

    dn, sname = pred_short.split("|")
    vtype = row["vtype"]
    if vtype == "SIC":
        ts_raw = sic_results.get((dn, sname), np.full(NY, np.nan))
        ts_dt  = detrend(ts_raw, YEARS)
        chi_dt_use = chi_dt[rname]
        yrs_use    = YEARS
    elif vtype == "SNOW":
        ts_raw = snow_results.get((dn, sname), np.full(NY, np.nan))
        ts_dt  = detrend(ts_raw, YEARS)
        chi_dt_use = chi_dt[rname]
        yrs_use    = YEARS
    else:   # SOS
        ts_raw = sos_results.get((dn, "ramp"), np.full(NY_G, np.nan))
        ts_dt  = detrend(ts_raw, YEARS_G)
        chi_dt_use = chi_dt_G[rname]
        yrs_use    = YEARS_G

    valid = np.isfinite(ts_dt) & np.isfinite(chi_dt_use)
    r_val = row[f"r_{rname}"]
    sig_s = '***' if p_val<.001 else '**' if p_val<.01 else '*' if p_val<.05 else '†'

    ax2 = ax.twinx()
    ax2.fill_between(yrs_use[valid], chi_dt_use[valid], alpha=0.12, color='gray')
    ax2.plot(yrs_use[valid], chi_dt_use[valid], color='gray', lw=1.0, alpha=0.5)
    ax2.set_ylabel('CHI (σ, detrended)', fontsize=7.5, color='gray')
    ax2.tick_params(axis='y', labelcolor='gray', labelsize=7)

    ax.plot(yrs_use[valid], ts_dt[valid], color=col, lw=1.5)
    ax.set_ylabel(f"{dn} {sname}\n(detrended)", fontsize=7.5, color=col)
    ax.tick_params(axis='y', labelcolor=col, labelsize=7)
    ax.set_xlabel('Year', fontsize=8)
    ax.set_xlim(yrs_use[valid].min() - 1, yrs_use[valid].max() + 1)
    ax.axhline(0, color='k', lw=0.4, ls='--')

    ltr = chr(100 + plot_idx)
    desc = row["desc"].replace('\n', ', ')
    ax.set_title(f"({ltr}) {desc}\n→ {rname} CHI: r={r_val:.2f} {sig_s}",
                 loc='left', fontweight='bold', fontsize=8.5)
    ax.text(0.02, 0.97, f"p={p_val:.3f}", transform=ax.transAxes,
            fontsize=7.5, va='top', ha='left',
            bbox=dict(facecolor='white', alpha=0.85, edgecolor='#ccc', pad=2))

if len(top_pairs) < 3:
    for i in range(len(top_pairs), 3):
        ax = fig.add_subplot(3, 3, 7 + i)
        ax.text(0.5, 0.5, 'No significant\npredictors found',
                ha='center', va='center', transform=ax.transAxes,
                fontsize=10, color='gray')
        ax.set_axis_off()

plt.suptitle(
    "Comprehensive Precursor Sweep: Remote Spring Forcing → EA JA CHI Intensity\n"
    "Arctic SIC, Siberian/TP Snow, Spring Green-up (GIMMS) | Detrended Pearson r",
    fontsize=10, fontweight='bold', y=1.01)
plt.tight_layout(rect=[0, 0, 1, 1])
plt.savefig(OUT_FIG, dpi=200, bbox_inches='tight')
plt.savefig(OUT_PDF, dpi=150, bbox_inches='tight')
plt.close()
print(f"Saved: {OUT_FIG}")

# ── Save full correlation table ───────────────────────────────────────────────
df_out = df[["pred_short", "vtype", "desc"] +
            [f"r_{r}" for r in rnames] + [f"p_{r}" for r in rnames]].copy()
df_out.to_csv(QUAL / "chi_precursor_sweep_results.csv", index=False, float_format="%.4f")
print(f"Saved: {QUAL / 'chi_precursor_sweep_results.csv'}")
print("Done.")
