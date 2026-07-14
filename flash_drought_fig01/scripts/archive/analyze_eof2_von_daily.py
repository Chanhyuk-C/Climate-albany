#!/usr/bin/env python3
"""Daily analysis: EOF2 projection vs VON/SAH/WNPSH northern edge.
Q: Is EOF2 the northward extension itself, or a detached high after retreat?
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import sys, glob, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
                "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap")

import numpy as np, pandas as pd, xarray as xr
from scipy import stats, signal
from scipy.ndimage import gaussian_filter
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from fig_style_refined import apply_style, CMAP_DIV, PROJ, despine
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter

apply_style()
G = 9.80665
Y0, Y1 = 1982, 2023
BASE = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
Z25DIR = "/data1/ERA5/pressure_level/daily_1.0/geopotential"
ZF = BASE + "/004.Teleconnection/data/ERA5-z500_pentad_19802025.nc"
OUT = BASE + "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY"
years = np.arange(Y0, Y1 + 1)
SAH_TH, WNP_TH = 12520, 5880


def roll(da, lat=(60, 15), lon=(90, 160)):
    return (da.assign_coords(longitude=((da.longitude + 180) % 360) - 180)
            .sortby("longitude").sel(longitude=slice(*lon), latitude=slice(*lat))
            .sortby("latitude"))


def north_edge(field, latv, lonv, threshold, west, east):
    """Northern edge of field >= threshold in lon range."""
    lm = (lonv >= west) & (lonv <= east)
    rows = (field[:, lm] >= threshold).any(axis=1)
    idx = np.where(rows)[0]
    return np.nan if len(idx) == 0 else float(latv[idx[-1]])


def von_edge(z2, z5, latv, lonv):
    """Northern edge of vertical overlap (SAH AND WNPSH)."""
    lm = (lonv >= 115) & (lonv <= 145)
    rows = ((z2[:, lm] >= SAH_TH) & (z5[:, lm] >= WNP_TH)).any(axis=1)
    idx = np.where(rows)[0]
    return np.nan if len(idx) == 0 else float(latv[idx[-1]])


# === 1. EOF2 pattern from pentad JA Z500 (same as FigS14) ===
print("1. Computing EOF2 pattern from pentad data...", flush=True)
ds = xr.open_dataset(ZF)
z = (ds.z.sel(time=slice(str(Y0), str(Y1)),
              lat=slice(15, 60), lon=slice(90, 150)) / G).load()
ds.close()
tt = pd.to_datetime(z.time.values)
ja = (tt.month >= 7) & (tt.month <= 8)
ann = z.isel(time=ja).groupby("time.year").mean("time")
x = signal.detrend(ann.values - ann.values.mean(0), axis=0)
nt, ny, nx = x.shape
w = np.sqrt(np.cos(np.deg2rad(ann.lat.values)))[:, None]
flat = x.reshape(nt, -1)
wflat = np.broadcast_to(w, (ny, nx)).ravel()
Cov = (flat * wflat) @ (flat * wflat).T
ev, U = np.linalg.eigh(Cov)
ii = np.argsort(ev)[::-1]
pc = U[:, ii[1]] * np.sqrt(ev[ii[1]])
pc = (pc - pc.mean()) / pc.std(ddof=1)
pat = (pc @ flat / (pc @ pc)).reshape(ny, nx)
la, lo = ann.lat.values, ann.lon.values

# Sign convention: EA box positive
if np.nanmean(pat[np.ix_((la >= 30) & (la <= 42), (lo >= 120) & (lo <= 145))]) < 0:
    pat = -pat
print(f"   EOF2 pattern ready. Domain: {la.min()}-{la.max()}N, {lo.min()}-{lo.max()}E")

# === 2. Daily climatology (trend-corrected) for Z500 and Z200 ===
print("2. Building daily JA climatology...", flush=True)
# For each year, load JA daily Z500/Z200, compute boundaries + EOF2 projection
all_eof2_proj = {}  # {year: [daily projections]}
all_von = {}
all_sah_n = {}
all_wnp_n = {}
all_dates = {}

# Also store daily Z500 anomaly fields for compositing
clim_z500 = {}  # {doy: [values across years]}
clim_z200 = {}

for y in years:
    print(f"   Loading {y}...", end="\r", flush=True)
    d = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")
    # Z500 for EOF2 projection (90-150E, 15-60N)
    z5_eof = roll(d.z.sel(level=500, time=slice(f"{y}-06-15", f"{y}-09-15")) / G,
                  lat=(60, 15), lon=(90, 150)).load()
    # Z500 + Z200 for boundary detection (90-160E, 15-60N)
    z5_bnd = roll(d.z.sel(level=500, time=slice(f"{y}-06-15", f"{y}-09-15")) / G,
                  lat=(60, 15), lon=(90, 160)).load()
    z2_bnd = roll(d.z.sel(level=200, time=slice(f"{y}-06-15", f"{y}-09-15")) / G,
                  lat=(60, 15), lon=(90, 160)).load()
    d.close()

    dates = pd.to_datetime(z5_eof.time.values)
    latv_b = z5_bnd.latitude.values
    lonv_b = z5_bnd.longitude.values

    projs, vons, sahs, wnps = [], [], [], []
    for k in range(len(dates)):
        # EOF2 projection (on the EOF domain: 90-150E, 15-60N)
        field = z5_eof.isel(time=k).values
        # Detrend will be done at the end using climatology
        projs.append(field)

        # Boundaries (on wider domain)
        z5v = z5_bnd.isel(time=k).values
        z2v = z2_bnd.isel(time=k).values
        vons.append(von_edge(z2v, z5v, latv_b, lonv_b))
        sahs.append(north_edge(z2v, latv_b, lonv_b, SAH_TH, 115, 145))
        wnps.append(north_edge(z5v, latv_b, lonv_b, WNP_TH, 110, 160))

    all_eof2_proj[y] = np.array(projs)  # shape (ndays, ny, nx)
    all_von[y] = np.array(vons)
    all_sah_n[y] = np.array(sahs)
    all_wnp_n[y] = np.array(wnps)
    all_dates[y] = dates

print("   Climatology years loaded.          ")

# === 3. Load 2025 daily data ===
print("3. Loading 2025 daily data...", flush=True)
files_2025 = sorted(glob.glob(f"{Z25DIR}/ERA5d_20250*.nc"))
dates_25, z5_eof_25, z5_bnd_25, z2_bnd_25 = [], [], [], []
for f in files_2025:
    d = xr.open_dataset(f)
    date = pd.to_datetime(d.time.values[0])
    if pd.Timestamp("2025-06-15") <= date <= pd.Timestamp("2025-09-15"):
        z5e = roll(d.z.sel(level=500) / G, lat=(60, 15), lon=(90, 150)).load().squeeze()
        z5b = roll(d.z.sel(level=500) / G, lat=(60, 15), lon=(90, 160)).load().squeeze()
        z2b = roll(d.z.sel(level=200) / G, lat=(60, 15), lon=(90, 160)).load().squeeze()
        dates_25.append(date)
        z5_eof_25.append(z5e.values)
        z5_bnd_25.append(z5b.values)
        z2_bnd_25.append(z2b.values)
    d.close()

dates_25 = pd.DatetimeIndex(dates_25)
z5_eof_25 = np.array(z5_eof_25)
z5_bnd_25 = np.array(z5_bnd_25)
z2_bnd_25 = np.array(z2_bnd_25)
latv_b = roll(xr.open_dataset(files_2025[0]).z.sel(level=500) / G,
              lat=(60, 15), lon=(90, 160)).squeeze().latitude.values
lonv_b = roll(xr.open_dataset(files_2025[0]).z.sel(level=500) / G,
              lat=(60, 15), lon=(90, 160)).squeeze().longitude.values

# 2025 boundaries
von_25 = np.array([von_edge(z2_bnd_25[k], z5_bnd_25[k], latv_b, lonv_b)
                    for k in range(len(dates_25))])
sah_25 = np.array([north_edge(z2_bnd_25[k], latv_b, lonv_b, SAH_TH, 115, 145)
                    for k in range(len(dates_25))])
wnp_25 = np.array([north_edge(z5_bnd_25[k], latv_b, lonv_b, WNP_TH, 110, 160)
                    for k in range(len(dates_25))])

# === 4. Compute daily EOF2 projection ===
print("4. Computing daily EOF2 projections...", flush=True)
# Climatological mean Z500 for each DOY (smoothed)
doy_fields = {}  # mmdd -> list of fields
for y in years:
    dates_y = all_dates[y]
    for k, dt in enumerate(dates_y):
        key = dt.strftime("%m-%d")
        if key not in doy_fields:
            doy_fields[key] = []
        doy_fields[key].append(all_eof2_proj[y][k])

doy_clim = {k: np.mean(v, axis=0) for k, v in doy_fields.items()}

# Also compute trend for each DOY
doy_trend = {}
for key in doy_clim:
    vals_by_year = []
    yrs_avail = []
    for y in years:
        dates_y = all_dates[y]
        for k, dt in enumerate(dates_y):
            if dt.strftime("%m-%d") == key:
                vals_by_year.append(all_eof2_proj[y][k])
                yrs_avail.append(y)
                break
    if len(vals_by_year) >= 10:
        vals_arr = np.array(vals_by_year)
        yrs_arr = np.array(yrs_avail, dtype=float)
        ym = yrs_arr.mean()
        y0 = yrs_arr - ym
        slope = np.tensordot(y0, vals_arr - vals_arr.mean(0), axes=(0, 0)) / np.sum(y0**2)
        doy_trend[key] = (vals_arr.mean(0), slope, ym)

# Project daily anomalies onto EOF2
def project_daily(field, doy_key, year_val=None):
    """Project daily Z500 anomaly onto EOF2 pattern."""
    if doy_key in doy_trend:
        clim, slope, ym = doy_trend[doy_key]
        if year_val is not None:
            expected = clim + slope * (year_val - ym)
        else:
            expected = clim
    else:
        expected = doy_clim.get(doy_key, np.zeros_like(field))
    anom = field - expected
    return np.nansum(anom * pat) / np.nansum(pat**2), anom

# Historical daily EOF2 projections
eof2_daily_all = {}
for y in years:
    dates_y = all_dates[y]
    projs = []
    for k, dt in enumerate(dates_y):
        key = dt.strftime("%m-%d")
        proj, _ = project_daily(all_eof2_proj[y][k], key, year_val=y)
        projs.append(proj)
    eof2_daily_all[y] = np.array(projs)

# 2025 daily EOF2 projections
eof2_25 = []
anom_25_fields = []
for k, dt in enumerate(dates_25):
    key = dt.strftime("%m-%d")
    proj, anom = project_daily(z5_eof_25[k], key, year_val=2025)
    eof2_25.append(proj)
    anom_25_fields.append(anom)
eof2_25 = np.array(eof2_25)
anom_25_fields = np.array(anom_25_fields)

# Standardize EOF2 projection using historical distribution
all_projs_flat = np.concatenate([eof2_daily_all[y] for y in years])
eof2_mu, eof2_sd = all_projs_flat.mean(), all_projs_flat.std(ddof=1)
eof2_25_z = (eof2_25 - eof2_mu) / eof2_sd

# Historical boundary climatology by DOY
doy_von = {}; doy_sah = {}; doy_wnp = {}
for y in years:
    dates_y = all_dates[y]
    for k, dt in enumerate(dates_y):
        key = dt.strftime("%m-%d")
        for store, arr in [(doy_von, all_von), (doy_sah, all_sah_n), (doy_wnp, all_wnp_n)]:
            if key not in store:
                store[key] = []
            store[key].append(arr[y][k])
doy_von_mu = {k: np.nanmean(v) for k, v in doy_von.items()}
doy_sah_mu = {k: np.nanmean(v) for k, v in doy_sah.items()}
doy_wnp_mu = {k: np.nanmean(v) for k, v in doy_wnp.items()}

# === 5. Lead-lag cross-correlation (daily EOF2 vs daily VON) ===
print("5. Lead-lag cross-correlation...", flush=True)
max_lag = 30  # days
lags = np.arange(-max_lag, max_lag + 1)
# Use JA only (July-August) for each year
corrs = np.full(len(lags), np.nan)
for li, lag in enumerate(lags):
    pairs_e, pairs_v = [], []
    for y in years:
        dates_y = all_dates[y]
        eof2_y = eof2_daily_all[y]
        von_y = all_von[y]
        # JA indices
        ja_mask = np.array([(dt.month in [7, 8]) for dt in dates_y])
        idx_ja = np.where(ja_mask)[0]
        for i in idx_ja:
            j = i + lag  # EOF2 at day i, VON at day i+lag (positive lag = VON leads)
            if 0 <= j < len(dates_y):
                if np.isfinite(von_y[j]) and np.isfinite(eof2_y[i]):
                    pairs_e.append(eof2_y[i])
                    pairs_v.append(von_y[j])
    if len(pairs_e) > 30:
        corrs[li] = stats.pearsonr(pairs_e, pairs_v)[0]

# === 6. Phase composite: Z500 anomaly before/during/after VON peak ===
print("6. Phase composites around 2025 VON peak...", flush=True)
# Find VON peak period in 2025
von_25_smooth = pd.Series(von_25).interpolate().rolling(5, center=True, min_periods=3).mean().values
peak_idx = np.nanargmax(von_25_smooth)
peak_date = dates_25[peak_idx]
print(f"   VON peak date: {peak_date.strftime('%Y-%m-%d')} ({von_25_smooth[peak_idx]:.1f}N)")

# Composite windows: -10 to -6, -5 to -1, 0 to +4, +5 to +9, +10 to +14
windows = [(-10, -6), (-5, -1), (0, 4), (5, 9), (10, 14)]
window_labels = [f"Day {w[0]} to {w[1]}" for w in windows]
composites = []
for w0, w1 in windows:
    idx_start = peak_idx + w0
    idx_end = peak_idx + w1
    valid_idx = [i for i in range(max(0, idx_start), min(len(dates_25), idx_end + 1))]
    if valid_idx:
        composites.append(np.nanmean(anom_25_fields[valid_idx], axis=0))
    else:
        composites.append(np.full_like(pat, np.nan))

# Also get Z500 absolute fields for contour boundaries in each window
z5_composites = []
z2_composites = []
for w0, w1 in windows:
    idx_start = peak_idx + w0
    idx_end = peak_idx + w1
    valid_idx = [i for i in range(max(0, idx_start), min(len(dates_25), idx_end + 1))]
    if valid_idx:
        z5_composites.append(np.nanmean(z5_bnd_25[valid_idx], axis=0))
        z2_composites.append(np.nanmean(z2_bnd_25[valid_idx], axis=0))
    else:
        z5_composites.append(np.full((len(latv_b), len(lonv_b)), np.nan))
        z2_composites.append(np.full((len(latv_b), len(lonv_b)), np.nan))

# === 7. PLOT ===
print("7. Plotting...", flush=True)
fig = plt.figure(figsize=(17, 14))
gs = fig.add_gridspec(3, 5, left=0.06, right=0.96, top=0.93, bottom=0.05,
                       hspace=0.35, wspace=0.25,
                       height_ratios=[1, 1, 1.2])

# --- Panel (a): 2025 daily time series ---
ax_ts = fig.add_subplot(gs[0, :3])
# Smooth for readability
sm = 5
eof2_sm = pd.Series(eof2_25_z).rolling(sm, center=True, min_periods=3).mean().values
von_sm = pd.Series(von_25).interpolate().rolling(sm, center=True, min_periods=3).mean().values
sah_sm = pd.Series(sah_25).interpolate().rolling(sm, center=True, min_periods=3).mean().values
wnp_sm = pd.Series(wnp_25).interpolate().rolling(sm, center=True, min_periods=3).mean().values

ax_ts.plot(dates_25, eof2_sm, color="#B22222", lw=2.5, label="EOF2 projection (SD)", zorder=5)
ax_ts.axhline(0, color="#999", lw=0.8, ls="--")
ax_ts.set_ylabel("EOF2 projection (SD)", color="#B22222", fontsize=11)
ax_ts.tick_params(axis="y", labelcolor="#B22222")
ax_ts.set_ylim(-3, 3)

ax2 = ax_ts.twinx()
ax2.plot(dates_25, von_sm, color="#333", lw=2.2, label="VON north")
ax2.plot(dates_25, sah_sm, color="#E07A18", lw=1.8, ls="-", label="SAH north", alpha=0.8)
ax2.plot(dates_25, wnp_sm, color="#6A3D9A", lw=1.8, ls="-", label="WNPSH north", alpha=0.8)
ax2.set_ylabel("Northern edge (deg N)", fontsize=11)
ax2.set_ylim(20, 55)

# Event window
ax_ts.axvspan(pd.Timestamp("2025-08-19"), pd.Timestamp("2025-09-08"),
              color="#777", alpha=0.12)
ax_ts.axvline(peak_date, color="#333", lw=1.5, ls=":", alpha=0.7)
ax_ts.text(peak_date + pd.Timedelta(days=1), 2.7,
           f"VON peak\n{peak_date.strftime('%b %d')}", fontsize=8, va="top")

# Combined legend
lines1, labels1 = ax_ts.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax_ts.legend(lines1 + lines2, labels1 + labels2, loc="lower left",
             fontsize=8.5, frameon=True, ncol=2)
ax_ts.set_title("(a) 2025 daily EOF2 projection vs boundary evolution (5-day smoothed)",
                loc="left", fontweight="bold")
ax_ts.xaxis.set_major_locator(mdates.DayLocator(interval=10))
ax_ts.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
despine(ax_ts)

# --- Panel (b): Lead-lag correlation ---
ax_lag = fig.add_subplot(gs[0, 3:])
ax_lag.fill_between(lags, corrs, 0, where=corrs > 0, color="#E9C49A", alpha=0.5)
ax_lag.fill_between(lags, corrs, 0, where=corrs < 0, color="#AFC6DA", alpha=0.5)
ax_lag.plot(lags, corrs, color="#333", lw=2)
ax_lag.axhline(0, color="#999", lw=0.8, ls="--")
ax_lag.axvline(0, color="#999", lw=0.8, ls="--")
# Significance threshold (approximate, N~2600)
n_eff = 200  # conservative effective DOF
sig_r = 1.96 / np.sqrt(n_eff)
ax_lag.axhline(sig_r, color="#B22222", lw=0.8, ls=":")
ax_lag.axhline(-sig_r, color="#B22222", lw=0.8, ls=":")
peak_lag = lags[np.nanargmax(corrs)]
peak_r = np.nanmax(corrs)
ax_lag.annotate(f"peak r={peak_r:.2f}\nat lag {peak_lag:+d}d",
                xy=(peak_lag, peak_r), xytext=(peak_lag + 5, peak_r + 0.05),
                fontsize=9, fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color="#333", lw=1.2))
ax_lag.set_xlabel("Lag (days; + = VON leads EOF2)")
ax_lag.set_ylabel("Correlation")
ax_lag.set_title("(b) Lead-lag: daily EOF2 vs VON (JA, 1982-2023)",
                 loc="left", fontweight="bold")
ax_lag.set_xlim(-max_lag, max_lag)
despine(ax_lag)

# --- Panel (c): EOF2 pattern reference ---
ax_ref = fig.add_subplot(gs[1, 0], projection=PROJ)
ax_ref.set_extent([90, 150, 15, 60], crs=PROJ)
ax_ref.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#F2F1ED")
ax_ref.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="white")
ax_ref.coastlines("50m", lw=0.55)
lev = np.linspace(-20, 20, 21)
cf = ax_ref.contourf(lo, la, pat, levels=lev, cmap=CMAP_DIV, extend="both", transform=PROJ)
ax_ref.set_title("(c) EOF2 pattern\n(reference)", loc="left", fontweight="bold", fontsize=10)
fig.colorbar(cf, ax=ax_ref, orientation="horizontal", pad=0.08, shrink=0.8, aspect=20)

# --- Panel (d): 2025 daily EOF2 vs VON scatter ---
ax_sc = fig.add_subplot(gs[1, 1])
# Color by date
c_vals = mdates.date2num(dates_25)
sc = ax_sc.scatter(von_25, eof2_25_z, c=c_vals, cmap="RdYlBu_r", s=18, alpha=0.7, edgecolors="none")
# Add arrows showing time direction (every 5 days)
for i in range(0, len(dates_25) - 5, 5):
    if np.isfinite(von_25[i]) and np.isfinite(von_25[i + 5]):
        ax_sc.annotate("", xy=(von_25[i + 5], eof2_25_z[i + 5]),
                       xytext=(von_25[i], eof2_25_z[i]),
                       arrowprops=dict(arrowstyle="-|>", color="#555", lw=0.8, alpha=0.5))
r_daily, p_daily = stats.pearsonr(von_25[np.isfinite(von_25)],
                                   eof2_25_z[np.isfinite(von_25)])
ax_sc.text(0.05, 0.95, f"r={r_daily:.2f} (p={p_daily:.3f})", transform=ax_sc.transAxes,
           va="top", fontsize=9, fontweight="bold")
ax_sc.set_xlabel("VON north (deg N)")
ax_sc.set_ylabel("EOF2 projection (SD)")
ax_sc.set_title("(d) Daily VON vs EOF2\n(2025, colored by date)", loc="left",
                fontweight="bold", fontsize=10)
cb = fig.colorbar(sc, ax=ax_sc, orientation="horizontal", pad=0.15, shrink=0.8)
cb.ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
despine(ax_sc)

# --- Panel (e): Scatter with time-lag coloring ---
ax_lag2 = fig.add_subplot(gs[1, 2])
# For each year, compute JA correlation between EOF2(t) and VON(t+lag) for lag=0,5,10
for lag_d, col, ls in [(0, "#333", "-"), (5, "#E07A18", "--"), (10, "#6A3D9A", ":")]:
    r_vals = []
    for y in years:
        dates_y = all_dates[y]
        eof2_y = eof2_daily_all[y]
        von_y = all_von[y]
        ja_mask = np.array([(dt.month in [7, 8]) for dt in dates_y])
        idx_ja = np.where(ja_mask)[0]
        e_list, v_list = [], []
        for i in idx_ja:
            j = i + lag_d
            if 0 <= j < len(dates_y) and np.isfinite(von_y[j]) and np.isfinite(eof2_y[i]):
                e_list.append(eof2_y[i])
                v_list.append(von_y[j])
        if len(e_list) > 20:
            r_vals.append(stats.pearsonr(e_list, v_list)[0])
    if r_vals:
        ax_lag2.hist(r_vals, bins=15, alpha=0.4, color=col, label=f"lag={lag_d}d")
        ax_lag2.axvline(np.mean(r_vals), color=col, ls=ls, lw=2,
                       label=f"mean r={np.mean(r_vals):.2f}")
ax_lag2.set_xlabel("Within-year correlation (EOF2 vs VON)")
ax_lag2.set_ylabel("Count (years)")
ax_lag2.set_title("(e) Year-by-year r(EOF2,VON)\nat different lags",
                  loc="left", fontweight="bold", fontsize=10)
ax_lag2.legend(fontsize=7, frameon=False, ncol=1)
despine(ax_lag2)

# --- Panel (f-g): Phase composite maps (5 windows around VON peak) ---
zlev = np.linspace(-80, 80, 17)
for wi in range(5):
    ax_m = fig.add_subplot(gs[2, wi], projection=PROJ)
    ax_m.set_extent([90, 155, 15, 55], crs=PROJ)
    ax_m.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#F2F1ED")
    ax_m.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="white")
    ax_m.coastlines("50m", lw=0.55)
    ax_m.add_feature(cfeature.BORDERS.with_scale("50m"), lw=0.25, edgecolor="#777")

    cf = ax_m.contourf(lo, la, composites[wi], levels=zlev, cmap=CMAP_DIV,
                       extend="both", transform=PROJ)

    # SAH and WNPSH boundaries
    ax_m.contour(lonv_b, latv_b, gaussian_filter(z5_composites[wi], sigma=1.5),
                 levels=[WNP_TH], colors="#6A3D9A", linewidths=2, transform=PROJ)
    ax_m.contour(lonv_b, latv_b, gaussian_filter(z2_composites[wi], sigma=2),
                 levels=[SAH_TH], colors="#E07A18", linewidths=2, transform=PROJ)

    # Overlap hatching
    ov = (z2_composites[wi] >= SAH_TH) & (z5_composites[wi] >= WNP_TH)
    ax_m.contourf(lonv_b, latv_b, ov.astype(float), levels=[0.5, 1.5],
                  colors="none", hatches=["////"], transform=PROJ)

    w0, w1 = windows[wi]
    d0 = (peak_date + pd.Timedelta(days=w0)).strftime("%m/%d")
    d1 = (peak_date + pd.Timedelta(days=w1)).strftime("%m/%d")

    # EOF2 projection for this window
    idx_start = peak_idx + w0
    idx_end = peak_idx + w1
    valid_idx = [i for i in range(max(0, idx_start), min(len(dates_25), idx_end + 1))]
    eof2_win = np.mean(eof2_25_z[valid_idx]) if valid_idx else np.nan

    ax_m.set_title(f"Day {w0:+d}~{w1:+d}\n{d0}-{d1} | EOF2={eof2_win:+.1f}SD",
                   loc="left", fontweight="bold", fontsize=9)
    ax_m.set_xticks([100, 120, 140], crs=PROJ)
    ax_m.set_yticks([20, 30, 40, 50], crs=PROJ)
    ax_m.xaxis.set_major_formatter(LongitudeFormatter())
    ax_m.yaxis.set_major_formatter(LatitudeFormatter())

    if wi == 4:
        fig.colorbar(cf, ax=ax_m, orientation="vertical", pad=0.02, shrink=0.7, aspect=20,
                     label="Z500 anomaly (m)")

fig.suptitle("EOF2 vs VON daily mechanism: does EOF2 = northward extension or detached high?",
             fontsize=15, fontweight="bold")

for ext in ["png", "pdf"]:
    fig.savefig(f"{OUT}/analysis_EOF2_VON_daily_mechanism.{ext}",
                dpi=350, bbox_inches="tight", pad_inches=0.04, facecolor="white")
print(f"\nSaved to {OUT}/analysis_EOF2_VON_daily_mechanism.{{png,pdf}}")
print(f"VON peak: {peak_date.strftime('%Y-%m-%d')}")
print(f"Lead-lag peak: lag={peak_lag}d, r={peak_r:.3f}")
