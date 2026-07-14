#!/usr/bin/env python3
"""Verify causal pathway: TP warming → SAH expansion → Jet northward → WNPSH northward → VON → HFD
Step-by-step correlation chain + partial correlations to confirm each link.
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
                "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap")

import numpy as np, pandas as pd, xarray as xr
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from fig_style_refined import apply_style, despine

apply_style()
plt.rcParams.update({"font.size": 13, "axes.titlesize": 14})
G = 9.80665; Y0 = 1982; Y1 = 2024
DAILY = "/data1/ERA5/pressure_level/daily_1.0/000.priors"
SST_DIR = "/data1/ERA5/single_level/monthly_1.0/sea_surface_temperature"
SM_FILE = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought/003.Heatwave_Prcp/000.data/00.KMA_base/JULES/JULES_ERA5_VARS_pentad_19802025.nc"
BASE = "/data1/backup/ChanhyukChoi/001.SPS_personal/03.Analysis/Flash_drought"
OUT = BASE + "/004.Teleconnection/figure01/EastAsia/true_vertical_overlap/FINAL_QUALITY"
years = np.arange(Y0, Y1 + 1)
SAH_TH, WNP_TH = 12520, 5880


def roll(da):
    return da.assign_coords(longitude=((da.longitude + 180) % 360) - 180).sortby("longitude")

def detrend_ts(yr, v):
    m = np.isfinite(v)
    if m.sum() < 3: return v
    sl, ic, *_ = stats.linregress(yr[m], v[m])
    return v - (sl * yr + ic)

def north_edge(field, latv, lonv, th, w, e):
    lm = (lonv >= w) & (lonv <= e)
    rows = (field[:, lm] >= th).any(axis=1)
    idx = np.where(rows)[0]
    if len(idx) == 0: return np.nan
    return float(latv[idx[0]] if latv[0] > latv[-1] else latv[idx[-1]])

def partial_r(x, y, z):
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    rx = x[m] - np.polyval(np.polyfit(z[m], x[m], 1), z[m])
    ry = y[m] - np.polyval(np.polyfit(z[m], y[m], 1), z[m])
    return stats.pearsonr(rx, ry)


# ============================================================
# 1. Compute all chain variables
# ============================================================
print("1. Computing chain variables...", flush=True)

# Storage
tp_t2m = []        # TP surface temperature (proxy for TP heating)
sah_area = []       # SAH area (Z200>=12520)
sah_east = []       # SAH east boundary
sah_north = []      # SAH north boundary in 115-145E
eaj_lat = []        # EAJ latitude
wpj_lat = []        # WPJ latitude
wpj_str = []        # WPJ strength
wnpsh_n_850 = []    # WNPSH north (Z850)
von_ann = []        # VON
nwp_sst = []        # NWP SST

for y in years:
    print(f"   {y}...", end="\r", flush=True)
    d = xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc")

    # Z200 for SAH
    z200 = roll(d.z.sel(level=200, latitude=slice(60, 5),
                        time=slice(f"{y}-07-01", f"{y}-08-31")).load()).mean("time") / G
    # Z850 for WNPSH
    z850 = roll(d.z.sel(level=850, latitude=slice(60, 5),
                        time=slice(f"{y}-07-01", f"{y}-08-31")).load()).mean("time") / G
    # U200 for jet
    u200 = roll(d.u.sel(level=200, latitude=slice(60, 5),
                        time=slice(f"{y}-07-01", f"{y}-08-31")).load()).mean("time")
    # T500 for TP heating proxy (500hPa temperature over Tibet)
    t500 = roll(d.t.sel(level=500, latitude=slice(60, 5),
                        time=slice(f"{y}-07-01", f"{y}-08-31")).load()).mean("time")
    # Z500 for VON
    z500 = roll(d.z.sel(level=500, latitude=slice(60, 5),
                        time=slice(f"{y}-07-01", f"{y}-08-31")).load()).mean("time") / G
    d.close()

    lats = z200.latitude.values; lons = z200.longitude.values
    u_lats = u200.latitude.values; u_lons = u200.longitude.values

    # TP temperature (70-105E, 27-40N at 500hPa)
    lat_tp = (t500.latitude.values >= 27) & (t500.latitude.values <= 40)
    lon_tp = (t500.longitude.values >= 70) & (t500.longitude.values <= 105)
    tp_t2m.append(float(np.nanmean(t500.values[np.ix_(lat_tp, lon_tp)])))

    # SAH area (Z200>=12520 in 60-140E, 15-45N)
    lat_s = (lats >= 15) & (lats <= 45); lon_s = (lons >= 60) & (lons <= 140)
    sah_mask = z200.values[np.ix_(lat_s, lon_s)] >= SAH_TH
    wt = np.cos(np.deg2rad(lats[lat_s]))[:, None]
    sah_area.append(float(np.sum(sah_mask * wt) / np.sum(wt * np.ones_like(sah_mask)) * 100))

    # SAH east boundary (30-40N)
    lat_e = (lats >= 30) & (lats <= 40) if lats[0] < lats[-1] else (lats <= 40) & (lats >= 30)
    z2_sub = z200.values[lat_e, :]
    east_pts = []
    for row in z2_sub:
        idx = np.where(row >= SAH_TH)[0]
        if len(idx) > 0:
            east_pts.append(float(lons[idx[-1]]))
    sah_east.append(np.mean(east_pts) if east_pts else np.nan)

    # SAH north (115-145E)
    sah_north.append(north_edge(z200.values, lats, lons, SAH_TH, 115, 145))

    # EAJ/WPJ
    for lr, ll in [((80, 130), eaj_lat), ((130, 170), wpj_lat)]:
        lj = (u_lons >= lr[0]) & (u_lons <= lr[1])
        la = (u_lats >= 25) & (u_lats <= 55)
        us = u200.values[np.ix_(la, lj)].mean(axis=1)
        ll.append(float(u_lats[la][np.argmax(us)]))

    # WPJ strength
    lj = (u_lons >= 130) & (u_lons <= 170); la = (u_lats >= 25) & (u_lats <= 55)
    u_f = u200.values[np.ix_(la, lj)].astype(np.float64)
    wpj_str.append(float(np.nanmean(u_f)) if not np.isnan(u_f).all() else np.nan)

    # WNPSH north Z850
    wnpsh_n_850.append(north_edge(z850.values, lats, lons, 1510, 115, 145))

    # VON (pentad)
    data_z = roll(xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc").z.sel(
        level=[200, 500], latitude=slice(60, 5),
        time=slice(f"{y}-07-01", f"{y}-08-31")).load()) / G
    xr.open_dataset(f"{DAILY}/ERA5davg_{y}.nc").close()
    yr_von = []
    ps = pd.Timestamp(f"{y}-07-01")
    while ps <= pd.Timestamp(f"{y}-08-26"):
        pe = ps + pd.Timedelta(days=4)
        td = pd.to_datetime(data_z.time.values); m = (td >= ps) & (td <= pe)
        if m.sum() == 0: ps += pd.Timedelta(days=5); continue
        p = data_z.isel(time=m).mean("time")
        z2v = p.sel(level=200).values; z5v = p.sel(level=500).values
        ov = (z2v >= SAH_TH) & (z5v >= WNP_TH)
        ln = (lons >= 115) & (lons <= 145); ov_n = ov[:, ln]
        if ov_n.any():
            rows = ov_n.any(axis=1); idx = np.where(rows)[0]
            yr_von.append(float(lats[idx[0]] if lats[0] > lats[-1] else lats[idx[-1]]))
        else: yr_von.append(np.nan)
        ps += pd.Timedelta(days=5)
    von_ann.append(np.nanmean(yr_von))

    # NWP SST
    sst_files = [f"{SST_DIR}/ERA5m_{y}{mo:02d}.nc" for mo in [7, 8]]
    sl = [roll(xr.open_dataset(f).sst.squeeze().load()) for f in sst_files if os.path.exists(f)]
    if sl:
        sja = xr.concat(sl, dim="time").mean("time")
        slat = sja.latitude.values; slon = sja.longitude.values
        lms = (slat >= 25) & (slat <= 40); lmo = (slon >= 120) & (slon <= 160)
        nwp_sst.append(float(np.nanmean(sja.values[np.ix_(lms, lmo)])))
    else: nwp_sst.append(np.nan)

print("   Done.                    ")

# HFD proxy: Korea SM during JA
print("   Loading Korea SM...", flush=True)
ds = xr.open_dataset(SM_FILE)
sm = (ds.smcl1 + ds.smcl2 + ds.smcl3).sel(lat=slice(33, 38), lon=slice(125, 130)).mean(dim=["lat", "lon"]).load()
tt = pd.to_datetime(sm.time.values)
ja = (tt.month >= 7) & (tt.month <= 8)
sm_ja = sm.isel(time=ja)
yr_sm = pd.to_datetime(sm_ja.time.values).year
korea_sm = np.array([float(sm_ja.values[yr_sm == y].mean()) for y in years])
ds.close()

# Convert to arrays
tp_t2m = np.array(tp_t2m); sah_area = np.array(sah_area); sah_east = np.array(sah_east)
sah_north = np.array(sah_north); eaj_lat = np.array(eaj_lat); wpj_lat = np.array(wpj_lat)
wpj_str = np.array(wpj_str); wnpsh_n_850 = np.array(wnpsh_n_850)
von_ann = np.array(von_ann); nwp_sst = np.array(nwp_sst); korea_sm = np.array(korea_sm)

# ============================================================
# 2. Correlation chain (raw + detrended)
# ============================================================
print("\n=== CAUSAL CHAIN CORRELATIONS ===")

chain_vars = {
    "TP_T500": tp_t2m,
    "SAH_area": sah_area,
    "SAH_east": sah_east,
    "EAJ_lat": eaj_lat,
    "WPJ_lat": wpj_lat,
    "WNPSH_N": wnpsh_n_850,
    "VON": von_ann,
    "Korea_SM": korea_sm,
    "NWP_SST": nwp_sst,
}

# Raw correlations (with trend)
print("\n--- Raw correlations (with trend) ---")
chain_links = [
    ("TP_T500", "SAH_area", "TP heating → SAH expansion"),
    ("TP_T500", "SAH_east", "TP heating → SAH eastward"),
    ("SAH_area", "EAJ_lat", "SAH expansion → EAJ northward"),
    ("SAH_area", "WPJ_lat", "SAH expansion → WPJ northward"),
    ("SAH_east", "WPJ_lat", "SAH eastward → WPJ northward"),
    ("WPJ_lat", "WNPSH_N", "WPJ northward → WNPSH northward"),
    ("EAJ_lat", "WNPSH_N", "EAJ northward → WNPSH northward"),
    ("WNPSH_N", "VON", "WNPSH northward → VON"),
    ("VON", "Korea_SM", "VON → Korea SM (negative = drought)"),
    ("NWP_SST", "WPJ_lat", "NWP SST → WPJ northward"),
    ("NWP_SST", "TP_T500", "NWP SST → TP heating"),
    ("TP_T500", "WPJ_lat", "TP heating → WPJ northward"),
]

print(f"{'Link':45s} | {'r(raw)':>8s}  {'p':>7s} | {'r(detr)':>8s}  {'p':>7s}")
print("-" * 85)
for v1n, v2n, desc in chain_links:
    v1 = chain_vars[v1n]; v2 = chain_vars[v2n]
    m = np.isfinite(v1) & np.isfinite(v2)
    if m.sum() < 10: continue
    r_raw, p_raw = stats.pearsonr(v1[m], v2[m])
    v1d = detrend_ts(years, v1); v2d = detrend_ts(years, v2)
    m2 = np.isfinite(v1d) & np.isfinite(v2d)
    r_dt, p_dt = stats.pearsonr(v1d[m2], v2d[m2]) if m2.sum() > 10 else (np.nan, np.nan)
    s_raw = "***" if p_raw < 0.001 else "**" if p_raw < 0.01 else "*" if p_raw < 0.05 else ""
    s_dt = "***" if p_dt < 0.001 else "**" if p_dt < 0.01 else "*" if p_dt < 0.05 else ""
    print(f"{desc:45s} | {r_raw:+.3f}{s_raw:>3s}  {p_raw:.4f} | {r_dt:+.3f}{s_dt:>3s}  {p_dt:.4f}")

# Partial correlations: does each link hold after controlling for upstream?
print("\n--- Partial correlations (key chain links) ---")
partial_tests = [
    ("SAH_area", "WPJ_lat", "TP_T500", "SAH→WPJ | TP"),
    ("WPJ_lat", "WNPSH_N", "SAH_area", "WPJ→WNPSH | SAH"),
    ("WPJ_lat", "VON", "SAH_area", "WPJ→VON | SAH"),
    ("WNPSH_N", "VON", "WPJ_lat", "WNPSH→VON | WPJ"),
    ("TP_T500", "WPJ_lat", "NWP_SST", "TP→WPJ | NWP_SST"),
    ("NWP_SST", "WPJ_lat", "TP_T500", "NWP_SST→WPJ | TP"),
]
for v1n, v2n, v3n, desc in partial_tests:
    v1 = chain_vars[v1n]; v2 = chain_vars[v2n]; v3 = chain_vars[v3n]
    pr, pp = partial_r(v1, v2, v3)
    sig = "***" if pp < 0.001 else "**" if pp < 0.01 else "*" if pp < 0.05 else ""
    print(f"  partial r({desc:25s}) = {pr:+.3f}{sig} (p={pp:.4f})")

# Trends
print("\n--- Trends ---")
for name, vals in chain_vars.items():
    m = np.isfinite(vals)
    if m.sum() >= 10:
        sl, _, r, p, _ = stats.linregress(years[m], vals[m])
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
        print(f"  {name:12s}: {sl*10:+.3f}/dec  r={r:+.3f}  p={p:.4f} {sig}")

# ============================================================
# 3. PLOT
# ============================================================
print("\n3. Plotting...", flush=True)
fig = plt.figure(figsize=(18, 16))
gs = fig.add_gridspec(3, 3, left=0.06, right=0.96, top=0.92, bottom=0.05,
                       hspace=0.35, wspace=0.30)

def scatter_r(ax, x, y, xn, yn, title, color="#333", detrended=False):
    if detrended:
        x = detrend_ts(years, x); y = detrend_ts(years, y)
    m = np.isfinite(x) & np.isfinite(y)
    ax.scatter(x[m], y[m], s=35, c=color, alpha=0.6, edgecolors="#333", lw=0.5)
    sl, ic, r, p, _ = stats.linregress(x[m], y[m])
    xf = np.linspace(x[m].min(), x[m].max(), 50)
    ax.plot(xf, sl * xf + ic, color=color, lw=2.5)
    sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else " n.s."
    ax.text(0.05, 0.95, f"r={r:+.2f}{sig}\n(p={p:.4f})", transform=ax.transAxes,
            va="top", fontsize=12, fontweight="bold", color=color,
            bbox=dict(facecolor="white", edgecolor=color, alpha=0.9, pad=3))
    ax.set_xlabel(xn); ax.set_ylabel(yn)
    ax.set_title(title, loc="left", fontweight="bold")
    despine(ax)

# Chain links as scatter plots
# (a) TP heating → SAH area
scatter_r(fig.add_subplot(gs[0, 0]), tp_t2m, sah_area,
          "TP T500 (K)", "SAH area (%)",
          "(a) TP heating → SAH expansion", "#B22222")

# (b) SAH area → WPJ latitude
scatter_r(fig.add_subplot(gs[0, 1]), sah_area, wpj_lat,
          "SAH area (%)", "WPJ latitude (°N)",
          "(b) SAH expansion → WPJ northward", "#E07A18")

# (c) WPJ latitude → WNPSH north
scatter_r(fig.add_subplot(gs[0, 2]), wpj_lat, wnpsh_n_850,
          "WPJ latitude (°N)", "WNPSH north Z850 (°N)",
          "(c) WPJ northward → WNPSH northward", "#2E7D32")

# (d) WNPSH north → VON
scatter_r(fig.add_subplot(gs[1, 0]), wnpsh_n_850, von_ann,
          "WNPSH north Z850 (°N)", "VON (°N)",
          "(d) WNPSH northward → VON", "#1565C0")

# (e) VON → Korea SM (negative)
scatter_r(fig.add_subplot(gs[1, 1]), von_ann, korea_sm,
          "VON (°N)", "Korea SM (kg/m²)",
          "(e) VON → Korea SM (drought)", "#7B1FA2")

# (f) NWP SST → TP heating
scatter_r(fig.add_subplot(gs[1, 2]), nwp_sst, tp_t2m,
          "NWP SST (K)", "TP T500 (K)",
          "(f) NWP SST → TP heating", "#B22222")

# (g) All chain time series
ax = fig.add_subplot(gs[2, 0:2])
# Standardize all
vars_plot = [
    ("TP T500", tp_t2m, "#B22222"),
    ("SAH area", sah_area, "#E07A18"),
    ("WPJ lat", wpj_lat, "#2E7D32"),
    ("WNPSH_N", wnpsh_n_850, "#1565C0"),
    ("VON", von_ann, "#7B1FA2"),
]
for name, vals, col in vars_plot:
    m = np.isfinite(vals)
    vz = (vals - np.nanmean(vals)) / np.nanstd(vals, ddof=1)
    rm = pd.Series(vz).rolling(11, center=True).mean().values
    ax.plot(years, rm, color=col, lw=2.5, label=name, alpha=0.8)
ax.axhline(0, color="#999", lw=0.8)
ax.legend(fontsize=10, frameon=True, ncol=3, loc="lower left")
ax.set_xlabel("Year"); ax.set_ylabel("Standardized (11-yr running mean)")
ax.set_title("(g) All chain variables: co-trending", loc="left", fontweight="bold")
despine(ax)

# (h) Causal chain schematic with r values
ax = fig.add_subplot(gs[2, 2])
ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")

bx = dict(boxstyle="round,pad=0.35", lw=2)
nodes = [
    (2, 9, "TP heating\n(T500)", "#FFCDD2", "#B22222"),
    (8, 9, "SAH\nexpansion", "#FFE0B2", "#E07A18"),
    (8, 6.5, "WPJ\nnorthward", "#C8E6C9", "#2E7D32"),
    (8, 4, "WNPSH\nnorth (Z850)", "#BBDEFB", "#1565C0"),
    (8, 1.5, "VON → Korea\nFlash Drought", "#F3E5F5", "#7B1FA2"),
    (2, 6.5, "NWP SST\nwarming", "#FFCDD2", "#B22222"),
]

for x, y, text, fc, ec in nodes:
    ax.text(x, y, text, fontsize=10, fontweight="bold", va="center", ha="center",
            bbox={**bx, **dict(facecolor=fc, edgecolor=ec)})

# Arrows with r values
arrows = [
    (2, 8.3, 8, 9, "+", "TP→SAH"),
    (8, 8.3, 8, 7.2, "+", "SAH→WPJ"),
    (8, 5.8, 8, 4.7, "+", "WPJ→WNPSH"),
    (8, 3.3, 8, 2.2, "+", "WNPSH→VON"),
    (2, 5.8, 2, 9, "+", ""),  # skip
    (3, 6.5, 7, 6.5, "+", "SST→WPJ"),
]

# Get r values
m = np.isfinite(tp_t2m) & np.isfinite(sah_area)
r1 = stats.pearsonr(tp_t2m[m], sah_area[m])[0]
m = np.isfinite(sah_area) & np.isfinite(wpj_lat)
r2 = stats.pearsonr(sah_area[m], wpj_lat[m])[0]
m = np.isfinite(wpj_lat) & np.isfinite(wnpsh_n_850)
r3 = stats.pearsonr(wpj_lat[m], wnpsh_n_850[m])[0]
m = np.isfinite(wnpsh_n_850) & np.isfinite(von_ann)
r4 = stats.pearsonr(wnpsh_n_850[m], von_ann[m])[0]
m = np.isfinite(nwp_sst) & np.isfinite(wpj_lat)
r5 = stats.pearsonr(nwp_sst[m], wpj_lat[m])[0]

ax.annotate("", xy=(7, 9), xytext=(3, 9), arrowprops=dict(arrowstyle="-|>", color="#333", lw=2.5))
ax.text(5, 9.4, f"r={r1:+.2f}", fontsize=9, ha="center", fontweight="bold")

ax.annotate("", xy=(8, 7.2), xytext=(8, 8.3), arrowprops=dict(arrowstyle="-|>", color="#333", lw=2.5))
ax.text(8.8, 7.7, f"r={r2:+.2f}", fontsize=9, fontweight="bold")

ax.annotate("", xy=(8, 4.7), xytext=(8, 5.8), arrowprops=dict(arrowstyle="-|>", color="#333", lw=2.5))
ax.text(8.8, 5.2, f"r={r3:+.2f}", fontsize=9, fontweight="bold")

ax.annotate("", xy=(8, 2.2), xytext=(8, 3.3), arrowprops=dict(arrowstyle="-|>", color="#333", lw=2.5))
ax.text(8.8, 2.7, f"r={r4:+.2f}", fontsize=9, fontweight="bold")

ax.annotate("", xy=(7, 6.5), xytext=(3, 6.5), arrowprops=dict(arrowstyle="-|>", color="#333", lw=2.5))
ax.text(5, 7, f"r={r5:+.2f}", fontsize=9, ha="center", fontweight="bold")

ax.annotate("", xy=(2, 7.2), xytext=(2, 8.3), arrowprops=dict(arrowstyle="-|>", color="#333", lw=2, ls="--"))

ax.set_title("(h) Causal pathway", loc="left", fontweight="bold")

fig.suptitle("Causal chain verification: TP warming → SAH → Jet → WNPSH → VON → Korea Flash Drought",
             fontsize=15, fontweight="bold", y=0.97)

for ext in ["png", "pdf"]:
    fig.savefig(f"{OUT}/analysis_causal_pathway.{ext}",
                dpi=350, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    print(f"Saved: analysis_causal_pathway.{ext}")
